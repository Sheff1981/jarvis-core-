//! Experimental full-model accelerator gate. No production checkpoint promotion.
use jarvis_native_reference::{
    initializer::{decoder_policy, Init},
    parameters::{DType, DecoderLayout},
    tokenizer::{ByteBpe, BOS, EOS},
};
use std::{collections::BTreeMap, error::Error, fs::{self, File}, io::{self, Read}, time::Instant};
use tch::{nn::{self, OptimizerConfig}, Device, Kind, Tensor};

mod epochs;

type Result<T> = std::result::Result<T, Box<dyn Error>>;
const BILLION_RU: DecoderLayout = DecoderLayout { vocab: 32768, ..DecoderLayout::BILLION };
const EXPECTED: u64 = 1_036_077_056;
const CONTEXT: usize = 128;
fn invalid(message: impl Into<String>) -> Box<dyn Error> {
    io::Error::new(io::ErrorKind::InvalidData, message.into()).into()
}

struct Decoder {
    layout: DecoderLayout,
    weights: BTreeMap<String, Tensor>,
}
impl Decoder {
    fn new(vs: &nn::VarStore, layout: DecoderLayout) -> Result<Self> {
        let reg = layout.registry(DType::F32, u64::MAX).map_err(|e| invalid(format!("{e:?}")))?;
        let mut weights = BTreeMap::new();
        // Keep canonical JARVIS names and [input, output] matrix orientation.
        // LibTorch's RNG is independent of the legacy stateless CPU RNG;
        // initialization distributions, not exact random draws, are shared.
        for (name, p) in reg.iter() {
            let shape = p.shape.iter().map(|&n| i64::try_from(n)).collect::<std::result::Result<Vec<_>, _>>()?;
            let init = match decoder_policy(name, p).map_err(|e| invalid(format!("{e:?}")))? {
                Init::One => nn::Init::Const(1.0),
                Init::Zero => nn::Init::Const(0.0),
                Init::Normal { std } => nn::Init::Randn { mean: 0.0, stdev: f64::from(std) },
                Init::XavierUniform { fan_in, fan_out } => {
                    let bound = (6.0 / (fan_in as f64 + fan_out as f64)).sqrt();
                    nn::Init::Uniform { lo: -bound, up: bound }
                }
                Init::HeUniform { fan_in } => {
                    let bound = (6.0 / fan_in as f64).sqrt();
                    nn::Init::Uniform { lo: -bound, up: bound }
                }
            };
            let mut path = vs.root();
            let parts: Vec<_> = name.split('.').collect();
            for component in &parts[..parts.len() - 1] {
                path = path.sub(*component);
            }
            weights.insert(name.to_owned(), path.var(parts[parts.len() - 1], &shape, init));
        }
        let count: u64 = weights.values().map(|t| t.numel() as u64).sum();
        if count != reg.elements() || weights.len() != reg.iter().count() {
            return Err(invalid("Accelerator registry mismatch"));
        }
        Ok(Self { layout, weights })
    }

    fn norm(x: &Tensor, weight: &Tensor) -> Tensor {
        x * (x.square().mean_dim(&[-1i64][..], true, Kind::Float) + 1e-5).rsqrt() * weight
    }

    fn rope(&self, x: Tensor, seq: i64, cos: &Tensor, sin: &Tensor) -> Tensor {
        let h = self.layout.heads as i64;
        let d = self.layout.hidden as i64 / h;
        // Native reference rotates adjacent pairs, not split halves.
        let x = x.view([seq, h, d / 2, 2]);
        let a = x.select(-1, 0);
        let b = x.select(-1, 1);
        Tensor::stack(&[&a * cos - &b * sin, &a * sin + &b * cos], -1)
            .view([seq, h, d]).transpose(0, 1)
    }

    fn logits(&self, ids: &[i64]) -> Result<Tensor> {
        if ids.is_empty() || ids.len() > CONTEXT || ids.iter().any(|&v| v < 0 || v >= self.layout.vocab as i64) {
            return Err(invalid("Token range or context mismatch"));
        }
        let seq = ids.len() as i64;
        let device = self.weights["embedding"].device();
        let hidden = self.layout.hidden as i64;
        let d = hidden / self.layout.heads as i64;
        let mut x = self.weights["embedding"].index_select(0, &Tensor::from_slice(ids).to_device(device));
        let positions = Tensor::arange(seq, (Kind::Float, device)).unsqueeze(1);
        let inv = Tensor::from_slice(&(0..d/2).map(|j| 10000_f64.powf(-2.0*j as f64/d as f64) as f32)
            .collect::<Vec<_>>()).to_device(device).unsqueeze(0);
        let angles = (positions * inv).unsqueeze(1);
        let (cos, sin) = (angles.cos(), angles.sin());
        let mask = Tensor::ones([seq, seq], (Kind::Bool, device)).triu(1);
        for i in 0..self.layout.layers {
            let w = |name: &str| &self.weights[&format!("layers.{i:04}.{name}")];
            let z = Self::norm(&x, w("attention_norm"));
            let q = self.rope(z.matmul(w("q")), seq, &cos, &sin);
            let k = self.rope(z.matmul(w("k")), seq, &cos, &sin);
            let v = z.matmul(w("v")).view([seq, self.layout.heads as i64, d]).transpose(0, 1);
            let attention = (q.matmul(&k.transpose(-2, -1)) / (d as f64).sqrt())
                .masked_fill(&mask, f64::NEG_INFINITY).softmax(-1, Kind::Float);
            let attended = attention.matmul(&v).transpose(0, 1).contiguous().view([seq, hidden]);
            x = x + attended.matmul(w("o"));
            let z = Self::norm(&x, w("ffn_norm"));
            x = x + (z.matmul(w("gate")).silu() * z.matmul(w("up"))).matmul(w("down"));
        }
        Ok(Self::norm(&x, &self.weights["final_norm"]).matmul(&self.weights["head"]))
    }

    fn loss(&self, ids: &[i64]) -> Result<Tensor> {
        if ids.len() < 2 { return Err(invalid("Need a next-token pair")); }
        let scores = self.logits(&ids[..ids.len()-1])?;
        let labels = Tensor::from_slice(&ids[1..]).to_device(scores.device());
        Ok(scores.cross_entropy_for_logits(&labels))
    }

    fn full_gradient_check(&self) -> Result<()> {
        for (name, w) in &self.weights {
            let g = w.grad();
            if !g.defined() || g.size() != w.size() || g.isfinite().all().int64_value(&[]) != 1 {
                return Err(invalid(format!("Missing or non-finite gradient: {name}")));
            }
        }
        let head_grad = self.weights["head"].grad().abs().max().double_value(&[]);
        if !head_grad.is_finite() || head_grad <= 0.0 {
            return Err(invalid("Zero head gradient"));
        }
        Ok(())
    }
}

fn first_window(mut file: impl Read, tok: &ByteBpe) -> Result<Vec<i64>> {
    let mut magic = [0; 8];
    file.read_exact(&mut magic)?;
    if &magic != b"JRVTEXT1" { return Err(invalid("Corpus framing mismatch")); }
    let mut size = [0; 4];
    file.read_exact(&mut size)?;
    let len = u32::from_le_bytes(size) as usize;
    if len == 0 || len > 1024*1024 { return Err(invalid("Empty or oversized document")); }
    let mut raw = vec![0; len];
    file.read_exact(&mut raw)?;
    let text = std::str::from_utf8(&raw)?;
    let mut ids = vec![BOS as i64];
    ids.extend(tok.encode(text, len).map_err(|e| invalid(format!("{e:?}")))?.into_iter().map(|i| i as i64));
    ids.push(EOS as i64);
    ids.truncate(CONTEXT + 1);
    Ok(ids)
}

fn plan() -> Result<()> {
    let r = BILLION_RU.registry(DType::F32, u64::MAX).map_err(|e| invalid(format!("{e:?}")))?;
    if r.elements() != EXPECTED { return Err(invalid("Unexpected profile size")); }
    println!("PROFILE=JARVIS_1B_RU parameters={} tensors={} vocab={} hidden={} heads={} layers={} ff={}",
        r.elements(), r.iter().count(), BILLION_RU.vocab, BILLION_RU.hidden,
        BILLION_RU.heads, BILLION_RU.layers, BILLION_RU.ff);
    println!("BYTES fp32_weights={} fp32_weights_and_grads={} fp32_adamw_weights_grads_moments={}",
        r.bytes(), r.bytes()*2, r.bytes()*4);
    println!("NOTE excludes activations, allocator, temporaries and optional master weights");
    Ok(())
}

fn gpu_smoke(vocab: &str, train: &str, validation: &str) -> Result<()> {
    if !tch::Cuda::is_available() { return Err(invalid("CUDA unavailable; refusing CPU fallback")); }
    plan()?;
    if fs::canonicalize(train)? == fs::canonicalize(validation)? {
        return Err(invalid("Train and validation must be distinct files"));
    }
    if fs::metadata(vocab)?.len() > 16*1024*1024 { return Err(invalid("Vocabulary artifact budget")); }
    let tok = ByteBpe::from_artifact(&fs::read(vocab)?).map_err(|e| invalid(format!("{e:?}")))?;
    if tok.vocab_size() as u64 != BILLION_RU.vocab { return Err(invalid("Expected the existing 32768-token vocabulary")); }
    let ids = first_window(File::open(train)?, &tok)?;
    let held = first_window(File::open(validation)?, &tok)?;
    if ids == held { return Err(invalid("Identical train/validation window")); }
    tch::manual_seed(42);
    let vs = nn::VarStore::new(Device::Cuda(0));
    let model = Decoder::new(&vs, BILLION_RU)?;
    let mut opt = nn::Sgd::default().build(&vs, 1e-4)?;
    let valid_before = tch::no_grad(|| model.loss(&held))?.double_value(&[]);
    let start = Instant::now();
    opt.zero_grad();
    let loss = model.loss(&ids)?;
    let before = loss.double_value(&[]);
    if !before.is_finite() || !valid_before.is_finite() { return Err(invalid("Non-finite initial loss")); }
    loss.backward();
    model.full_gradient_check()?;
    opt.step();
    opt.zero_grad();
    drop(loss);
    let after = tch::no_grad(|| model.loss(&ids))?.double_value(&[]);
    let valid_after = tch::no_grad(|| model.loss(&held))?.double_value(&[]);
    if !after.is_finite() || !valid_after.is_finite() || before == after {
        return Err(invalid("No observable finite training update"));
    }
    println!("GPU_SMOKE parameters={} updates=1 train_targets={} validation_targets={} train_loss_before={} train_loss_after={} validation_loss_before={} validation_loss_after={} seconds={:.3}",
        EXPECTED, ids.len()-1, held.len()-1, before, after, valid_before, valid_after, start.elapsed().as_secs_f64());
    println!("PASS experimental full forward/backward/update; not a trained or accepted checkpoint");
    Ok(())
}

fn run() -> Result<()> {
    let args: Vec<_> = std::env::args().skip(1).collect();
    match args.as_slice() {
        [cmd] if cmd == "plan" => plan(),
        [cmd, inputs, parent, out, updates] if cmd == "epochs-135m" => epochs::run(inputs,parent,out,updates),
        [cmd, vocab, train, valid] if cmd == "gpu-smoke" => gpu_smoke(vocab, train, valid),
        _ => Err(invalid("Usage: jarvis-native-accelerator plan | gpu-smoke VOCAB TRAIN VALID | epochs-135m INPUTS PARENT OUT MAX_UPDATES")),
    }
}
fn main() {
    if let Err(e) = run() { eprintln!("FAIL: {e}"); std::process::exit(1); }
}

#[cfg(test)]
mod tests {
    use super::*;
    use jarvis_native_reference::{backend::CpuReference, language::{LanguageModel, ModelConfig},
        storage::{Storage, Tensor as RefTensor}, tensor::Shape, transformer::{BlockConfig, BlockWeights}};

    #[test]
    fn exact_billion_layout() {
        plan().unwrap();
        assert_eq!(BILLION_RU.registry(DType::F32, u64::MAX).unwrap().elements(), EXPECTED);
    }

    #[test]
    fn framed_document_next_tokens() {
        let tok = ByteBpe::new(&[]).unwrap();
        let input = "Ёж";
        let mut framed = b"JRVTEXT1".to_vec();
        framed.extend_from_slice(&(input.len() as u32).to_le_bytes());
        framed.extend_from_slice(input.as_bytes());
        let ids = first_window(framed.as_slice(), &tok).unwrap();
        assert_eq!(ids[0], BOS as i64);
        assert_eq!(*ids.last().unwrap(), EOS as i64);
        assert_eq!(&ids[1..ids.len()-1], &input.as_bytes().iter().map(|&i| i as i64).collect::<Vec<_>>());
        assert!(first_window(&framed[..framed.len()-1], &tok).is_err());
    }

    #[test]
    fn cpu_reference_logits_and_gradients() {
        let layout = DecoderLayout { vocab: 263, hidden: 8, heads: 2, layers: 2, ff: 16 };
        tch::manual_seed(7);
        let vs = nn::VarStore::new(Device::Cpu);
        let accel = Decoder::new(&vs, layout).unwrap();
        let reg = layout.registry(DType::F32, u64::MAX).unwrap();
        let mut ref_weights = BTreeMap::new();
        for (name, p) in reg.iter() {
            let flat = accel.weights[name].detach().view([-1]);
            let values = Vec::<f32>::try_from(&flat).unwrap();
            let shape = Shape::new(&p.shape.iter().map(|&n| n as usize).collect::<Vec<_>>()).unwrap();
            ref_weights.insert(name.to_owned(), RefTensor::from_f32(shape, values, 1<<20).unwrap());
        }
        let blocks = (0..layout.layers).map(|i| {
            let w = |name: &str| &ref_weights[&format!("layers.{i:04}.{name}")];
            BlockWeights { attention_norm:w("attention_norm"), q:w("q"), k:w("k"), v:w("v"),
                o:w("o"), ffn_norm:w("ffn_norm"), gate:w("gate"), up:w("up"), down:w("down") }
        }).collect::<Vec<_>>();
        let reference = LanguageModel::new(ModelConfig { block:BlockConfig { heads:2, epsilon:1e-5 },
            max_context:128 }, &ref_weights["embedding"], &blocks, &ref_weights["final_norm"], &ref_weights["head"]).unwrap();
        let ids = [256, 1, 2, 3];
        let expected = reference.logits(&CpuReference, &ids.map(|i| i as usize), 1<<20).unwrap();
        let expected = match expected.storage() { Storage::F32(v) => v, _ => panic!("FP32") };
        let actual = Vec::<f32>::try_from(&accel.logits(&ids).unwrap().detach().view([-1])).unwrap();
        assert_eq!(expected.len(), actual.len());
        let max_error = actual.iter().zip(expected).map(|(a,b)| (a-b).abs()).fold(0.0f32, f32::max);
        assert!(max_error < 5e-4, "reference parity error: {max_error}");
        let changed = accel.logits(&[256,1,2,4]).unwrap();
        let original = accel.logits(&ids).unwrap();
        assert!((changed.narrow(0,0,3)-original.narrow(0,0,3)).abs().max().double_value(&[]) < 1e-6);
        let mut opt = nn::Sgd::default().build(&vs, 1e-3).unwrap();
        let loss = accel.loss(&ids).unwrap();
        let before = loss.double_value(&[]);
        loss.backward();
        accel.full_gradient_check().unwrap();
        opt.step();
        let after = tch::no_grad(|| accel.loss(&ids)).unwrap().double_value(&[]);
        assert!(after.is_finite() && after < before, "{before} -> {after}");
    }
}
