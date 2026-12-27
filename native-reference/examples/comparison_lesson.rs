//! Narrow Russian integer-comparison lesson on existing native 10M weights.
//! No lookup answers are used at inference. The candidate is never promoted automatically.
use jarvis_native_reference::{
    backend::CpuReference,
    corpus::TrainingWindow,
    generation::{generate_incremental, GenerationConfig, Sampling, StopReason},
    tokenizer::{ByteBpe, BOS, EOS, USER, ASSISTANT, SYSTEM, TOOL, PAD},
    training::{FullModelTrainer, LearningRateSchedule},
};
use std::{fs, io::{self, Read, Write}, path::Path, sync::atomic::AtomicBool};
const B: usize = 768 * 1024 * 1024;
type Row = (String, &'static str);
fn err(e: impl std::fmt::Debug) -> io::Error { io::Error::other(format!("{e:?}")) }
fn load(path: &Path) -> io::Result<(Vec<u8>, ByteBpe, FullModelTrainer)> {
    let mut data = Vec::new();
    fs::File::open(path)?.take(B as u64 + 1).read_to_end(&mut data)?;
    if data.len() < 16 || data.len() > B || &data[..8] != b"JRVDLG01" {
        return Err(io::Error::other("Invalid source bundle"));
    }
    let n = usize::try_from(u64::from_le_bytes(data[8..16].try_into().unwrap())).map_err(io::Error::other)?;
    let end = 16usize.checked_add(n).filter(|&v| v < data.len()).ok_or_else(|| io::Error::other("Invalid tokenizer length"))?;
    let artifact = data[16..end].to_vec();
    let tok = ByteBpe::from_artifact(&artifact).map_err(err)?;
    let model = FullModelTrainer::from_checkpoint(&data[end..], B).map_err(err)?;
    if model.steps() == 0 || model.parameter_count() != 10_130_304 {
        return Err(io::Error::other("Expected previously trained 10M pilot"));
    }
    Ok((artifact, tok, model))
}
fn rows(numbers: &[u32], style: usize) -> Vec<Row> {
    let mut out = Vec::new();
    for &n in numbers {
        for negative in [true, false] {
            let signed = format!("{}{n}", if negative { "-" } else { "+" });
            let q = match style {
                0 => format!("Число {signed} отрицательное?"),
                1 => format!("{signed} — отрицательное число?"),
                _ => format!("Является ли {signed} отрицательным числом?"),
            };
            out.push((q, if negative { "Да." } else { "Нет." }));
        }
    }
    out
}
fn prefix(tok: &ByteBpe, q: &str) -> io::Result<Vec<usize>> {
    let mut ids = vec![BOS, USER];
    ids.extend(tok.encode(q, 128).map_err(err)?);
    ids.extend([EOS, ASSISTANT]);
    Ok(ids)
}
fn encode(tok: &ByteBpe, r: &Row, max_context: usize) -> io::Result<TrainingWindow> {
    let mut ids = prefix(tok, &r.0)?;
    let start = ids.len();
    ids.extend(tok.encode(r.1, 128).map_err(err)?);
    ids.push(EOS);
    if ids.len() > max_context { return Err(io::Error::other("Context overflow")); }
    let targets = ids.iter().enumerate().skip(1)
        .map(|(i, &id)| if i >= start {Some(id)} else {None}).collect();
    ids.pop();
    Ok(TrainingWindow {inputs: ids, targets})
}
fn score(model: &FullModelTrainer, tok: &ByteBpe, rows: &[Row], label: &str) -> io::Result<(usize, f64)> {
    let (mut hits, mut sum, mut count) = (0, 0.0, 0);
    for r in rows {
        let w = encode(tok, r, model.config().max_context)?;
        let m = model.evaluate(&w.inputs, &w.targets, B).map_err(err)?;
        sum += m.loss * m.supervised_tokens as f64;
        count += m.supervised_tokens;
        let p = prefix(tok, &r.0)?;
        let g = model.with_model(|m| generate_incremental(m, &CpuReference, &p,
            GenerationConfig { sampling: Sampling{temperature:0.0,top_k:0,top_p:1.0,seed:42},
                max_new_tokens:12, eos:Some(EOS), forbidden:&[BOS, USER, ASSISTANT, SYSTEM, TOOL, PAD],budget:B},
            &AtomicBool::new(false))).map_err(err)?;
        let bytes = tok.decode_bytes(g.generated().strip_suffix(&[EOS]).unwrap_or(g.generated()), 8192).map_err(err)?;
        let exact = g.stop == StopReason::Eos && bytes == r.1.as_bytes();
        hits += usize::from(exact);
        println!("{label}: {:?} => {:?}; expected={:?}; exact={exact}", r.0, String::from_utf8_lossy(&bytes), r.1);
    }
    let loss = sum / count as f64;
    if !loss.is_finite() { return Err(io::Error::other("Non-finite score")); }
    println!("{label}: exact={hits}/{} loss={loss:.6}", rows.len());
    Ok((hits,loss))
}
fn main() -> io::Result<()> {
    let args: Vec<_> = std::env::args_os().skip(1).collect();
    if args.len() != 2 { return Err(io::Error::other("usage: comparison_lesson INPUT.jrv NEW_OUTPUT.jrv")); }
    let input = Path::new(&args[0]);
    let output = Path::new(&args[1]);
    if output.exists() { return Err(io::Error::other("Output already exists")); }
    let (artifact, tok, mut model) = load(input)?;
    let start_steps = model.steps();
    let mut train = rows(&[1,2,3,4,5,6], 0);
    train.extend(rows(&[1,2,3,4,5,6], 1));
    train.extend(rows(&[1,2,3,4,5,6], 2));
    train.extend(rows(&[31,42,56], 2));
    fn classify(numbers:&[i32], style:usize)->Vec<Row>{
        numbers.iter().map(|&n|{
            let q=if style==0{format!("Какой знак у числа {n}?")}else{format!("Определи знак числа {n}.")};
            (q,if n<0{"Отрицательное."}else if n>0{"Положительное."}else{"Ноль."})
        }).collect()
    }
    train.extend(classify(&[-1,-2,-3,-4,-5,-6,0,1,2,3,4,5,6],0));
    train.extend(classify(&[-1,-2,-3,-4,-5,-6,0,1,2,3,4,5,6],1));
    train.push(("Ноль положительный или отрицательный?".into(),"Ноль."));
    train.extend([("Какой знак у числа -0?".into(),"Ноль."),("Какой знак у числа +0?".into(),"Ноль."),("Число -00 имеет какой знак?".into(),"Ноль.")]);
    fn compare(a:i32,b:i32,style:usize)->Row {
        let q=if style==0 {format!("Сравни {a} и {b}.")} else {format!("Первое число {a}, второе {b}. Как соотносятся?")};
        (q,if a>b {"Больше."} else if a<b {"Меньше."} else {"Равно."})
    }
    // Balanced contrastive triples in both phrasings; reserve all exam pairs.
    for style in 0..=1 {
        for (a,b) in [(-6,-4),(-5,-2),(-3,-1),(1,3),(2,5),(4,6),(-6,0),(0,6),(-5,3),(-31,-42),(31,42),(-56,31)] {
            train.push(compare(a,b,style));
            train.push(compare(b,a,style));
        }
        for n in [-56,-42,-31,-6,-5,-3,-1,0,1,3,5,6] {train.push(compare(n,n,style));}
    }
    let valid=[(-7,-8),(-8,-7),(7,8),(8,7),(7,7),(-8,-8),(0,8),(8,0),(-7,0),(0,-7)].into_iter().flat_map(|(a,b)|[compare(a,b,0),compare(a,b,1)]).collect::<Vec<_>>();
    let test=[(-14,-16),(-16,-14),(14,16),(16,14),(15,15),(-25,-25),(0,15),(15,0),(-25,0),(0,-25),(-15,25),(25,-15)].into_iter().map(|(a,b)|compare(a,b,1)).collect::<Vec<_>>();
    let mut retention=rows(&[9,11],1);
    retention.extend(rows(&[12,23],2));
    retention.extend(classify(&[-9,9,-11,11,-12,12,-23,23],1));
    retention.extend([("Определи знак числа +0.".into(),"Ноль."),("Определи знак числа -0.".into(),"Ноль.")]);
    let mut seen = std::collections::BTreeSet::new();
    for r in train.iter().chain(&valid).chain(&test).chain(&retention) {
        if !seen.insert(r.0.as_str()) { return Err(io::Error::other("Duplicate question")); }
    }
    let windows = train.iter().map(|r| encode(&tok, r, model.config().max_context)).collect::<io::Result<Vec<_>>>()?;
    let _retained_before=score(&model,&tok,&retention,"retention-before")?;
    let baseline = score(&model, &tok, &valid, "baseline-validation")?;
    let mut best_score = baseline;
    let mut best = None;
    let schedule = LearningRateSchedule{peak:0.0002,minimum:0.0002,warmup_steps:0,total_steps:1};
    for epoch in 1..=12 {
        let mut order: Vec<usize> = (0..windows.len()).collect();
        let mut rng = 42u64 + epoch;
        for i in (1..order.len()).rev() {
            rng ^= rng << 13; rng ^= rng >> 7; rng ^= rng << 17;
            order.swap(i, (rng % (i as u64 + 1)) as usize);
        }
        for ids in order.chunks(4) {
            let batch: Vec<_> = ids.iter().map(|&i| TrainingWindow {inputs:windows[i].inputs.clone(), targets:windows[i].targets.clone()}).collect();
            model.step_batch_scheduled(&batch, schedule, B).map_err(err)?;
        }
        let current = score(&model, &tok, &valid, &format!("epoch-{epoch}-validation"))?;
        if current.0 > best_score.0 || (current.0 == best_score.0 && current.1 < best_score.1) {
            best_score = current;
            best = Some(model.checkpoint_bytes(B).map_err(err)?);
        }
        if current.0 == valid.len() && epoch >= 5 { break; }
    }
    let weights = best.ok_or_else(|| io::Error::other("No validation improvement"))?;
    drop(model);
    let (_, _, old) = load(input)?;
    let before = score(&old, &tok, &test, "baseline-held-out")?;
    drop(old);
    let candidate = FullModelTrainer::from_checkpoint(&weights, B).map_err(err)?;
    if candidate.steps() <= start_steps { return Err(io::Error::other("No new neural updates")); }
    let after = score(&candidate, &tok, &test, "candidate-held-out")?;
    println!("UPDATES: {start_steps} -> {}; held-out exact: {}/{} -> {}/{}", candidate.steps(),before.0,test.len(),after.0,test.len());
    let retained_after=score(&candidate,&tok,&retention,"retention-after")?;
    if best_score.0 < 18 || after.0 < 11 || after.0 <= before.0 || retained_after.0 != retention.len() {
        return Err(io::Error::other("Lesson gate failed; source remains unchanged; no candidate published"));
    }
    let mut f = fs::OpenOptions::new().create_new(true).write(true).open(output)?;
    f.write_all(b"JRVDLG01")?;
    f.write_all(&(artifact.len() as u64).to_le_bytes())?;
    f.write_all(&artifact)?;
    f.write_all(&weights)?;
    f.sync_all()?;
    drop(f);
    let (_, restored_tok, restored) = load(output)?;
    if restored.steps() != candidate.steps() || score(&restored,&restored_tok,&test,"restored-held-out")? != after || score(&restored,&restored_tok,&retention,"restored-retention")? != retained_after {
        return Err(io::Error::other("Candidate reload mismatch"));
    }
    println!("PASS: narrow comparison and sign lesson only; not general Russian understanding");
    Ok(())
}
