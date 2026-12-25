//! CPU reference decoder-only language model. This module owns no weights.
//! It provides full-sequence and next-token logits, not sampling or training.
use crate::{
    backend::Backend,
    storage::{DType, Storage, Tensor},
    tensor::Shape,
    transformer::{BlockConfig, BlockWeights},
    Error,
};

#[derive(Clone, Copy, Debug)]
pub struct ModelConfig {
    pub block: BlockConfig,
    pub max_context: usize,
}

/// Embedding shape [vocabulary, hidden]; independent output head
/// shape [hidden, vocabulary]. All tensors are FP32 in this reference backend.
pub struct LanguageModel<'a> {
    config: ModelConfig,
    embedding: &'a Tensor,
    blocks: &'a [BlockWeights<'a>],
    final_norm: &'a Tensor,
    head: &'a Tensor,
    vocab: usize,
    hidden: usize,
}

fn check(t: &Tensor, dims: &[usize]) -> Result<(), Error> {
    if t.dtype() != DType::F32 || t.shape().dims() != dims {
        return Err(Error::Shape);
    }
    Ok(())
}

fn values(t: &Tensor) -> Result<&[f32], Error> {
    match t.storage() { Storage::F32(v) => Ok(v), _ => Err(Error::Shape) }
}

fn remaining(budget: usize, live: &Tensor) -> Result<usize, Error> {
    budget.checked_sub(live.shape().bytes(4)?).ok_or(Error::Budget)
}

impl<'a> LanguageModel<'a> {
    pub fn new(
        config: ModelConfig, embedding: &'a Tensor, blocks: &'a [BlockWeights<'a>],
        final_norm: &'a Tensor, head: &'a Tensor,
    ) -> Result<Self, Error> {
        let d = embedding.shape().dims();
        if d.len() != 2 || embedding.dtype() != DType::F32 || blocks.is_empty()
            || config.max_context == 0 || config.max_context > 1_000_001
            || config.block.heads == 0 || !config.block.epsilon.is_finite()
            || config.block.epsilon <= 0.0
        {
            return Err(Error::Shape);
        }
        let (vocab, hidden) = (d[0], d[1]);
        if hidden % config.block.heads != 0 || (hidden / config.block.heads) % 2 != 0 {
            return Err(Error::Shape);
        }
        check(final_norm, &[hidden])?;
        check(head, &[hidden, vocab])?;
        for layer in blocks {
            check(layer.attention_norm, &[hidden])?;
            check(layer.ffn_norm, &[hidden])?;
            for w in [layer.q, layer.k, layer.v, layer.o] {
                check(w, &[hidden, hidden])?;
            }
            let gd = layer.gate.shape().dims();
            if gd.len() != 2 { return Err(Error::Shape); }
            let ff = gd[1];
            check(layer.gate, &[hidden, ff])?;
            check(layer.up, &[hidden, ff])?;
            check(layer.down, &[ff, hidden])?;
        }
        Ok(Self { config, embedding, blocks, final_norm, head, vocab, hidden })
    }

    pub fn output_head(&self) -> &Tensor { self.head }
    pub fn vocab_size(&self) -> usize { self.vocab }
    pub fn hidden_size(&self) -> usize { self.hidden }
    pub fn layer_count(&self) -> usize { self.blocks.len() }
    pub fn max_context(&self) -> usize { self.config.max_context }

    /// Budget covers owned activation payloads plus per-op scratch;
    /// caller-owned model weights and token IDs are not included.
    fn encode(&self, backend: &dyn Backend, ids: &[usize], budget: usize) -> Result<Tensor, Error> {
        if ids.is_empty() || ids.len() > self.config.max_context
            || ids.iter().any(|&id| id >= self.vocab) {
            return Err(Error::Shape);
        }
        let shape = Shape::new(&[ids.len(), self.hidden])?;
        if shape.bytes(4)? > budget { return Err(Error::Budget); }
        let table = values(self.embedding)?;
        let mut data = Vec::new();
        data.try_reserve_exact(shape.elements()).map_err(|_| Error::Budget)?;
        for &id in ids {
            let start = id * self.hidden;
            data.extend_from_slice(&table[start..start+self.hidden]);
        }
        let mut state = Tensor::from_f32(shape,data,budget)?;
        for layer in self.blocks {
            let next = layer.forward(backend,self.config.block,&state,0,remaining(budget,&state)?)?;
            state = next;
        }
        Ok(state)
    }

    fn normalized(&self, backend: &dyn Backend, state: Tensor, budget: usize) -> Result<Tensor, Error> {
        backend.normalize_last(&state,self.final_norm,None,false,
            self.config.block.epsilon,remaining(budget,&state)?)
    }

    /// Final normalized hidden features, before the output projection.
    /// Enables supervised training of a separate head with the body frozen.
    pub fn features(&self, backend: &dyn Backend, ids: &[usize], budget: usize) -> Result<Tensor,Error> {
        let state=self.encode(backend,ids,budget)?;
        self.normalized(backend,state,budget)
    }

    fn project(&self, backend: &dyn Backend, state: Tensor, budget: usize) -> Result<Tensor, Error> {
        let norm=self.normalized(backend,state,budget)?;
        backend.matmul(&norm,self.head,remaining(budget,&norm)?)
    }

    /// Returns [sequence, vocabulary] unnormalized next-token scores.
    pub fn logits(&self, backend: &dyn Backend, ids: &[usize], budget: usize) -> Result<Tensor, Error> {
        let state = self.encode(backend,ids,budget)?;
        self.project(backend,state,budget)
    }

    /// Returns [1, vocabulary] scores for the next token, avoiding
    /// projection of all previous positions. The prefix is still recomputed.
    pub fn next_logits(&self, backend: &dyn Backend, ids: &[usize], budget: usize) -> Result<Tensor, Error> {
        let state = self.encode(backend,ids,budget)?;
        let shape = Shape::new(&[1,self.hidden])?;
        let left = remaining(budget,&state)?;
        if shape.bytes(4)? > left { return Err(Error::Budget); }
        let mut row = Vec::new();
        row.try_reserve_exact(self.hidden).map_err(|_| Error::Budget)?;
        let v = values(&state)?;
        row.extend_from_slice(&v[v.len()-self.hidden..]);
        let last = Tensor::from_f32(shape,row,left)?;
        drop(state);
        self.project(backend,last,budget)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::backend::CpuReference;

    fn t(d: &[usize], v: &[f32]) -> Tensor {
        Tensor::from_f32(Shape::new(d).unwrap(),v.to_vec(),4096).unwrap()
    }
    fn cfg() -> ModelConfig {
        ModelConfig { block: BlockConfig { heads: 1, epsilon: 1e-5 }, max_context: 8 }
    }
    fn block<'a>(scale: &'a Tensor, w: &'a Tensor) -> BlockWeights<'a> {
        BlockWeights { attention_norm: scale, q:w,k:w,v:w,o:w,ffn_norm:scale,gate:w,up:w,down:w }
    }
    fn close(a:f32,b:f32) { assert!((a-b).abs()<2e-5,"{a} != {b}"); }

    #[test] fn known_logits() {
        let e=t(&[3,2], &[0.,0.,1.,0.,0.,2.]);
        let s=t(&[2], &[1.,1.]); let z=t(&[2,2], &[0.;4]);
        let h=t(&[2,3], &[1.,2.,3.,4.,5.,6.]);
        let layers=[block(&s,&z)];
        let m=LanguageModel::new(cfg(),&e,&layers,&s,&h).unwrap();
        assert_eq!((m.vocab_size(),m.hidden_size(),m.layer_count(),m.max_context()),(3,2,1,8));
        let y=m.logits(&CpuReference,&[1,2],1024).unwrap();
        assert_eq!(y.shape().dims(), &[2,3]);
        let a=(0.5_f32+1e-5).sqrt().recip();
        let b=2./(2_f32+1e-5).sqrt();
        for (&actual,expected) in values(&y).unwrap().iter().zip([a,2.*a,3.*a,4.*b,5.*b,6.*b]) {
            close(actual,expected);
        }
    }

    #[test] fn next_equals_last_and_prefix_causality() {
        let e=t(&[3,2], &[1.,1.,1.,0.,0.,2.]);
        let s=t(&[2], &[1.,1.]); let id=t(&[2,2], &[1.,0.,0.,1.]);
        let h=t(&[2,3], &[1.,2.,3.,4.,5.,6.]);
        let layers=[block(&s,&id),block(&s,&id)];
        let m=LanguageModel::new(cfg(),&e,&layers,&s,&h).unwrap();
        let full=m.logits(&CpuReference,&[0,1,2],4096).unwrap();
        let prefix=m.logits(&CpuReference,&[0,1],4096).unwrap();
        let next=m.next_logits(&CpuReference,&[0,1,2],4096).unwrap();
        assert_eq!(next.shape().dims(), &[1,3]);
        assert_eq!(&values(&full).unwrap()[..6],values(&prefix).unwrap());
        assert_eq!(&values(&full).unwrap()[6..],values(&next).unwrap());
    }

    #[test] fn layers_are_applied() {
        let e=t(&[2,2], &[1.,2.,2.,1.]); let s=t(&[2], &[1.,1.]);
        let h=t(&[2,2], &[1.,0.,0.,1.]); let id=t(&[2,2], &[1.,0.,0.,1.]);
        let one=[block(&s,&id)]; let two=[block(&s,&id),block(&s,&id)];
        let a=LanguageModel::new(cfg(),&e,&one,&s,&h).unwrap();
        let b=LanguageModel::new(cfg(),&e,&two,&s,&h).unwrap();
        let av=a.logits(&CpuReference,&[0,1],4096).unwrap();
        let bv=b.logits(&CpuReference,&[0,1],4096).unwrap();
        assert_ne!(values(&av).unwrap(),values(&bv).unwrap());
    }

    #[test] fn token_context_and_budget() {
        let e=t(&[3,2], &[0.,0.,1.,0.,0.,2.]);
        let s=t(&[2], &[1.,1.]); let z=t(&[2,2], &[0.;4]); let h=t(&[2,3], &[1.;6]);
        let layers=[block(&s,&z)];
        let m=LanguageModel::new(ModelConfig{max_context:2,..cfg()},&e,&layers,&s,&h).unwrap();
        for ids in [&[][..],&[3][..],&[0,1,2][..]] {
            assert!(matches!(m.logits(&CpuReference,ids,4096),Err(Error::Shape)));
        }
        assert!(matches!(m.logits(&CpuReference,&[1,2],127),Err(Error::Budget)));
        assert!(m.logits(&CpuReference,&[1,2],128).is_ok());
        assert!(m.next_logits(&CpuReference,&[1,2],128).is_ok());
    }

    #[test] fn invalid_model_contract() {
        let e=t(&[3,2], &[0.,0.,1.,0.,0.,2.]); let s=t(&[2], &[1.,1.]);
        let z=t(&[2,2], &[0.;4]); let h=t(&[2,3], &[1.;6]);
        let layers=[block(&s,&z)];
        assert!(matches!(LanguageModel::new(cfg(),&e,&[],&s,&h),Err(Error::Shape)));
        assert!(matches!(LanguageModel::new(cfg(),&e,&layers,&s,&z),Err(Error::Shape)));
        assert!(matches!(LanguageModel::new(cfg(),&e,&layers,&h,&h),Err(Error::Shape)));
        let bad=[BlockWeights{down:&h,..block(&s,&z)}];
        assert!(matches!(LanguageModel::new(cfg(),&e,&bad,&s,&h),Err(Error::Shape)));
        let quant=Tensor::zeros(Shape::new(&[3,2]).unwrap(),DType::I8,8).unwrap();
        assert!(matches!(LanguageModel::new(cfg(),&quant,&layers,&s,&h),Err(Error::Shape)));
        assert!(matches!(LanguageModel::new(ModelConfig{max_context:0,..cfg()},&e,&layers,&s,&h),Err(Error::Shape)));
    }
}
