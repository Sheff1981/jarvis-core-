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


#[derive(Debug)]
pub struct LayerGrad {
    pub attention_norm:Tensor,
    pub q:Tensor,pub k:Tensor,pub v:Tensor,pub o:Tensor,
    pub ffn_norm:Tensor,pub gate:Tensor,pub up:Tensor,pub down:Tensor,
}
impl LayerGrad {
    /// Stable parameter order, matching BlockWeights.
    pub fn tensors(&self)->[&Tensor;9] {
        [&self.attention_norm,&self.q,&self.k,&self.v,&self.o,
         &self.ffn_norm,&self.gate,&self.up,&self.down]
    }
}

#[derive(Debug)]
pub struct ModelGrad {
    pub embedding:Tensor,
    pub blocks:Vec<LayerGrad>,
    pub final_norm:Tensor,
    pub head:Tensor,
    pub metrics:crate::training::Metrics,
}

// Budget for owned numeric payloads. Borrowed weights and IDs are excluded.
struct Free(usize);
impl Free {
    fn hold(&mut self,t:&Tensor)->Result<(),Error>{
        self.0=self.0.checked_sub(t.shape().bytes(4)?).ok_or(Error::Budget)?;
        Ok(())
    }
    fn release(&mut self,t:Tensor)->Result<(),Error>{
        let size=t.shape().bytes(4)?;
        drop(t);
        self.0=self.0.checked_add(size).ok_or(Error::Budget)?;
        Ok(())
    }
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
    fn embed(&self, ids: &[usize], budget: usize) -> Result<Tensor, Error> {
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
        Tensor::from_f32(shape,data,budget)
    }

    fn encode(&self, backend: &dyn Backend, ids: &[usize], budget: usize) -> Result<Tensor, Error> {
        let mut state=self.embed(ids,budget)?;
        for layer in self.blocks {
            let next = layer.forward(backend,self.config.block,&state,0,remaining(budget,&state)?)?;
            state = next;
        }
        Ok(state)
    }


    /// Mean next-token loss and gradients of every independent parameter group.
    /// CPU reference training: layer inputs are retained; each block recomputes
    /// its own activations during backward. Parameters are not modified.
    pub fn loss_backward(&self,ids:&[usize],targets:&[Option<usize>],budget:usize)->Result<ModelGrad,Error>{
        use crate::{backend::CpuReference,backward::{matmul_backward,rms_norm_backward,embedding_backward},
            training::cross_entropy,transformer::BlockGrad};
        if ids.len()!=targets.len() || targets.iter().all(Option::is_none)
            || targets.iter().flatten().any(|&id|id>=self.vocab){
            return Err(Error::Shape);
        }
        let b=CpuReference;
        let mut free=Free(budget);
        let mut tape:Vec<Tensor>=Vec::new();
        tape.try_reserve_exact(self.blocks.len().checked_add(1).ok_or(Error::Budget)?).map_err(|_|Error::Budget)?;
        let embedding=self.embed(ids,free.0)?;
        free.hold(&embedding)?;
        tape.push(embedding);
        for layer in self.blocks{
            let input=tape.last().ok_or(Error::Shape)?;
            let output=layer.forward(&b,self.config.block,input,0,free.0)?;
            free.hold(&output)?;
            tape.push(output);
        }
        let last=tape.pop().ok_or(Error::Shape)?;
        let norm=b.normalize_last(&last,self.final_norm,None,false,self.config.block.epsilon,free.0)?;
        free.hold(&norm)?;
        let logits=b.matmul(&norm,self.head,free.0)?;
        free.hold(&logits)?;
        let loss=cross_entropy(&logits,targets,free.0)?;
        free.hold(&loss.gradient)?;
        free.release(logits)?;
        let metrics=loss.metrics;

        let proj=matmul_backward(&norm,self.head,&loss.gradient,free.0)?;
        free.hold(&proj.first)?;free.hold(&proj.second)?;
        free.release(norm)?;free.release(loss.gradient)?;
        let head=proj.second;
        let normgrad=rms_norm_backward(&last,self.final_norm,&proj.first,self.config.block.epsilon,free.0)?;
        free.hold(&normgrad.first)?;free.hold(&normgrad.second)?;
        free.release(last)?;free.release(proj.first)?;
        let final_norm=normgrad.second;
        let mut dy=normgrad.first;

        let mut blocks=Vec::new();
        blocks.try_reserve_exact(self.blocks.len()).map_err(|_|Error::Budget)?;
        for layer in self.blocks.iter().rev(){
            let input=tape.pop().ok_or(Error::Shape)?;
            let BlockGrad{input:dx,attention_norm,q,k,v,o,ffn_norm,gate,up,down}=
                layer.backward(self.config.block,&input,&dy,0,free.0)?;
            let grad=LayerGrad{attention_norm,q,k,v,o,ffn_norm,gate,up,down};
            free.hold(&dx)?;
            for tensor in grad.tensors(){free.hold(tensor)?;}
            free.release(input)?;free.release(dy)?;
            dy=dx;
            blocks.push(grad);
        }
        blocks.reverse();
        let embedding=embedding_backward(ids,&dy,self.vocab,free.0)?;
        free.hold(&embedding)?;
        free.release(dy)?;
        Ok(ModelGrad{embedding,blocks,final_norm,head,metrics})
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
    // Distinct parameters in each layer; no shared storage hides a gradient.
    fn parameters()->Vec<Tensor>{
        let mut p=vec![t(&[3,2],&[0.4,-0.2,0.2,0.7,-0.1,0.5])];
        for l in 0..2 {
            p.push(t(&[2],&[1.0,0.8]));
            for j in 0..4 {
                let v=0.07*(j+l+1) as f32;
                p.push(t(&[2,2],&[0.2+v,-0.1,0.3,-0.15+v]));
            }
            p.push(t(&[2],&[0.9,1.1]));
            p.push(t(&[2,3],&[0.2,-0.1,0.4,0.1,0.3,-0.2]));
            p.push(t(&[2,3],&[-0.3,0.2,0.1,0.2,-0.4,0.3]));
            p.push(t(&[3,2],&[0.1,-0.2,0.3,0.4,-0.1,0.2]));
        }
        p.push(t(&[2],&[0.95,1.05]));
        p.push(t(&[2,3],&[0.2,-0.3,0.4,0.1,0.3,-0.2]));
        p
    }
    fn layer(p:&[Tensor])->BlockWeights<'_>{
        BlockWeights{attention_norm:&p[0],q:&p[1],k:&p[2],v:&p[3],o:&p[4],
            ffn_norm:&p[5],gate:&p[6],up:&p[7],down:&p[8]}
    }
    const TRAIN_BUDGET:usize=1<<20;
    const IDS:[usize;3]=[0,1,0];
    const TARGETS:[Option<usize>;3]=[Some(1),None,Some(2)];
    fn loss(p:&[Tensor])->f64{
        let layers=[layer(&p[1..10]),layer(&p[10..19])];
        let m=LanguageModel::new(cfg(),&p[0],&layers,&p[19],&p[20]).unwrap();
        let logits=m.logits(&CpuReference,&IDS,TRAIN_BUDGET).unwrap();
        crate::training::cross_entropy(&logits,&TARGETS,TRAIN_BUDGET).unwrap().metrics.loss
    }
    fn gradients(p:&[Tensor])->ModelGrad{
        let layers=[layer(&p[1..10]),layer(&p[10..19])];
        let m=LanguageModel::new(cfg(),&p[0],&layers,&p[19],&p[20]).unwrap();
        m.loss_backward(&IDS,&TARGETS,TRAIN_BUDGET).unwrap()
    }
    fn flat_grad(g:&ModelGrad)->Vec<&Tensor>{
        let mut ts=vec![&g.embedding];
        for l in &g.blocks{ts.extend(l.tensors());}
        ts.extend([&g.final_norm,&g.head]);ts
    }
    #[test] fn full_model_all_parameters_finite_difference(){
        let p=parameters();let g=gradients(&p);
        assert_eq!(g.blocks.len(),2);
        assert_eq!(g.metrics.supervised_tokens,2);
        assert!((g.metrics.loss-loss(&p)).abs()<1e-10);
        let grads=flat_grad(&g);
        assert_eq!(grads.len(),p.len());
        for (i,(w,dw)) in p.iter().zip(grads).enumerate(){
            assert_eq!(w.shape(),dw.shape());
            for (j,&analytic) in values(dw).unwrap().iter().enumerate(){
                let shifted=|delta:f32|{
                    let mut data=values(w).unwrap().to_vec();data[j]+=delta;
                    let actual=data[j]-values(w).unwrap()[j];
                    let changed:Vec<Tensor>=p.iter().enumerate().map(|(k,old)|
                        if k==i{t(w.shape().dims(),&data)}else{t(old.shape().dims(),values(old).unwrap())}).collect();
                    (loss(&changed),actual)
                };
                let (lp,dp)=shifted(0.001);let (lm,dm)=shifted(-0.001);
                let numeric=(lp-lm)/(dp-dm) as f64;
                assert!((numeric-analytic as f64).abs()<2e-3,"parameter {i}, element {j}: {numeric} vs {analytic}");
            }
        }
        // Unused embedding row receives no gradient.
        assert_eq!(&values(&g.embedding).unwrap()[4..],&[0.,0.]);
    }

    #[test] fn full_model_directional_gradient_multiple_scales(){
        let p=parameters();
        for scale in [0.5_f32,1.0,2.0] {
            let weights:Vec<Tensor>=p.iter().map(|w|{
                let data:Vec<f32>=values(w).unwrap().iter().map(|&x|x*scale).collect();
                t(w.shape().dims(),&data)
            }).collect();
            let g=gradients(&weights);
            let grads=flat_grad(&g);
            for phase in 0..3 {
                let direction=|i:usize,j:usize| if (i+j+phase)%3==0 { -1.0_f32 } else { 0.5_f32 };
                let analytic:f64=grads.iter().enumerate().map(|(i,w)|
                    values(w).unwrap().iter().enumerate().map(|(j,&x)|x as f64*direction(i,j) as f64).sum::<f64>()
                ).sum();
                let shifted=|delta:f32|{
                    let changed:Vec<Tensor>=weights.iter().enumerate().map(|(i,w)|{
                        let data:Vec<f32>=values(w).unwrap().iter().enumerate().map(|(j,&x)|x+delta*direction(i,j)).collect();
                        t(w.shape().dims(),&data)
                    }).collect();
                    loss(&changed)
                };
                let eps=0.001_f32;
                let numeric=(shifted(eps)-shifted(-eps))/(2.0*eps as f64);
                assert!(numeric.is_finite() && analytic.is_finite());
                let error=(numeric-analytic).abs();
                assert!(error<0.003+0.02*numeric.abs().max(analytic.abs()),
                    "scale {scale}, phase {phase}: numeric={numeric}, analytic={analytic}, error={error}");
            }
        }
    }

    #[test] fn full_model_gradient_step_lowers_loss(){
        let p=parameters();let g=gradients(&p);let before=g.metrics.loss;
        let grads=flat_grad(&g);
        let updated:Vec<Tensor>=p.iter().zip(grads).map(|(w,dw)|{
            let next:Vec<f32>=values(w).unwrap().iter().zip(values(dw).unwrap())
                .map(|(&a,&b)|a-0.05*b).collect();
            t(w.shape().dims(),&next)
        }).collect();
        assert_ne!(values(&p[0]).unwrap(),values(&updated[0]).unwrap());
        assert_ne!(values(&p[4]).unwrap(),values(&updated[4]).unwrap());
        assert_ne!(values(&p[18]).unwrap(),values(&updated[18]).unwrap());
        assert_ne!(values(&p[20]).unwrap(),values(&updated[20]).unwrap());
        let after=loss(&updated);
        assert!(after<before,"one full gradient step: {before} -> {after}");
    }

    #[test] fn full_model_budget_and_targets(){
        let p=parameters();let layers=[layer(&p[1..10]),layer(&p[10..19])];
        let m=LanguageModel::new(cfg(),&p[0],&layers,&p[19],&p[20]).unwrap();
        assert!(matches!(m.loss_backward(&IDS,&TARGETS,1),Err(Error::Budget)));
        assert!(matches!(m.loss_backward(&IDS,&[None;3],TRAIN_BUDGET),Err(Error::Shape)));
        assert!(matches!(m.loss_backward(&IDS,&[Some(3),None,None],TRAIN_BUDGET),Err(Error::Shape)));
        assert!(matches!(m.loss_backward(&IDS,&[Some(1)],TRAIN_BUDGET),Err(Error::Shape)));
        assert!(matches!(m.loss_backward(&[0,3,0],&TARGETS,TRAIN_BUDGET),Err(Error::Shape)));
    }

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
        // Peak: input state (16), Q/K/V (48), attention output (16), scores (16).
        assert!(matches!(m.logits(&CpuReference,&[1,2],95),Err(Error::Budget)));
        assert!(m.logits(&CpuReference,&[1,2],96).is_ok());
        assert!(m.next_logits(&CpuReference,&[1,2],96).is_ok());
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

/// A session borrows its model, preventing accidental reuse with different weights.
pub struct IncrementalSession<'m,'a>{
    model:&'m LanguageModel<'a>,
    caches:Vec<crate::transformer::KvCache>,
    position:usize,
    capacity:usize,
    scratch:usize,
}
impl<'a> LanguageModel<'a>{
    /// Budget includes reserved KV payload and temporary activations, not weights.
    pub fn session(&self,capacity:usize,budget:usize)->Result<IncrementalSession<'_,'a>,Error>{
        if capacity==0 || capacity>self.max_context(){return Err(Error::Shape);}
        let per=self.hidden.checked_mul(capacity).and_then(|n|n.checked_mul(8)).ok_or(Error::Budget)?;
        let scratch=budget.checked_sub(per.checked_mul(self.blocks.len()).ok_or(Error::Budget)?).ok_or(Error::Budget)?;
        let mut caches=Vec::new();
        caches.try_reserve_exact(self.blocks.len()).map_err(|_|Error::Budget)?;
        for _ in self.blocks{caches.push(crate::transformer::KvCache::new(self.hidden,capacity,per)?);}
        Ok(IncrementalSession{model:self,caches,position:0,capacity,scratch})
    }
}
impl IncrementalSession<'_,'_>{
    pub fn len(&self)->usize{self.position}
    pub fn is_empty(&self)->bool{self.position==0}
    pub fn reset(&mut self){for c in &mut self.caches{c.reset();}self.position=0;}
    pub fn step(&mut self,b:&dyn Backend,id:usize)->Result<Tensor,Error>{
        if self.position>=self.capacity{return Err(Error::Budget);}
        let m=self.model;let budget=self.scratch;
        let result=(||{
            let mut state=m.embed(&[id],budget)?;
            for (layer,cache) in m.blocks.iter().zip(&mut self.caches){
                state=layer.forward_token(b,m.config.block,&state,cache,remaining(budget,&state)?)?;
            }
            m.project(b,state,budget)
        })();
        if result.is_ok(){self.position+=1;}else{
            for c in &mut self.caches{c.truncate(self.position)?;}
        }
        result
    }
}
#[cfg(test)]
mod session_tests{
    use super::*;
    use crate::backend::CpuReference;
    fn t(d:&[usize],v:&[f32])->Tensor{Tensor::from_f32(Shape::new(d).unwrap(),v.to_vec(),4096).unwrap()}
    #[test]fn multilayer_parity_reset_and_limits(){
        let e=t(&[3,2],&[1.,2.,-1.,0.5,0.3,-0.7]);
        let s=t(&[2],&[1.,0.8]);let w=t(&[2,2],&[0.2,0.3,-0.1,0.4]);
        let h=t(&[2,3],&[1.,2.,3.,4.,5.,6.]);
        let block=||BlockWeights{attention_norm:&s,q:&w,k:&w,v:&w,o:&w,ffn_norm:&s,gate:&w,up:&w,down:&w};
        let layers=[block(),block()];
        let m=LanguageModel::new(ModelConfig{block:BlockConfig{heads:1,epsilon:1e-5},max_context:3},&e,&layers,&s,&h).unwrap();
        assert!(m.session(3,95).is_err());
        let mut session=m.session(3,4096).unwrap();
        let full=m.logits(&CpuReference,&[0,1,2],4096).unwrap();
        for i in 0..3{
            let y=session.step(&CpuReference,i).unwrap();
            for (a,b) in values(&y).unwrap().iter().zip(&values(&full).unwrap()[i*3..i*3+3]){assert!((a-b).abs()<2e-5);}
        }
        assert!(session.step(&CpuReference,0).is_err());
        session.reset();assert!(session.is_empty());
        assert!(session.step(&CpuReference,3).is_err());assert!(session.is_empty());
        assert!(session.step(&CpuReference,0).is_ok());
        let mut tiny=m.session(3,96).unwrap();
        assert!(tiny.step(&CpuReference,0).is_err());assert!(tiny.is_empty());
    }
}

impl IncrementalSession<'_,'_>{pub(crate) fn scratch_budget(&self)->usize{self.scratch}}
