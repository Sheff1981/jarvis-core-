//! Native supervised loss, head-only training and transactional full-model AdamW.
//! Reference CPU implementation for small FP32 models.
use crate::{backend::Backend,language::{LanguageModel,ModelConfig},transformer::BlockWeights,storage::{Storage,Tensor},tensor::Shape,Error};

fn f32_values(t:&Tensor)->Result<&[f32],Error>{
    match t.storage(){Storage::F32(v)=>Ok(v),_=>Err(Error::Shape)}
}
fn left(budget:usize,live:&[&Tensor])->Result<usize,Error>{
    live.iter().try_fold(budget,|b,t|b.checked_sub(t.shape().bytes(4)?).ok_or(Error::Budget))
}
fn zeros<T:Default+Clone>(n:usize)->Result<Vec<T>,Error>{
    let mut v=Vec::new();v.try_reserve_exact(n).map_err(|_|Error::Budget)?;
    v.resize(n,T::default());Ok(v)
}

#[derive(Clone,Copy,Debug)]
pub struct Metrics{
    pub loss:f64,
    pub accuracy:f64,
    pub supervised_tokens:usize,
}
#[derive(Debug)]
pub struct LossGradient{
    pub metrics:Metrics,
    pub gradient:Tensor,
}

/// Mean categorical cross entropy. None masks a position; targets otherwise
/// contain the desired next token, not the current input token.
pub fn cross_entropy(logits:&Tensor,targets:&[Option<usize>],budget:usize)->Result<LossGradient,Error>{
    let d=logits.shape().dims();
    if d.len()!=2 || d[0]!=targets.len() || targets.iter().flatten().any(|&id|id>=d[1]){
        return Err(Error::Shape);
    }
    let count=targets.iter().flatten().count();
    if count==0{return Err(Error::Shape);}
    let values=f32_values(logits)?;
    if logits.shape().bytes(4)?>budget{return Err(Error::Budget);}
    let mut grad:Vec<f32>=zeros(values.len())?;
    let (mut loss,mut correct)=(0.0,0usize);
    for (i,(row,target)) in values.chunks_exact(d[1]).zip(targets).enumerate(){
        let Some(target)=*target else{continue;};
        let mut best=0;
        for j in 1..row.len(){if row[j]>row[best]{best=j;}}
        let peak=row[best] as f64;
        let sum=row.iter().map(|&x|(x as f64-peak).exp()).sum::<f64>();
        loss+=(peak-row[target] as f64)+sum.ln();
        correct+=usize::from(best==target);
        for (j,&x) in row.iter().enumerate(){
            let p=(x as f64-peak).exp()/sum;
            grad[i*d[1]+j]=((p-if j==target{1.0}else{0.0})/count as f64) as f32;
        }
    }
    let metrics=Metrics{loss:loss/count as f64,accuracy:correct as f64/count as f64,supervised_tokens:count};
    if !metrics.loss.is_finite(){return Err(Error::NonFinite);}
    Ok(LossGradient{metrics,gradient:Tensor::from_f32(logits.shape().clone(),grad,budget)?})
}

/// dW = X^T * dLogits; accumulation in f64 and no copied transpose.
pub fn head_gradient(features:&Tensor,dlogits:&Tensor,budget:usize)->Result<Tensor,Error>{
    let (x,d)=(features.shape().dims(),dlogits.shape().dims());
    if x.len()!=2 || d.len()!=2 || x[0]!=d[0]{return Err(Error::Shape);}
    let shape=Shape::new(&[x[1],d[1]])?;
    if shape.elements()>crate::PARAMETER_LIMIT || shape.elements().checked_mul(x[0]).ok_or(Error::Budget)?>crate::DENSE_WORK_LIMIT
        || shape.bytes(4)?>budget{return Err(Error::Budget);}
    let (xv,dv)=(f32_values(features)?,f32_values(dlogits)?);
    let mut out=Vec::new();
    out.try_reserve_exact(shape.elements()).map_err(|_|Error::Budget)?;
    for h in 0..x[1]{
        for j in 0..d[1]{
            let sum=(0..x[0]).map(|i|xv[i*x[1]+h] as f64*dv[i*d[1]+j] as f64).sum::<f64>();
            out.push(sum as f32);
        }
    }
    Tensor::from_f32(shape,out,budget)
}

#[derive(Clone,Copy,Debug)]
pub struct AdamWConfig {
    pub learning_rate:f64,
    pub beta1:f64,
    pub beta2:f64,
    pub epsilon:f64,
    pub weight_decay:f64,
    pub clip_norm:Option<f64>,
}
impl AdamWConfig{
    fn validate(self)->Result<(),Error>{
        if !self.learning_rate.is_finite() || self.learning_rate<=0.0
            || !self.beta1.is_finite() || !(0.0..1.0).contains(&self.beta1)
            || !self.beta2.is_finite() || !(0.0..1.0).contains(&self.beta2)
            || !self.epsilon.is_finite() || self.epsilon<=0.0
            || !self.weight_decay.is_finite() || self.weight_decay<0.0
            || self.clip_norm.is_some_and(|x|!x.is_finite() || x<=0.0){
            return Err(Error::Shape);
        }
        Ok(())
    }
}

pub struct AdamW{
    config:AdamWConfig,
    shape:Shape,
    step:u64,
    first:Vec<f64>,
    second:Vec<f64>,
}
impl AdamW{
    /// Budget covers persistent moment payloads. One optimizer owns one tensor.
    pub fn new(shape:Shape,config:AdamWConfig,budget:usize)->Result<Self,Error>{
        config.validate()?;
        let n=shape.elements();
        if n>crate::PARAMETER_LIMIT || shape.bytes(16)?>budget{return Err(Error::Budget);}
        Ok(Self{config,shape,step:0,first:zeros(n)?,second:zeros(n)?})
    }
    pub fn steps(&self)->u64{self.step}

    /// Budget covers new weights + staged moments; old weights, gradients and
    /// persistent optimizer state belong to caller. Commit only after validation.
    pub fn update(&mut self,weights:&Tensor,gradient:&Tensor,budget:usize)->Result<Tensor,Error>{
        let g=f32_values(gradient)?;
        let norm=g.iter().map(|&x|(x as f64).powi(2)).sum::<f64>().sqrt();
        let scale=self.config.clip_norm.map_or(1.0,|cap|if norm>cap{cap/norm}else{1.0});
        let (tensor,next)=self.prepare(weights,gradient,scale,budget)?;
        *self=next;
        Ok(tensor)
    }

    // Shared arithmetic for per-tensor and globally clipped model updates.
    // Immutable staging enables all-or-nothing updates across many tensors.
    fn prepare(&self,weights:&Tensor,gradient:&Tensor,scale:f64,budget:usize)
        ->Result<(Tensor,Self),Error>{
        if weights.shape()!=&self.shape || gradient.shape()!=&self.shape{return Err(Error::Shape);}
        let (w,g)=(f32_values(weights)?,f32_values(gradient)?);
        if self.shape.bytes(20)?>budget{return Err(Error::Budget);}
        let step=self.step.checked_add(1).ok_or(Error::Budget)?;
        let c=self.config;
        let bc1=1.0-c.beta1.powf(step as f64);
        let bc2=1.0-c.beta2.powf(step as f64);
        let mut first=Vec::new();let mut second=Vec::new();let mut out=Vec::new();
        first.try_reserve_exact(w.len()).map_err(|_|Error::Budget)?;
        second.try_reserve_exact(w.len()).map_err(|_|Error::Budget)?;
        out.try_reserve_exact(w.len()).map_err(|_|Error::Budget)?;
        for i in 0..w.len(){
            let (m,v,next)=adamw_candidate(c,bc1,bc2,self.first[i],self.second[i],w[i],g[i],scale);
            if !m.is_finite() || !v.is_finite() || !next.is_finite(){return Err(Error::NonFinite);}
            first.push(m);second.push(v);out.push(next);
        }
        let tensor=Tensor::from_f32(self.shape.clone(),out,budget)?;
        Ok((tensor,Self{config:c,shape:self.shape.clone(),step,first,second}))
    }
}

// Shared arithmetic for allocating reference and two-pass in-place transaction.
fn adamw_candidate(c:AdamWConfig,bc1:f64,bc2:f64,first:f64,second:f64,w:f32,g:f32,scale:f64)->(f64,f64,f32){
    let grad=g as f64*scale;
    let m=c.beta1*first+(1.0-c.beta1)*grad;
    let v=c.beta2*second+(1.0-c.beta2)*grad*grad;
    let next=w as f64-c.learning_rate*(m/bc1/((v/bc2).sqrt()+c.epsilon)+c.weight_decay*w as f64);
    (m,v,next as f32)
}
/// Full model owns FP32 parameters and FP64 AdamW moments.
/// Parameter order: embedding; for each block attention_norm, q, k, v, o,
/// ffn_norm, gate, up, down; then final_norm and independent output head.
pub struct FullModelTrainer{
    config:ModelConfig,
    optimizer_config:AdamWConfig,
    weights:Vec<Tensor>,
    optimizers:Vec<AdamW>,
    elements:usize,
    steps:u64,
}

#[derive(Debug)]
pub struct FullStep{
    /// Metrics measured before this update.
    pub metrics:Metrics,
    pub step:u64,
    /// Unclipped combined L2 norm across the entire model.
    pub gradient_norm:f64,
    pub gradient_scale:f64,
}

fn with_parameters<R>(config:ModelConfig,p:&[Tensor],
    f:impl FnOnce(&LanguageModel<'_>)->Result<R,Error>)->Result<R,Error>{
    if p.len()<12 || (p.len()-3)%9!=0{return Err(Error::Shape);}
    let mut layers=Vec::new();
    layers.try_reserve_exact((p.len()-3)/9).map_err(|_|Error::Budget)?;
    for v in p[1..p.len()-2].chunks_exact(9){
        layers.push(BlockWeights{attention_norm:&v[0],q:&v[1],k:&v[2],v:&v[3],o:&v[4],
            ffn_norm:&v[5],gate:&v[6],up:&v[7],down:&v[8]});
    }
    let model=LanguageModel::new(config,&p[0],&layers,&p[p.len()-2],&p[p.len()-1])?;
    f(&model)
}

impl FullModelTrainer{
    /// Persistent numeric budget includes transferred weights and both moments:
    /// 20 bytes per scalar parameter. Metadata is excluded.
    pub fn new(config:ModelConfig,weights:Vec<Tensor>,optimizer_config:AdamWConfig,
        budget:usize)->Result<Self,Error>{
        optimizer_config.validate()?;
        with_parameters(config,&weights,|_|Ok(()))?;
        let elements=weights.iter().try_fold(0usize,|sum,w|
            sum.checked_add(w.shape().elements()).ok_or(Error::Budget))?;
        if elements.checked_mul(20).ok_or(Error::Budget)?>budget{return Err(Error::Budget);}
        let mut optimizers=Vec::new();
        optimizers.try_reserve_exact(weights.len()).map_err(|_|Error::Budget)?;
        for w in &weights{
            optimizers.push(AdamW::new(w.shape().clone(),optimizer_config,w.shape().bytes(16)?)?);
        }
        Ok(Self{config,optimizer_config,weights,optimizers,elements,steps:0})
    }

    pub fn steps(&self)->u64{self.steps}
    pub fn parameter_count(&self)->usize{self.elements}
    pub fn weights(&self)->&[Tensor]{&self.weights}
    /// Read-only optimizer migration: canonical parameter order, no reset.
    pub fn optimizer_moments(&self,index:usize)->Option<(&[f64],&[f64])>{
        self.optimizers.get(index).map(|o|(o.first.as_slice(),o.second.as_slice()))
    }
    pub fn config(&self)->ModelConfig{self.config}
    pub fn optimizer_config(&self)->AdamWConfig{self.optimizer_config}

    /// Change the update rate without resetting weights, moments or step counters.
    pub fn set_learning_rate(&mut self, learning_rate:f64)->Result<(),Error>{
        let config=AdamWConfig{learning_rate,..self.optimizer_config};
        config.validate()?;
        self.optimizer_config=config;
        for opt in &mut self.optimizers{opt.config.learning_rate=learning_rate;}
        Ok(())
    }

    /// Extend the context limit without resetting learned weights or AdamW moments.
    /// Actual forward/backward allocations remain subject to caller budgets.
    pub fn extend_context(&mut self, max_context:usize)->Result<(),Error>{
        if max_context<self.config.max_context || max_context>2048{return Err(Error::Budget);}
        let config=ModelConfig{max_context,..self.config};
        with_parameters(config,&self.weights,|_|Ok(()))?;
        self.config=config;
        Ok(())
    }

    /// Borrow the current trained model for inference without copying weights.
    pub fn with_model<R>(&self,f:impl FnOnce(&LanguageModel<'_>)->Result<R,Error>)->Result<R,Error>{
        with_parameters(self.config,&self.weights,f)
    }

    /// Evaluation does not update weights or optimizer state.
    pub fn evaluate(&self,ids:&[usize],targets:&[Option<usize>],budget:usize)->Result<Metrics,Error>{
        self.with_model(|model|{
            let logits=model.logits(&crate::backend::CpuReference,ids,budget)?;
            Ok(cross_entropy(&logits,targets,left(budget,&[&logits])?)?.metrics)
        })
    }

    /// Temporary numeric budget excludes old persistent weights and moments.
    /// Backward activations and the subsequent gradients + staged state must
    /// each fit. The latter requires 24 bytes per parameter.
    /// Any failure preserves every weight, moment and step counter.
    pub fn step(&mut self,ids:&[usize],targets:&[Option<usize>],budget:usize)->Result<FullStep,Error>{
        if self.elements.checked_mul(4).ok_or(Error::Budget)?>budget{return Err(Error::Budget);}
        let profile=std::env::var_os("JARVIS_PROFILE_STEP").is_some();
        let total=std::time::Instant::now();
        let grad=self.with_model(|model|model.loss_backward(ids,targets,budget))?;
        let model_time=total.elapsed();
        let mut tensors=Vec::new();
        tensors.try_reserve_exact(self.weights.len()).map_err(|_|Error::Budget)?;
        tensors.push(&grad.embedding);
        for layer in &grad.blocks{tensors.extend(layer.tensors());}
        tensors.extend([&grad.final_norm,&grad.head]);
        let (gradient_norm,gradient_scale)=self.apply_gradients(&tensors,budget)?;
        if profile { eprintln!("STEP_PROFILE step={} model_s={:.9} total_s={:.9}",self.steps,model_time.as_secs_f64(),total.elapsed().as_secs_f64()); }
        Ok(FullStep{metrics:grad.metrics,step:self.steps,gradient_norm,gradient_scale})
    }


    /// Accumulate token-weighted microbatch gradients at unchanged weights,
    /// then clip once and commit one AdamW update. Numeric scratch only.
    pub fn step_batch(&mut self,batch:&[crate::corpus::TrainingWindow],budget:usize)->Result<FullStep,Error>{
        if batch.is_empty(){return Err(Error::Shape);}
        let accum_bytes=self.elements.checked_mul(8).ok_or(Error::Budget)?;
        let scratch=budget.checked_sub(accum_bytes).ok_or(Error::Budget)?;
        if scratch<self.elements.checked_mul(4).ok_or(Error::Budget)?{return Err(Error::Budget);}
        let mut sums:Vec<Vec<f64>>=Vec::new();
        sums.try_reserve_exact(self.weights.len()).map_err(|_|Error::Budget)?;
        for w in &self.weights{sums.push(zeros(w.shape().elements())?);}
        let (mut loss,mut accuracy,mut count)=(0.0,0.0,0usize);
        for window in batch{
            let grad=self.with_model(|model|model.loss_backward(&window.inputs,&window.targets,scratch))?;
            let n=grad.metrics.supervised_tokens;
            count=count.checked_add(n).ok_or(Error::Budget)?;
            loss+=grad.metrics.loss*n as f64;
            accuracy+=grad.metrics.accuracy*n as f64;
            let mut tensors=vec![&grad.embedding];
            for layer in &grad.blocks{tensors.extend(layer.tensors());}
            tensors.extend([&grad.final_norm,&grad.head]);
            if tensors.len()!=sums.len(){return Err(Error::Shape);}
            for ((sum,g),w) in sums.iter_mut().zip(tensors).zip(&self.weights){
                if g.shape()!=w.shape(){return Err(Error::Shape);}
                for (a,&v) in sum.iter_mut().zip(f32_values(g)?){*a+=v as f64*n as f64;if !a.is_finite(){return Err(Error::NonFinite);}}
            }
        }
        if count==0 || !loss.is_finite() || !accuracy.is_finite(){return Err(Error::NonFinite);}
        let mut gradients=Vec::new();
        gradients.try_reserve_exact(self.weights.len()).map_err(|_|Error::Budget)?;
        for (sum,w) in sums.into_iter().zip(&self.weights){
            let mut values=zeros::<f32>(sum.len())?;
            for (v,s) in values.iter_mut().zip(sum){*v=(s/count as f64) as f32;}
            gradients.push(Tensor::from_f32(w.shape().clone(),values,w.shape().bytes(4)?)?);
        }
        let refs=gradients.iter().collect::<Vec<_>>();
        let (gradient_norm,gradient_scale)=self.apply_gradients(&refs,budget)?;
        Ok(FullStep{metrics:Metrics{loss:loss/count as f64,accuracy:accuracy/count as f64,supervised_tokens:count},step:self.steps,gradient_norm,gradient_scale})
    }

    fn apply_gradients(&mut self,gradients:&[&Tensor],budget:usize)->Result<(f64,f64),Error>{
        if gradients.len()!=self.weights.len(){return Err(Error::Shape);}
        let profile=std::env::var_os("JARVIS_PROFILE_STEP").is_some();
        let timer=std::time::Instant::now();
        let mut sum=0.0;
        for (w,g) in self.weights.iter().zip(gradients){
            if w.shape()!=g.shape(){return Err(Error::Shape);}
            for &x in f32_values(g)?{sum+=(x as f64).powi(2);}
        }
        let norm=sum.sqrt();
        let norm_time=timer.elapsed();
        if !norm.is_finite(){return Err(Error::NonFinite);}
        let scale=self.optimizer_config.clip_norm.map_or(1.0,|cap|if norm>cap{cap/norm}else{1.0});
        // Only gradient payload is live scratch here. First verify every candidate
        // without mutating state; second pass commits the same arithmetic in place.
        // This removes the additional 20 bytes/parameter shadow model.
        left(budget,gradients)?;
        let next_step=self.steps.checked_add(1).ok_or(Error::Budget)?;
        if self.optimizers.len()!=self.weights.len(){return Err(Error::Shape);}
        for ((w,opt),g) in self.weights.iter().zip(&self.optimizers).zip(gradients){
            let (wdata,gdata)=(f32_values(w)?,f32_values(g)?);
            if opt.shape!=*w.shape() || opt.first.len()!=wdata.len() || opt.second.len()!=wdata.len() || opt.step!=self.steps{return Err(Error::Shape);}
            let c=opt.config;
            let bc1=1.0-c.beta1.powf(next_step as f64);
            let bc2=1.0-c.beta2.powf(next_step as f64);
            for i in 0..wdata.len(){
                let (m,v,next)=adamw_candidate(c,bc1,bc2,opt.first[i],opt.second[i],wdata[i],gdata[i],scale);
                if !m.is_finite() || !v.is_finite() || !next.is_finite(){return Err(Error::NonFinite);}
            }
        }
        let preflight_time=timer.elapsed();
        // All shapes, indices, arithmetic and step counters were verified above.
        // No allocations or recoverable errors during commit.
        for ((w,opt),g) in self.weights.iter_mut().zip(&mut self.optimizers).zip(gradients){
            let wdata=w.f32_mut().expect("preflight verified FP32 weights");
            let gdata=f32_values(g).expect("preflight verified FP32 gradients");
            let c=opt.config;
            let bc1=1.0-c.beta1.powf(next_step as f64);
            let bc2=1.0-c.beta2.powf(next_step as f64);
            for i in 0..wdata.len(){
                let (m,v,next)=adamw_candidate(c,bc1,bc2,opt.first[i],opt.second[i],wdata[i],gdata[i],scale);
                opt.first[i]=m;opt.second[i]=v;wdata[i]=next;
            }
            opt.step=next_step;
        }
        self.steps=next_step;
        if profile { eprintln!("ADAMW_PROFILE step={} norm_s={:.9} preflight_s={:.9} commit_s={:.9}",self.steps,norm_time.as_secs_f64(),(preflight_time-norm_time).as_secs_f64(),(timer.elapsed()-preflight_time).as_secs_f64()); }
        Ok((norm,scale))
    }
}


/// Versioned, little-endian training snapshots. No external runtime required.
pub mod checkpoint {
    use super::*;
    use std::{fs::{self,File,OpenOptions},io::{self,Read,Write},path::Path};
    const MAGIC:&[u8;8]=b"JRVCKP01";
    #[derive(Debug)]
    pub enum CheckpointError { Invalid, Integrity, Model(Error), Io(io::Error) }
    impl From<Error> for CheckpointError { fn from(e:Error)->Self{Self::Model(e)} }
    impl From<io::Error> for CheckpointError { fn from(e:io::Error)->Self{Self::Io(e)} }
    type Result<T>=std::result::Result<T,CheckpointError>;

    /// Standard SHA-256 for artifact integrity, with fixed-size working storage and no dependencies.
    pub fn sha256(bytes:&[u8])->[u8;32]{
        const K:[u32;64]=[
          0x428a2f98,0x71374491,0xb5c0fbcf,0xe9b5dba5,0x3956c25b,0x59f111f1,0x923f82a4,0xab1c5ed5,
          0xd807aa98,0x12835b01,0x243185be,0x550c7dc3,0x72be5d74,0x80deb1fe,0x9bdc06a7,0xc19bf174,
          0xe49b69c1,0xefbe4786,0x0fc19dc6,0x240ca1cc,0x2de92c6f,0x4a7484aa,0x5cb0a9dc,0x76f988da,
          0x983e5152,0xa831c66d,0xb00327c8,0xbf597fc7,0xc6e00bf3,0xd5a79147,0x06ca6351,0x14292967,
          0x27b70a85,0x2e1b2138,0x4d2c6dfc,0x53380d13,0x650a7354,0x766a0abb,0x81c2c92e,0x92722c85,
          0xa2bfe8a1,0xa81a664b,0xc24b8b70,0xc76c51a3,0xd192e819,0xd6990624,0xf40e3585,0x106aa070,
          0x19a4c116,0x1e376c08,0x2748774c,0x34b0bcb5,0x391c0cb3,0x4ed8aa4a,0x5b9cca4f,0x682e6ff3,
          0x748f82ee,0x78a5636f,0x84c87814,0x8cc70208,0x90befffa,0xa4506ceb,0xbef9a3f7,0xc67178f2];
        let mut h=[0x6a09e667u32,0xbb67ae85,0x3c6ef372,0xa54ff53a,0x510e527f,0x9b05688c,0x1f83d9ab,0x5be0cd19];
        let mut block=|b:&[u8]|{
            let mut w=[0u32;64];
            for (i,c) in b.chunks_exact(4).enumerate(){w[i]=u32::from_be_bytes(c.try_into().unwrap());}
            for i in 16..64{
                let x=w[i-15];let y=w[i-2];
                w[i]=w[i-16].wrapping_add(x.rotate_right(7)^x.rotate_right(18)^(x>>3))
                    .wrapping_add(w[i-7]).wrapping_add(y.rotate_right(17)^y.rotate_right(19)^(y>>10));
            }
            let [mut a,mut b,mut c,mut d,mut e,mut f,mut g,mut z]=h;
            for i in 0..64{
                let t1=z.wrapping_add(e.rotate_right(6)^e.rotate_right(11)^e.rotate_right(25))
                    .wrapping_add((e&f)^(!e&g)).wrapping_add(K[i]).wrapping_add(w[i]);
                let t2=(a.rotate_right(2)^a.rotate_right(13)^a.rotate_right(22)).wrapping_add((a&b)^(a&c)^(b&c));
                z=g;g=f;f=e;e=d.wrapping_add(t1);d=c;c=b;b=a;a=t1.wrapping_add(t2);
            }
            for (x,y) in h.iter_mut().zip([a,b,c,d,e,f,g,z]){*x=x.wrapping_add(y);}
        };
        let mut chunks=bytes.chunks_exact(64);
        for b in &mut chunks{block(b);}
        let r=chunks.remainder();let mut tail=[0u8;128];
        tail[..r.len()].copy_from_slice(r);tail[r.len()]=128;
        let size=if r.len()<56{64}else{128};
        tail[size-8..size].copy_from_slice(&(bytes.len() as u64).wrapping_mul(8).to_be_bytes());
        for b in tail[..size].chunks_exact(64){block(b);}
        let mut out=[0u8;32];
        for (c,x) in out.chunks_exact_mut(4).zip(h){c.copy_from_slice(&x.to_be_bytes());}
        out
    }

    fn put(out:&mut Vec<u8>,n:u64){out.extend(n.to_le_bytes());}
    struct Reader<'a>(&'a [u8]);
    impl Reader<'_>{
        fn take(&mut self,n:usize)->Result<&[u8]>{
            if n>self.0.len(){return Err(CheckpointError::Invalid);}
            let (a,b)=self.0.split_at(n);self.0=b;Ok(a)
        }
        fn u64(&mut self)->Result<u64>{Ok(u64::from_le_bytes(self.take(8)?.try_into().unwrap()))}
        fn usize(&mut self)->Result<usize>{usize::try_from(self.u64()?).map_err(|_|CheckpointError::Invalid)}
        fn f64(&mut self)->Result<f64>{Ok(f64::from_bits(self.u64()?))}
        fn f32(&mut self)->Result<f32>{Ok(f32::from_le_bytes(self.take(4)?.try_into().unwrap()))}
    }

    impl FullModelTrainer{
        /// Output budget covers the entire serialized image including the hash.
        pub fn checkpoint_bytes(&self,budget:usize)->Result<Vec<u8>>{
            // 8 magic + 11 u64 fields + 32 digest, plus rank/dims and data.
            let mut size=128usize;
            for w in &self.weights{
                size=size.checked_add(8+8*w.shape().dims().len()).and_then(|n|n.checked_add(w.shape().bytes(20).ok()?)).ok_or(Error::Budget)?;
            }
            if size>budget{return Err(Error::Budget.into());}
            let mut out=Vec::new();out.try_reserve_exact(size).map_err(|_|Error::Budget)?;
            out.extend(MAGIC);
            put(&mut out,self.config.block.heads as u64);
            put(&mut out,self.config.block.epsilon.to_bits() as u64);
            put(&mut out,self.config.max_context as u64);
            put(&mut out,self.steps);
            let c=self.optimizer_config;
            for v in [c.learning_rate,c.beta1,c.beta2,c.epsilon,c.weight_decay,c.clip_norm.unwrap_or(0.0)]{put(&mut out,v.to_bits());}
            put(&mut out,self.weights.len() as u64);
            for (w,o) in self.weights.iter().zip(&self.optimizers){
                put(&mut out,w.shape().dims().len() as u64);
                for &d in w.shape().dims(){put(&mut out,d as u64);}
                for &v in f32_values(w)?{out.extend(v.to_le_bytes());}
                for v in o.first.iter().chain(&o.second){put(&mut out,v.to_bits());}
            }
            let hash=sha256(&out);out.extend(hash);
            debug_assert_eq!(out.len(),size);
            Ok(out)
        }

        /// Input belongs to caller; budget is restored numeric state (20 bytes/parameter).
        pub fn from_checkpoint(bytes:&[u8],budget:usize)->Result<Self>{
            if bytes.len()<128{return Err(CheckpointError::Invalid);}
            let (body,digest)=bytes.split_at(bytes.len()-32);
            if sha256(body).as_slice()!=digest{return Err(CheckpointError::Integrity);}
            let mut r=Reader(body);
            if r.take(8)?!=MAGIC{return Err(CheckpointError::Invalid);}
            let heads=r.usize()?;let eps=u32::try_from(r.u64()?).map_err(|_|CheckpointError::Invalid)?;
            let config=ModelConfig{block:crate::transformer::BlockConfig{heads,epsilon:f32::from_bits(eps)},max_context:r.usize()?};
            let steps=r.u64()?;
            let (learning_rate,beta1,beta2,epsilon,weight_decay,clip)=(r.f64()?,r.f64()?,r.f64()?,r.f64()?,r.f64()?,r.f64()?);
            let c=AdamWConfig{learning_rate,beta1,beta2,epsilon,weight_decay,clip_norm:if clip==0.0{None}else{Some(clip)}};
            c.validate()?;
            let count=r.usize()?;
            if count<12 || (count-3)%9!=0 || count>r.0.len()/36{return Err(CheckpointError::Invalid);}
            let (mut weights,mut optimizers)=(Vec::new(),Vec::new());
            weights.try_reserve_exact(count).map_err(|_|Error::Budget)?;
            optimizers.try_reserve_exact(count).map_err(|_|Error::Budget)?;
            let mut free=budget;let mut elements=0usize;
            for _ in 0..count{
                let rank=r.usize()?;
                if !(1..=2).contains(&rank){return Err(CheckpointError::Invalid);}
                let mut dims=[0usize;2];
                for d in &mut dims[..rank]{*d=r.usize()?;}
                let shape=Shape::new(&dims[..rank])?;let n=shape.elements();
                let required=shape.bytes(20)?;
                if n>crate::PARAMETER_LIMIT || required>free{return Err(Error::Budget.into());}
                if required>r.0.len(){return Err(CheckpointError::Invalid);}
                free-=required;elements=elements.checked_add(n).ok_or(Error::Budget)?;
                let (mut w,mut first,mut second)=(zeros::<f32>(n)?,zeros::<f64>(n)?,zeros::<f64>(n)?);
                for v in &mut w{*v=r.f32()?;}
                for v in &mut first{*v=r.f64()?;if !v.is_finite(){return Err(Error::NonFinite.into());}}
                for v in &mut second{*v=r.f64()?;if !v.is_finite() || *v<0.0{return Err(CheckpointError::Invalid);}}
                if steps==0 && first.iter().chain(&second).any(|&v|v!=0.0){return Err(CheckpointError::Invalid);}
                let tensor=Tensor::from_f32(shape.clone(),w,shape.bytes(4)?)?;
                weights.push(tensor);optimizers.push(AdamW{config:c,shape,step:steps,first,second});
            }
            if !r.0.is_empty(){return Err(CheckpointError::Invalid);}
            with_parameters(config,&weights,|_|Ok(()))?;
            Ok(Self{config,optimizer_config:c,weights,optimizers,elements,steps})
        }

        /// Publish an immutable checkpoint atomically via a same-directory hard link.
        /// Existing destinations are never overwritten. Filesystem must support hard links.
        /// A crash before publication may leave a .tmp file; previous checkpoints survive.
        pub fn save_checkpoint(&self,path:&Path,budget:usize)->Result<()>{
            let bytes=self.checkpoint_bytes(budget)?;
            let mut name=path.as_os_str().to_os_string();name.push(".tmp");
            let tmp=std::path::PathBuf::from(name);
            let mut f=OpenOptions::new().write(true).create_new(true).open(&tmp)?;
            let result=(||->Result<()>{
                f.write_all(&bytes)?;f.sync_all()?;drop(f);
                fs::hard_link(&tmp,path)?;
                Ok(())
            })();
            let cleanup=fs::remove_file(&tmp);
            result?;
            cleanup?;
            #[cfg(unix)]
            {
                let parent=path.parent().filter(|p|!p.as_os_str().is_empty()).unwrap_or(Path::new("."));
                File::open(parent)?.sync_all()?;
            }
            Ok(())
        }

        /// Separate caps for the file image and restored numeric state.
        pub fn load_checkpoint(path:&Path,file_budget:usize,state_budget:usize)->Result<Self>{
            let mut f=File::open(path)?;
            let n=usize::try_from(f.metadata()?.len()).map_err(|_|Error::Budget)?;
            if n>file_budget{return Err(Error::Budget.into());}
            let mut bytes=zeros::<u8>(n)?;f.read_exact(&mut bytes)?;
            if f.read(&mut [0u8;1])?!=0{return Err(CheckpointError::Invalid);}
            Self::from_checkpoint(&bytes,state_budget)
        }
    }

    #[cfg(test)]
    mod hash_tests{
        use super::*;
        #[test] fn sha256_known_vectors(){
            let hex=|b:&[u8]|sha256(b).iter().map(|x|format!("{x:02x}")).collect::<String>();
            assert_eq!(hex(b""),"e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855");
            assert_eq!(hex(b"abc"),"ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad");
            assert_eq!(hex(b"abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq"),"248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1");
        }
    }
}


/// Deterministic next-token corpus training. Documents are independent; windows
/// share one boundary token so no target transition disappears at a split.
pub mod corpus {
    use super::*;
    use crate::tokenizer::{ByteBpe,BOS,EOS};
    use std::{collections::HashSet,io::Read,path::Path,sync::atomic::{AtomicBool,Ordering}};

    #[derive(Clone,Copy,Debug)]
    pub struct CorpusLimits {
        pub context:usize,
        pub max_document_bytes:usize,
        /// Total stored token IDs across both splits, including window boundaries.
        pub max_total_tokens:usize,
    }
    #[derive(Debug)]
    pub enum CorpusError { Model(Error), Io(std::io::Error), DuplicateDocument, InvalidText }
    impl From<Error> for CorpusError{fn from(e:Error)->Self{Self::Model(e)}}
    impl From<std::io::Error> for CorpusError{fn from(e:std::io::Error)->Self{Self::Io(e)}}
    type Result<T>=std::result::Result<T,CorpusError>;

    #[derive(Debug)]
    pub struct Example { tokens:Vec<usize> }
    impl Example {
        pub fn inputs(&self)->&[usize]{&self.tokens[..self.tokens.len()-1]}
        pub fn next_tokens(&self)->&[usize]{&self.tokens[1..]}
        fn targets(&self,budget:usize)->Result<(Vec<Option<usize>>,usize)>{
            let n=self.next_tokens().len();
            let bytes=n.checked_mul(std::mem::size_of::<Option<usize>>()).ok_or(Error::Budget)?;
            let left=budget.checked_sub(bytes).ok_or(Error::Budget)?;
            let mut out=Vec::new();out.try_reserve_exact(n).map_err(|_|Error::Budget)?;
            // BOS and role tokens cannot occur as targets in plain-text documents.
            // EOS is intentionally supervised; literal role strings remain ordinary bytes.
            out.extend(self.next_tokens().iter().map(|&id|Some(id)));
            Ok((out,left))
        }
    }

    #[derive(Debug)]
    pub struct Corpus {
        train:Vec<Example>,
        validation:Vec<Example>,
        pub train_documents:usize,
        pub validation_documents:usize,
        pub stored_tokens:usize,
        vocab:usize,
        context:usize,
    }
    impl Corpus {
        /// Explicit document-level splits; reject exact duplicate trimmed text
        /// across or within splits. Similar/near-duplicate documents are not detected.
        pub fn from_documents<'a>(
            tokenizer:&ByteBpe,train:impl IntoIterator<Item=&'a str>,
            validation:impl IntoIterator<Item=&'a str>,limits:CorpusLimits
        )->Result<Self>{
            if limits.context==0 || limits.context>1_000_001 || limits.max_document_bytes==0 {
                return Err(Error::Shape.into());
            }
            let mut seen=HashSet::new();
            let mut stored_tokens=0;
            let (train,train_documents)=Self::split(tokenizer,train,limits,&mut seen,&mut stored_tokens)?;
            let (validation,validation_documents)=Self::split(tokenizer,validation,limits,&mut seen,&mut stored_tokens)?;
            if train.is_empty() || validation.is_empty(){return Err(Error::Shape.into());}
            Ok(Self{train,validation,train_documents,validation_documents,stored_tokens,
                vocab:tokenizer.vocab_size(),context:limits.context})
        }
        fn split<'a>(tokenizer:&ByteBpe,docs:impl IntoIterator<Item=&'a str>,limits:CorpusLimits,
            seen:&mut HashSet<&'a str>,stored:&mut usize)->Result<(Vec<Example>,usize)>{
            let mut examples=Vec::new();let mut count=0usize;
            for raw in docs{
                if raw.len()>limits.max_document_bytes{return Err(Error::Budget.into());}
                let doc=raw.trim();
                if doc.is_empty(){continue;}
                seen.try_reserve(1).map_err(|_|Error::Budget)?;
                if !seen.insert(doc){return Err(CorpusError::DuplicateDocument);}
                let available=limits.max_total_tokens.checked_sub(*stored).ok_or(Error::Budget)?;
                let cap=available.checked_sub(2).ok_or(Error::Budget)?;
                let mut ids=tokenizer.encode(doc,cap)?;
                ids.try_reserve_exact(2).map_err(|_|Error::Budget)?;
                ids.insert(0,BOS);ids.push(EOS);
                let mut start=0;
                while start<ids.len()-1{
                    let end=start.saturating_add(limits.context).min(ids.len()-1);
                    let window=&ids[start..=end];
                    *stored=stored.checked_add(window.len()).ok_or(Error::Budget)?;
                    if *stored>limits.max_total_tokens{return Err(Error::Budget.into());}
                    let mut tokens=Vec::new();tokens.try_reserve_exact(window.len()).map_err(|_|Error::Budget)?;
                    tokens.extend_from_slice(window);
                    examples.try_reserve(1).map_err(|_|Error::Budget)?;
                    examples.push(Example{tokens});start=end;
                }
                count=count.checked_add(1).ok_or(Error::Budget)?;
            }
            Ok((examples,count))
        }
        /// UTF-8 files, one document per nonblank line. Combined raw byte cap
        /// is separate from stored-token limits. No network access.
        pub fn from_files(tokenizer:&ByteBpe,train:&Path,validation:&Path,
            limits:CorpusLimits,max_file_bytes:usize)->Result<Self>{
            fn read(path:&Path,limit:usize)->Result<String>{
                let f=std::fs::File::open(path)?;
                let length=usize::try_from(f.metadata()?.len()).map_err(|_|Error::Budget)?;
                if length>limit{return Err(Error::Budget.into());}
                let mut bytes=Vec::new();
                bytes.try_reserve_exact(length).map_err(|_|Error::Budget)?;
                f.take(u64::try_from(limit).unwrap_or(u64::MAX).saturating_add(1)).read_to_end(&mut bytes)?;
                if bytes.len()>limit{return Err(Error::Budget.into());}
                String::from_utf8(bytes).map_err(|_|CorpusError::InvalidText)
            }
            let a=read(train,max_file_bytes)?;
            let b=read(validation,max_file_bytes-a.len())?;
            Self::from_documents(tokenizer,a.lines(),b.lines(),limits)
        }
        pub fn training_examples(&self)->&[Example]{&self.train}
        pub fn validation_examples(&self)->&[Example]{&self.validation}
        fn check(&self,trainer:&FullModelTrainer)->Result<()>{
            trainer.with_model(|m|{
                if m.vocab_size()!=self.vocab || m.max_context()<self.context{return Err(Error::Shape);}
                Ok(())
            })?;
            Ok(())
        }
        /// Run one window per optimizer step, in stable cyclic order.
        /// Resume uses the trainer's completed step count; caller must use exactly
        /// the same corpus and tokenizer, starting at step zero for a fresh run.
        /// Earlier successful steps remain committed on error.
        pub fn train_steps(&self,trainer:&mut FullModelTrainer,max_steps:usize,
            budget:usize,cancelled:&AtomicBool)->Result<RunReport>{
            self.check(trainer)?;
            let mut report=RunReport{completed:0,supervised_tokens:0,mean_loss:None,accuracy:None,cancelled:false};
            let mut totals=Totals::default();
            for _ in 0..max_steps{
                if cancelled.load(Ordering::Relaxed){report.cancelled=true;break;}
                let i=(trainer.steps()%(self.train.len() as u64)) as usize;
                let example=&self.train[i];
                let (targets,work)=example.targets(budget)?;
                let step=trainer.step(example.inputs(),&targets,work)?;
                totals.add(step.metrics)?;
                report.completed+=1;
            }
            if totals.tokens>0{
                let m=totals.finish()?;
                report.supervised_tokens=m.supervised_tokens;report.mean_loss=Some(m.loss);report.accuracy=Some(m.accuracy);
            }
            Ok(report)
        }
        /// Evaluate without updating any parameter or optimizer state.
        pub fn evaluate(&self,trainer:&FullModelTrainer,validation:bool,budget:usize)->Result<Metrics>{
            self.check(trainer)?;
            let mut totals=Totals::default();
            let examples=if validation{&self.validation}else{&self.train};
            for example in examples{
                let (targets,work)=example.targets(budget)?;
                totals.add(trainer.evaluate(example.inputs(),&targets,work)?)?;
            }
            totals.finish()
        }
    }

    #[derive(Debug)]
    pub struct RunReport{
        pub completed:usize,
        pub supervised_tokens:usize,
        /// Token-weighted metrics before each committed update.
        pub mean_loss:Option<f64>,
        pub accuracy:Option<f64>,
        pub cancelled:bool,
    }
    #[derive(Default)]
    struct Totals{tokens:usize,loss:f64,accuracy:f64}
    impl Totals{
        fn add(&mut self,m:Metrics)->Result<()>{
            self.tokens=self.tokens.checked_add(m.supervised_tokens).ok_or(Error::Budget)?;
            self.loss+=m.loss*m.supervised_tokens as f64;
            self.accuracy+=m.accuracy*m.supervised_tokens as f64;
            if !self.loss.is_finite() || !self.accuracy.is_finite(){return Err(Error::NonFinite.into());}
            Ok(())
        }
        fn finish(&self)->Result<Metrics>{
            if self.tokens==0{return Err(Error::Shape.into());}
            Ok(Metrics{supervised_tokens:self.tokens,loss:self.loss/self.tokens as f64,
                accuracy:self.accuracy/self.tokens as f64})
        }
    }
}

#[derive(Debug)]
pub struct HeadStep{
    pub metrics:Metrics,
    pub weights:Tensor,
}

/// A true gradient update using normalized features of the existing model.
/// Caller rebuilds the borrowed model around the returned head for the next step.
/// Budget counts temporaries, not model parameters and persistent optimizer state.
pub fn train_head_step(
    model:&LanguageModel<'_>,backend:&dyn Backend,ids:&[usize],targets:&[Option<usize>],
    optimizer:&mut AdamW,budget:usize,
)->Result<HeadStep,Error>{
    if ids.len()!=targets.len() || targets.iter().all(Option::is_none)
        || targets.iter().flatten().any(|&id|id>=model.vocab_size()){
        return Err(Error::Shape);
    }
    let head=model.output_head();
    if head.shape()!=&optimizer.shape{return Err(Error::Shape);}
    let features=model.features(backend,ids,budget)?;
    let logits=backend.matmul(&features,head,left(budget,&[&features])?)?;
    let loss=cross_entropy(&logits,targets,left(budget,&[&features,&logits])?)?;
    drop(logits);
    let grad=head_gradient(&features,&loss.gradient,left(budget,&[&features,&loss.gradient])?)?;
    drop(features);
    let metrics=loss.metrics;
    drop(loss.gradient);
    let weights=optimizer.update(head,&grad,left(budget,&[&grad])?)?;
    Ok(HeadStep{metrics,weights})
}

#[cfg(test)]
mod tests{
    use super::*;
    use crate::{backend::CpuReference,language::ModelConfig,transformer::{BlockConfig,BlockWeights},storage::DType};
    fn t(d:&[usize],v:&[f32])->Tensor{Tensor::from_f32(Shape::new(d).unwrap(),v.to_vec(),4096).unwrap()}
    fn config()->AdamWConfig{AdamWConfig{learning_rate:0.1,beta1:0.9,beta2:0.999,epsilon:1e-8,weight_decay:0.,clip_norm:None}}
    fn close(a:f64,b:f64,e:f64){assert!((a-b).abs()<e,"{a} != {b}");}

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

    const FULL_BUDGET:usize=1<<20;
    fn full_cfg()->ModelConfig{ModelConfig{block:BlockConfig{heads:1,epsilon:1e-5},max_context:8}}
    fn full_snapshot(trainer:&FullModelTrainer)->Vec<(Vec<f32>,Vec<f64>,Vec<f64>,u64)>{
        trainer.weights.iter().zip(&trainer.optimizers).map(|(w,o)|
            (f32_values(w).unwrap().to_vec(),o.first.clone(),o.second.clone(),o.steps())).collect()
    }
    fn synthetic_gradients(trainer:&FullModelTrainer)->Vec<Tensor>{
        trainer.weights().iter().map(|w|Tensor::zeros(w.shape().clone(),DType::F32,4096).unwrap()).collect()
    }

    fn corpus_model(vocab:usize)->FullModelTrainer{
        use crate::storage::Tensor;
        let mut seed=77u64;
        let mut make=|dims:&[usize],norm:bool|{
            let shape=Shape::new(dims).unwrap();
            let values=(0..shape.elements()).map(|_|{
                seed=seed.wrapping_mul(6364136223846793005).wrapping_add(1);
                if norm{1.0}else{((seed>>40) as f32/16777216.0-0.5)*0.4}
            }).collect();
            Tensor::from_f32(shape,values,FULL_BUDGET).unwrap()
        };
        let mut p=vec![make(&[vocab,4],false),make(&[4],true)];
        for _ in 0..4{p.push(make(&[4,4],false));}
        p.push(make(&[4],true));
        p.push(make(&[4,8],false));p.push(make(&[4,8],false));p.push(make(&[8,4],false));
        p.push(make(&[4],true));p.push(make(&[4,vocab],false));
        FullModelTrainer::new(full_cfg(),p,AdamWConfig{learning_rate:0.025,clip_norm:Some(1.0),..config()},FULL_BUDGET).unwrap()
    }

    #[test] fn learning_rate_change_preserves_optimizer_state(){
        let mut trainer=corpus_model(16);
        trainer.step(&[1,2],&[Some(2),Some(3)],FULL_BUDGET).unwrap();
        let snapshot=full_snapshot(&trainer);
        let steps=trainer.steps();
        assert!(trainer.set_learning_rate(f64::NAN).is_err());
        assert_eq!(trainer.optimizer_config().learning_rate,0.025);
        trainer.set_learning_rate(0.0125).unwrap();
        assert_eq!(trainer.optimizer_config().learning_rate,0.0125);
        assert!(trainer.optimizers.iter().all(|o|o.config.learning_rate==0.0125));
        assert_eq!(trainer.steps(),steps);
        assert_eq!(full_snapshot(&trainer),snapshot);
        let bytes=trainer.checkpoint_bytes(FULL_BUDGET).unwrap();
        let restored=FullModelTrainer::from_checkpoint(&bytes,FULL_BUDGET).unwrap();
        assert_eq!(restored.optimizer_config().learning_rate,0.0125);
        assert_eq!(full_snapshot(&restored),snapshot);
    }

    #[test] fn corpus_windows_and_no_cross_document_targets(){
        use crate::tokenizer::{ByteBpe,BOS,EOS};
        use corpus::{Corpus,CorpusLimits,CorpusError};
        let tok=ByteBpe::new(&[]).unwrap();
        let limits=CorpusLimits{context:2,max_document_bytes:32,max_total_tokens:12};
        let c=Corpus::from_documents(&tok,["abcde"],["x"],limits).unwrap();
        assert_eq!((c.train_documents,c.validation_documents,c.stored_tokens),(1,1,12));
        let windows=c.training_examples();
        assert_eq!(windows.len(),3);
        assert_eq!(windows[0].inputs(),&[BOS,97]);
        assert_eq!(windows[0].next_tokens(),&[97,98]);
        assert_eq!(windows[1].inputs(),&[98,99]);
        assert_eq!(windows[1].next_tokens(),&[99,100]);
        assert_eq!(windows[2].inputs(),&[100,101]);
        assert_eq!(windows[2].next_tokens(),&[101,EOS]);
        assert_eq!(c.validation_examples()[0].inputs(),&[BOS,120]);
        assert_eq!(c.validation_examples()[0].next_tokens(),&[120,EOS]);
        assert!(matches!(Corpus::from_documents(&tok,["abcde"],["x"],CorpusLimits{max_total_tokens:11,..limits}),Err(CorpusError::Model(Error::Budget))));
        assert!(matches!(Corpus::from_documents(&tok,["abc"],[" abc "],limits),Err(CorpusError::DuplicateDocument)));
        assert!(Corpus::from_documents(&tok,[""],["x"],limits).is_err());
    }

    #[test] fn corpus_bilingual_training_validation_cancel_and_resume(){
        use crate::tokenizer::ByteBpe;
        use corpus::{Corpus,CorpusLimits};
        use std::sync::atomic::{AtomicBool,Ordering};
        let tok=ByteBpe::new(&[]).unwrap();
        let corpus=Corpus::from_documents(&tok,["да","yes"],["нет","no"],
            CorpusLimits{context:8,max_document_bytes:32,max_total_tokens:128}).unwrap();
        let mut a=corpus_model(tok.vocab_size());
        let before=corpus.evaluate(&a,false,FULL_BUDGET).unwrap();
        let cancel=AtomicBool::new(true);
        assert_eq!(corpus.train_steps(&mut a,1,FULL_BUDGET,&cancel).unwrap().completed,0);
        assert_eq!(a.steps(),0);
        cancel.store(false,Ordering::Relaxed);
        let first=corpus.train_steps(&mut a,31,FULL_BUDGET,&cancel).unwrap();
        assert_eq!(first.completed,31);
        let bytes=a.checkpoint_bytes(FULL_BUDGET).unwrap();
        let mut b=FullModelTrainer::from_checkpoint(&bytes,FULL_BUDGET).unwrap();
        assert_eq!(corpus.train_steps(&mut a,89,FULL_BUDGET,&cancel).unwrap().completed,89);
        assert_eq!(corpus.train_steps(&mut b,89,FULL_BUDGET,&cancel).unwrap().completed,89);
        assert_eq!(a.checkpoint_bytes(FULL_BUDGET).unwrap(),b.checkpoint_bytes(FULL_BUDGET).unwrap());
        let after=corpus.evaluate(&a,false,FULL_BUDGET).unwrap();
        let fixed=a.checkpoint_bytes(FULL_BUDGET).unwrap();
        let valid=corpus.evaluate(&a,true,FULL_BUDGET).unwrap();
        assert_eq!(fixed,a.checkpoint_bytes(FULL_BUDGET).unwrap());
        assert_eq!(after.supervised_tokens,9);assert_eq!(valid.supervised_tokens,10);
        assert!(after.loss<before.loss*0.5,"{} -> {}",before.loss,after.loss);
        assert!(valid.loss.is_finite());
        println!("native bilingual training: loss {:.6} -> {:.6}; validation loss {:.6}",before.loss,after.loss,valid.loss);
        assert_eq!(a.steps(),120);
        let other=corpus_model(tok.vocab_size()+1);
        assert!(corpus.evaluate(&other,true,FULL_BUDGET).is_err());
    }

    #[test] fn corpus_utf8_files_and_caps(){
        use crate::tokenizer::ByteBpe;
        use corpus::{Corpus,CorpusLimits,CorpusError};
        use std::{fs,time::{SystemTime,UNIX_EPOCH}};
        let id=SystemTime::now().duration_since(UNIX_EPOCH).unwrap().as_nanos();
        let dir=std::env::temp_dir().join(format!("jarvis-corpus-{}-{id}",std::process::id()));
        fs::create_dir(&dir).unwrap();
        let a=dir.join("train.txt");let b=dir.join("valid.txt");
        fs::write(&a,"да\nyes\n").unwrap();fs::write(&b,"нет\nno\n").unwrap();
        let n=(fs::metadata(&a).unwrap().len()+fs::metadata(&b).unwrap().len()) as usize;
        let tok=ByteBpe::new(&[]).unwrap();let limits=CorpusLimits{context:8,max_document_bytes:32,max_total_tokens:128};
        let c=Corpus::from_files(&tok,&a,&b,limits,n).unwrap();
        assert_eq!((c.train_documents,c.validation_documents),(2,2));
        assert!(matches!(Corpus::from_files(&tok,&a,&b,limits,n-1),Err(CorpusError::Model(Error::Budget))));
        fs::write(&b,[255u8]).unwrap();
        assert!(matches!(Corpus::from_files(&tok,&a,&b,limits,n),Err(CorpusError::InvalidText)));
        fs::remove_dir_all(dir).unwrap();
    }

    #[test] fn checkpoint_resume_matches_uninterrupted(){
        let c=AdamWConfig{learning_rate:0.025,clip_norm:Some(1.0),weight_decay:0.01,..config()};
        let mut a=FullModelTrainer::new(full_cfg(),parameters(),c,FULL_BUDGET).unwrap();
        let ids=[0,1,2];let targets=[Some(1),Some(2),None];
        for _ in 0..15{a.step(&ids,&targets,FULL_BUDGET).unwrap();}
        let bytes=a.checkpoint_bytes(FULL_BUDGET).unwrap();
        assert_eq!(a.checkpoint_bytes(bytes.len()).unwrap(),bytes);
        assert!(matches!(a.checkpoint_bytes(bytes.len()-1),Err(checkpoint::CheckpointError::Model(Error::Budget))));
        let mut b=FullModelTrainer::from_checkpoint(&bytes,a.parameter_count()*20).unwrap();
        assert_eq!(b.steps(),15);
        assert_eq!(b.checkpoint_bytes(FULL_BUDGET).unwrap(),bytes);
        assert!(matches!(FullModelTrainer::from_checkpoint(&bytes,a.parameter_count()*20-1),Err(checkpoint::CheckpointError::Model(Error::Budget))));
        for _ in 0..30{
            let x=a.step(&ids,&targets,FULL_BUDGET).unwrap();
            let y=b.step(&ids,&targets,FULL_BUDGET).unwrap();
            assert_eq!(x.metrics.loss.to_bits(),y.metrics.loss.to_bits());
            assert_eq!(x.gradient_norm.to_bits(),y.gradient_norm.to_bits());
        }
        assert_eq!(a.steps(),45);
        assert_eq!(a.checkpoint_bytes(FULL_BUDGET).unwrap(),b.checkpoint_bytes(FULL_BUDGET).unwrap());
    }

    #[test] fn checkpoint_corruption_and_truncation(){
        let a=FullModelTrainer::new(full_cfg(),parameters(),config(),FULL_BUDGET).unwrap();
        let bytes=a.checkpoint_bytes(FULL_BUDGET).unwrap();
        let mut bad=bytes.clone();bad[130]^=1;
        assert!(matches!(FullModelTrainer::from_checkpoint(&bad,FULL_BUDGET),Err(checkpoint::CheckpointError::Integrity)));
        for size in [0,7,127,128,bytes.len()-1]{
            assert!(FullModelTrainer::from_checkpoint(&bytes[..size],FULL_BUDGET).is_err());
        }
        bad=bytes.clone();bad.push(0);
        assert!(FullModelTrainer::from_checkpoint(&bad,FULL_BUDGET).is_err());
    }

    #[test] fn checkpoint_disk_publish_and_no_overwrite(){
        use std::{fs,time::{SystemTime,UNIX_EPOCH}};
        let id=SystemTime::now().duration_since(UNIX_EPOCH).unwrap().as_nanos();
        let dir=std::env::temp_dir().join(format!("jarvis-checkpoint-{}-{id}",std::process::id()));
        fs::create_dir(&dir).unwrap();
        let path=dir.join("step-0.jrc");
        let mut a=FullModelTrainer::new(full_cfg(),parameters(),config(),FULL_BUDGET).unwrap();
        a.save_checkpoint(&path,FULL_BUDGET).unwrap();
        let bytes=fs::read(&path).unwrap();
        a.step(&[0,1],&[Some(1),Some(2)],FULL_BUDGET).unwrap();
        assert!(a.save_checkpoint(&path,FULL_BUDGET).is_err());
        assert_eq!(fs::read(&path).unwrap(),bytes);
        assert!(!dir.join("step-0.jrc.tmp").exists());
        let b=FullModelTrainer::load_checkpoint(&path,bytes.len(),FULL_BUDGET).unwrap();
        assert_eq!(b.steps(),0);
        assert_eq!(b.checkpoint_bytes(FULL_BUDGET).unwrap(),bytes);
        assert!(FullModelTrainer::load_checkpoint(&path,bytes.len()-1,FULL_BUDGET).is_err());
        let next=dir.join("step-1.jrc");
        a.save_checkpoint(&next,FULL_BUDGET).unwrap();
        assert_eq!(FullModelTrainer::load_checkpoint(&next,FULL_BUDGET,FULL_BUDGET).unwrap().steps(),1);
        fs::remove_dir_all(dir).unwrap();
    }



    #[test] fn scheduled_batch_resume_and_rollback(){
        let mut a=FullModelTrainer::new(full_cfg(),parameters(),config(),FULL_BUDGET).unwrap();
        let s=LearningRateSchedule{peak:0.01,minimum:0.001,warmup_steps:2,total_steps:6};
        let batch=[crate::corpus::TrainingWindow{inputs:vec![0,1],targets:vec![Some(1),Some(2)]}];
        a.step_batch_scheduled(&batch,s,FULL_BUDGET).unwrap();
        let saved=a.checkpoint_bytes(FULL_BUDGET).unwrap();
        let mut b=FullModelTrainer::from_checkpoint(&saved,FULL_BUDGET).unwrap();
        assert!(b.step_batch_scheduled(&batch,s,1).is_err());
        assert_eq!(b.checkpoint_bytes(FULL_BUDGET).unwrap(),saved);
        a.step_batch_scheduled(&batch,s,FULL_BUDGET).unwrap();
        b.step_batch_scheduled(&batch,s,FULL_BUDGET).unwrap();
        assert_eq!(a.checkpoint_bytes(FULL_BUDGET).unwrap(),b.checkpoint_bytes(FULL_BUDGET).unwrap());
    }
    #[test] fn batch_single_matches_step_and_rollback(){
        use crate::corpus::TrainingWindow;
        let mut a=FullModelTrainer::new(full_cfg(),parameters(),config(),FULL_BUDGET).unwrap();
        let mut b=FullModelTrainer::new(full_cfg(),parameters(),config(),FULL_BUDGET).unwrap();
        let w=TrainingWindow{inputs:vec![0,1,2],targets:vec![Some(1),Some(2),None]};
        let r=a.step(&w.inputs,&w.targets,FULL_BUDGET).unwrap();
        let s=b.step_batch(&[w],FULL_BUDGET).unwrap();
        assert_eq!(r.metrics.loss,s.metrics.loss);
        assert_eq!(full_snapshot(&a),full_snapshot(&b));
        let before=b.checkpoint_bytes(FULL_BUDGET).unwrap();
        let batch=[TrainingWindow{inputs:vec![0],targets:vec![Some(1)]},TrainingWindow{inputs:vec![0],targets:vec![None]}];
        assert!(b.step_batch(&batch,FULL_BUDGET).is_err());
        assert!(b.step_batch(&batch[..1],1).is_err());
        assert!(b.step_batch(&[],FULL_BUDGET).is_err());
        assert_eq!(b.checkpoint_bytes(FULL_BUDGET).unwrap(),before);
    }
    #[test] fn batch_token_weighted_gradient_oracle(){
        use crate::corpus::TrainingWindow;
        let mut a=FullModelTrainer::new(full_cfg(),parameters(),config(),FULL_BUDGET).unwrap();
        let mut b=FullModelTrainer::new(full_cfg(),parameters(),config(),FULL_BUDGET).unwrap();
        let batch=[TrainingWindow{inputs:vec![0],targets:vec![Some(1)]},TrainingWindow{inputs:vec![1,2],targets:vec![Some(2),Some(0)]}];
        let g1=b.with_model(|m|m.loss_backward(&batch[0].inputs,&batch[0].targets,FULL_BUDGET)).unwrap();
        let g2=b.with_model(|m|m.loss_backward(&batch[1].inputs,&batch[1].targets,FULL_BUDGET)).unwrap();
        let mut x=vec![&g1.embedding];let mut y=vec![&g2.embedding];
        for l in &g1.blocks{x.extend(l.tensors());}
        for l in &g2.blocks{y.extend(l.tensors());}
        x.extend([&g1.final_norm,&g1.head]);y.extend([&g2.final_norm,&g2.head]);
        let expected:Vec<_>=x.iter().zip(y).map(|(p,q)|{
            let v=f32_values(p).unwrap().iter().zip(f32_values(q).unwrap()).map(|(&u,&v)|((u as f64+2.0*v as f64)/3.0) as f32).collect();
            Tensor::from_f32(p.shape().clone(),v,FULL_BUDGET).unwrap()
        }).collect();
        let refs=expected.iter().collect::<Vec<_>>();
        let (norm,scale)=b.apply_gradients(&refs,FULL_BUDGET).unwrap();
        let report=a.step_batch(&batch,FULL_BUDGET).unwrap();
        assert_eq!(report.step,1);assert_eq!(report.metrics.supervised_tokens,3);
        close(report.metrics.loss,(g1.metrics.loss+2.0*g2.metrics.loss)/3.0,1e-12);
        close(report.gradient_norm,norm,1e-12);close(report.gradient_scale,scale,1e-12);
        assert_eq!(full_snapshot(&a),full_snapshot(&b));
    }

    #[test] fn full_adamw_multistep_training_and_determinism(){
        let c=AdamWConfig{learning_rate:0.025,clip_norm:Some(1.0),..config()};
        let mut a=FullModelTrainer::new(full_cfg(),parameters(),c,FULL_BUDGET).unwrap();
        let mut b=FullModelTrainer::new(full_cfg(),parameters(),c,FULL_BUDGET).unwrap();
        let ids=[0,1,2];let targets=[Some(1),Some(2),None];
        let before=a.evaluate(&ids,&targets,FULL_BUDGET).unwrap();
        let initial=full_snapshot(&a);
        assert_eq!(a.weights().len(),21);
        assert_eq!(a.parameter_count(),90);
        for step in 1..=80{
            let report=a.step(&ids,&targets,FULL_BUDGET).unwrap();
            let other=b.step(&ids,&targets,FULL_BUDGET).unwrap();
            assert_eq!(report.step,step);
            assert_eq!(report.metrics.loss,other.metrics.loss);
            assert!(report.gradient_norm.is_finite() && report.gradient_scale>0.0 && report.gradient_scale<=1.0);
            if step==1{close(report.metrics.loss,before.loss,1e-10);}
        }
        let after=a.evaluate(&ids,&targets,FULL_BUDGET).unwrap();
        println!("native full AdamW: {} parameters, {} steps, loss {:.6} -> {:.6}, accuracy {:.3}",
            a.parameter_count(),a.steps(),before.loss,after.loss,after.accuracy);
        assert!(after.loss<before.loss*0.25,"{} -> {}",before.loss,after.loss);
        assert_eq!(after.accuracy,1.0);
        let final_state=full_snapshot(&a);
        for (i,(old,new)) in initial.iter().zip(&final_state).enumerate(){
            assert_ne!(old.0,new.0,"parameter group {i} unchanged");
            assert!(new.1.iter().any(|&v|v!=0.0),"parameter group {i} has no moment");
            assert_eq!(new.3,80);
        }
        assert_eq!(final_state,full_snapshot(&b));
        assert_eq!(a.steps(),80);
        // Failing a budget or target check cannot disturb existing state.
        assert!(matches!(a.step(&ids,&targets,1),Err(Error::Budget)));
        assert!(matches!(a.step(&ids,&[None;3],FULL_BUDGET),Err(Error::Shape)));
        assert_eq!(a.steps(),80);
        assert_eq!(full_snapshot(&a),final_state);
    }

    #[test] fn full_adamw_global_clip_and_exact_payload_budget(){
        let c=AdamWConfig{clip_norm:Some(1.0),..config()};
        let n=parameters().iter().map(|w|w.shape().elements()).sum::<usize>();
        assert!(matches!(FullModelTrainer::new(full_cfg(),parameters(),c,20*n-1),Err(Error::Budget)));
        let mut a=FullModelTrainer::new(full_cfg(),parameters(),c,20*n).unwrap();
        let mut g=synthetic_gradients(&a);
        g[0]=t(&[3,2],&[3.,0.,0.,0.,0.,0.]);
        let last=g.len()-1;g[last]=t(&[2,3],&[4.,0.,0.,0.,0.,0.]);
        let refs:Vec<_>=g.iter().collect();
        let before=full_snapshot(&a);
        assert!(matches!(a.apply_gradients(&refs,4*n-1),Err(Error::Budget)));
        assert_eq!(full_snapshot(&a),before);
        let expected:Vec<_>=a.weights.iter().zip(&a.optimizers).zip(&refs).map(|((w,opt),g)|opt.prepare(w,g,0.2,FULL_BUDGET).unwrap()).collect();
        let (norm,scale)=a.apply_gradients(&refs,4*n).unwrap();
        for ((w,opt),(ew,eo)) in a.weights.iter().zip(&a.optimizers).zip(expected){assert_eq!(f32_values(w).unwrap(),f32_values(&ew).unwrap());assert_eq!(opt.first,eo.first);assert_eq!(opt.second,eo.second);}
        close(norm,5.,1e-12);close(scale,0.2,1e-12);
        close(a.optimizers[0].first[0],0.06,1e-12);
        close(a.optimizers[last].first[0],0.08,1e-12);
        for o in &a.optimizers{assert_eq!(o.steps(),1);}
        assert_eq!(a.steps(),1);
    }

    #[test] fn full_adamw_late_failure_is_atomic(){
        let c=AdamWConfig{learning_rate:1e308,..config()};
        let mut a=FullModelTrainer::new(full_cfg(),parameters(),c,FULL_BUDGET).unwrap();
        let mut g=synthetic_gradients(&a);
        let last=g.len()-1;
        g[last]=t(&[2,3],&[1.,0.,0.,0.,0.,0.]);
        let refs:Vec<_>=g.iter().collect();
        let old=full_snapshot(&a);
        assert!(matches!(a.apply_gradients(&refs,FULL_BUDGET),Err(Error::NonFinite)));
        assert_eq!(a.steps(),0);
        assert_eq!(full_snapshot(&a),old);
        assert!(matches!(a.apply_gradients(&refs[..last],FULL_BUDGET),Err(Error::Shape)));
        assert_eq!(full_snapshot(&a),old);
    }

    #[test] fn full_adamw_validates_parameter_layout(){
        let mut p=parameters();p.pop();
        assert!(matches!(FullModelTrainer::new(full_cfg(),p,config(),FULL_BUDGET),Err(Error::Shape)));
        let mut p=parameters();p[2]=t(&[1],&[0.]);
        assert!(matches!(FullModelTrainer::new(full_cfg(),p,config(),FULL_BUDGET),Err(Error::Shape)));
    }

    #[test] fn loss_mask_and_extreme(){
        let logits=t(&[2,3],&[0.,0.,0.,f32::MAX,-f32::MAX,0.]);
        let l=cross_entropy(&logits,&[Some(1),None],24).unwrap();
        close(l.metrics.loss,3_f64.ln(),1e-12);
        assert_eq!(l.metrics.supervised_tokens,1);
        let v=f32_values(&l.gradient).unwrap();
        close(v[0] as f64,1./3.,1e-7);close(v[1] as f64,-2./3.,1e-7);
        assert_eq!(&v[3..],&[0.;3]);
        let e=cross_entropy(&logits,&[None,Some(1)],24).unwrap();
        assert!(e.metrics.loss.is_finite() && e.metrics.loss>1e38);
        assert_eq!(&f32_values(&e.gradient).unwrap()[3..],&[1.,-1.,0.]);
    }

    #[test] fn loss_gradient_finite_difference(){
        let base=[0.3,-0.5,0.9,0.8,0.2,-0.7];let labels=[Some(2),Some(0)];
        let l=cross_entropy(&t(&[2,3],&base),&labels,24).unwrap();
        for (i,&analytic) in f32_values(&l.gradient).unwrap().iter().enumerate(){
            let (mut a,mut b)=(base,base);a[i]+=0.001;b[i]-=0.001;
            let la=cross_entropy(&t(&[2,3],&a),&labels,24).unwrap().metrics.loss;
            let lb=cross_entropy(&t(&[2,3],&b),&labels,24).unwrap().metrics.loss;
            close(analytic as f64,(la-lb)/(a[i]-b[i]) as f64,1e-5);
        }
    }

    #[test] fn head_gradient_known_and_numerical(){
        let x=t(&[2,2],&[1.,2.,3.,4.]);let d=t(&[2,3],&[1.,0.,-1.,2.,3.,4.]);
        let g=head_gradient(&x,&d,24).unwrap();
        assert_eq!(f32_values(&g).unwrap(),&[7.,9.,11.,10.,12.,14.]);
        let w=[0.1,0.2,-0.1,0.4,-0.5,0.6];let target=[Some(0),Some(2)];
        let eval=|w:&[f32]|cross_entropy(&CpuReference.matmul(&x,&t(&[2,3],w),1024).unwrap(),&target,24).unwrap();
        let l=eval(&w);let grad=head_gradient(&x,&l.gradient,24).unwrap();
        for (i,&a) in f32_values(&grad).unwrap().iter().enumerate(){
            let (mut p,mut m)=(w,w);p[i]+=0.001;m[i]-=0.001;
            close(a as f64,(eval(&p).metrics.loss-eval(&m).metrics.loss)/(p[i]-m[i]) as f64,2e-4);
        }
    }

    #[test] fn adamw_known_and_clip(){
        let w=t(&[2],&[1.,-2.]);let g=t(&[2],&[3.,-4.]);
        let mut opt=AdamW::new(w.shape().clone(),AdamWConfig{weight_decay:0.1,clip_norm:Some(1.),..config()},32).unwrap();
        let out=opt.update(&w,&g,40).unwrap();
        close(f32_values(&out).unwrap()[0] as f64,0.89,1e-6);
        close(f32_values(&out).unwrap()[1] as f64,-1.88,1e-6);
        close(opt.first[0],0.06,1e-9);close(opt.first[1],-0.08,1e-9);
        assert_eq!(opt.steps(),1);
    }

    #[test] fn adamw_multistep_scalar_oracle(){
        let c=AdamWConfig{learning_rate:0.01,beta1:0.9,beta2:0.999,
            epsilon:1e-8,weight_decay:0.1,clip_norm:None};
        let mut w=t(&[1],&[2.]);
        let mut opt=AdamW::new(w.shape().clone(),c,16).unwrap();
        // Independent closed-form moment sums, including zero and reversed gradients.
        let history=[3.0_f32,-2.0,0.0,1.0,-4.0];
        let mut expected=2.0_f32;
        for (i,&g) in history.iter().enumerate(){
            let n=(i+1) as i32;
            let m:f64=history[..=i].iter().enumerate().map(|(j,&x)|
                0.1*0.9_f64.powi((i-j) as i32)*x as f64).sum();
            let v:f64=history[..=i].iter().enumerate().map(|(j,&x)|
                0.001*0.999_f64.powi((i-j) as i32)*(x as f64).powi(2)).sum();
            expected=(expected as f64*0.999-0.01*(m/(1.0-0.9_f64.powi(n)))/
                ((v/(1.0-0.999_f64.powi(n))).sqrt()+1e-8)) as f32;
            w=opt.update(&w,&t(&[1],&[g]),20).unwrap();
            close(f32_values(&w).unwrap()[0] as f64,expected as f64,1e-6);
            close(opt.first[0],m,1e-12);
            close(opt.second[0],v,1e-12);
            assert_eq!(opt.steps(),(i+1) as u64);
        }
    }

    #[test] fn adamw_transaction_and_budget(){
        let w=t(&[1],&[f32::MAX]);let g=t(&[1],&[1.]);
        let mut opt=AdamW::new(w.shape().clone(),AdamWConfig{learning_rate:1e308,weight_decay:1e308,..config()},16).unwrap();
        assert!(matches!(opt.update(&w,&g,20),Err(Error::NonFinite)));
        assert_eq!(opt.steps(),0);assert_eq!(opt.first,[0.]);assert_eq!(opt.second,[0.]);
        assert!(matches!(opt.update(&w,&g,19),Err(Error::Budget)));
        assert_eq!(opt.steps(),0);
    }

    #[test] fn training_real_model_head_lowers_loss(){
        let e=t(&[3,2],&[1.,0.,0.,1.,0.,0.]);let s=t(&[2],&[1.,1.]);let z=t(&[2,2],&[0.;4]);
        let layers=[BlockWeights{attention_norm:&s,q:&z,k:&z,v:&z,o:&z,ffn_norm:&s,gate:&z,up:&z,down:&z}];
        let cfg=ModelConfig{block:BlockConfig{heads:1,epsilon:1e-5},max_context:8};
        let mut w=t(&[2,3],&[0.;6]);
        let mut opt=AdamW::new(w.shape().clone(),config(),1024).unwrap();
        let (mut initial,mut final_loss)=(0.,0.);
        for i in 0..40{
            let model=LanguageModel::new(cfg,&e,&layers,&s,&w).unwrap();
            let step=train_head_step(&model,&CpuReference,&[0,1],&[Some(1),Some(2)],&mut opt,4096).unwrap();
            if i==0{initial=step.metrics.loss;}
            final_loss=step.metrics.loss;w=step.weights;
        }
        let model=LanguageModel::new(cfg,&e,&layers,&s,&w).unwrap();
        let logits=model.logits(&CpuReference,&[0,1],4096).unwrap();
        let after=cross_entropy(&logits,&[Some(1),Some(2)],1024).unwrap().metrics;
        println!("native head training: initial={initial:.6} before_final_step={final_loss:.6} final={:.6} accuracy={:.3}",after.loss,after.accuracy);
        assert!(initial>1.0 && final_loss<0.1 && after.loss<final_loss);
        assert_eq!(after.accuracy,1.0);assert_eq!(opt.steps(),40);
    }

    #[test] fn invalid_shapes_and_loss_budget(){
        let l=t(&[1,2],&[0.,0.]);let d=t(&[2,1],&[1.,1.]);
        assert!(matches!(cross_entropy(&l,&[None],8),Err(Error::Shape)));
        assert!(matches!(cross_entropy(&l,&[Some(2)],8),Err(Error::Shape)));
        assert!(matches!(cross_entropy(&l,&[Some(0)],7),Err(Error::Budget)));
        assert!(matches!(head_gradient(&l,&d,8),Err(Error::Shape)));
        let q=Tensor::zeros(Shape::new(&[1,2]).unwrap(),DType::I8,8).unwrap();
        assert!(matches!(cross_entropy(&q,&[Some(0)],8),Err(Error::Shape)));
        assert!(matches!(AdamW::new(l.shape().clone(),AdamWConfig{beta1:1.,..config()},32),Err(Error::Shape)));
    }
}

#[derive(Clone,Copy,Debug)]
pub struct LearningRateSchedule{
    pub peak:f64,pub minimum:f64,pub warmup_steps:u64,pub total_steps:u64,
}
impl LearningRateSchedule{
    /// Index is the upcoming optimizer update, starting at one.
    pub fn rate(self,step:u64)->Result<f64,Error>{
        if !self.peak.is_finite() || !self.minimum.is_finite() || self.minimum<=0.0 || self.peak<self.minimum || self.total_steps==0 || self.warmup_steps>=self.total_steps || step==0{return Err(Error::Shape);}
        if step>=self.total_steps{return Ok(self.minimum);}
        if step<=self.warmup_steps{return Ok(self.minimum+(self.peak-self.minimum)*(step as f64/self.warmup_steps as f64));}
        let progress=(step-self.warmup_steps) as f64/(self.total_steps-self.warmup_steps) as f64;
        Ok(self.minimum+(self.peak-self.minimum)*0.5*(1.0+(std::f64::consts::PI*progress).cos()))
    }
}
impl FullModelTrainer{
    /// Resume with the same schedule configuration and the restored step counter.
    /// On failure restore the previous learning rate as well as model state.
    pub fn step_batch_scheduled(&mut self,batch:&[crate::corpus::TrainingWindow],schedule:LearningRateSchedule,budget:usize)->Result<FullStep,Error>{
        let rate=schedule.rate(self.steps.checked_add(1).ok_or(Error::Budget)?)?;
        let previous=self.optimizer_config.learning_rate;
        self.optimizer_config.learning_rate=rate;
        for opt in &mut self.optimizers{opt.config.learning_rate=rate;}
        let result=self.step_batch(batch,budget);
        if result.is_err(){
            self.optimizer_config.learning_rate=previous;
            for opt in &mut self.optimizers{opt.config.learning_rate=previous;}
        }
        result
    }
}
#[cfg(test)]
mod schedule_tests{
    use super::*;
    #[test] fn warmup_decay_and_boundaries(){
        let s=LearningRateSchedule{peak:0.01,minimum:0.001,warmup_steps:2,total_steps:6};
        assert!((s.rate(1).unwrap()-0.0055).abs()<1e-12);
        assert!((s.rate(2).unwrap()-0.01).abs()<1e-12);
        assert!((s.rate(4).unwrap()-0.0055).abs()<1e-12);
        assert_eq!(s.rate(6).unwrap(),0.001);
        assert_eq!(s.rate(100).unwrap(),0.001);
        assert!(s.rate(0).is_err());
        assert!(LearningRateSchedule{warmup_steps:6,..s}.rate(1).is_err());
    }
}

