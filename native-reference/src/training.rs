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
    if shape.elements()>crate::LIMIT || shape.elements().checked_mul(x[0]).ok_or(Error::Budget)?>64*crate::LIMIT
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
        if n>crate::LIMIT || shape.bytes(16)?>budget{return Err(Error::Budget);}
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
            let grad=g[i] as f64*scale;
            let m=c.beta1*self.first[i]+(1.0-c.beta1)*grad;
            let v=c.beta2*self.second[i]+(1.0-c.beta2)*grad*grad;
            let next=w[i] as f64-c.learning_rate*(m/bc1/((v/bc2).sqrt()+c.epsilon)+c.weight_decay*w[i] as f64);
            let next=next as f32;
            if !m.is_finite() || !v.is_finite() || !next.is_finite(){return Err(Error::NonFinite);}
            first.push(m);second.push(v);out.push(next);
        }
        let tensor=Tensor::from_f32(self.shape.clone(),out,budget)?;
        Ok((tensor,Self{config:c,shape:self.shape.clone(),step,first,second}))
    }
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
    pub fn config(&self)->ModelConfig{self.config}
    pub fn optimizer_config(&self)->AdamWConfig{self.optimizer_config}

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
        if self.elements.checked_mul(24).ok_or(Error::Budget)?>budget{return Err(Error::Budget);}
        let grad=self.with_model(|model|model.loss_backward(ids,targets,budget))?;
        let mut tensors=Vec::new();
        tensors.try_reserve_exact(self.weights.len()).map_err(|_|Error::Budget)?;
        tensors.push(&grad.embedding);
        for layer in &grad.blocks{tensors.extend(layer.tensors());}
        tensors.extend([&grad.final_norm,&grad.head]);
        let (gradient_norm,gradient_scale)=self.apply_gradients(&tensors,budget)?;
        Ok(FullStep{metrics:grad.metrics,step:self.steps,gradient_norm,gradient_scale})
    }

    fn apply_gradients(&mut self,gradients:&[&Tensor],budget:usize)->Result<(f64,f64),Error>{
        if gradients.len()!=self.weights.len(){return Err(Error::Shape);}
        let mut sum=0.0;
        for (w,g) in self.weights.iter().zip(gradients){
            if w.shape()!=g.shape(){return Err(Error::Shape);}
            for &x in f32_values(g)?{sum+=(x as f64).powi(2);}
        }
        let norm=sum.sqrt();
        if !norm.is_finite(){return Err(Error::NonFinite);}
        let scale=self.optimizer_config.clip_norm.map_or(1.0,|cap|if norm>cap{cap/norm}else{1.0});
        let mut free=left(budget,gradients)?;
        if self.elements.checked_mul(20).ok_or(Error::Budget)?>free{return Err(Error::Budget);}
        let next_step=self.steps.checked_add(1).ok_or(Error::Budget)?;
        let mut weights=Vec::new();let mut optimizers=Vec::new();
        weights.try_reserve_exact(self.weights.len()).map_err(|_|Error::Budget)?;
        optimizers.try_reserve_exact(self.optimizers.len()).map_err(|_|Error::Budget)?;
        for ((w,opt),g) in self.weights.iter().zip(&self.optimizers).zip(gradients){
            let (next,state)=opt.prepare(w,g,scale,free)?;
            free=free.checked_sub(w.shape().bytes(20)?).ok_or(Error::Budget)?;
            weights.push(next);optimizers.push(state);
        }
        // No fallible work after this point.
        self.weights=weights;self.optimizers=optimizers;self.steps=next_step;
        Ok((norm,scale))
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
        assert!(matches!(a.apply_gradients(&refs,24*n-1),Err(Error::Budget)));
        assert_eq!(full_snapshot(&a),before);
        let (norm,scale)=a.apply_gradients(&refs,24*n).unwrap();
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
