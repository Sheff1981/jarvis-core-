//! Decoder-only pre-norm Transformer block, reference forward pass.
//! Weights are borrowed; the forward budget covers intermediate tensor
//! payloads and the selected backend's per-operation allocation budget.
use crate::{backend::Backend, storage::{DType, Tensor}, Error};

#[derive(Clone, Copy, Debug)]
pub struct BlockConfig {
    pub heads: usize,
    pub epsilon: f32,
}

pub struct BlockWeights<'a> {
    pub attention_norm: &'a Tensor,
    pub q: &'a Tensor,
    pub k: &'a Tensor,
    pub v: &'a Tensor,
    pub o: &'a Tensor,
    pub ffn_norm: &'a Tensor,
    pub gate: &'a Tensor,
    pub up: &'a Tensor,
    pub down: &'a Tensor,
}

fn check(t: &Tensor, dims: &[usize]) -> Result<(), Error> {
    if t.dtype() != DType::F32 || t.shape().dims() != dims {
        return Err(Error::Shape);
    }
    Ok(())
}

// The caller owns x and weights. Only already-live temporaries are deducted;
// individual Backend calls account for their own output and scratch storage.
fn available(budget: usize, live: &[&Tensor]) -> Result<usize, Error> {
    live.iter().try_fold(budget, |left, t| {
        left.checked_sub(t.shape().bytes(4)?).ok_or(Error::Budget)
    })
}

impl BlockWeights<'_> {
    /// Input/output: [sequence, hidden]. Projection matrices: [in, out].
    /// Full causal sequence (no KV cache); offset sets the RoPE start position.
    pub fn forward(
        &self, backend: &dyn Backend, config: BlockConfig,
        x: &Tensor, position_offset: usize, budget: usize,
    ) -> Result<Tensor, Error> {
        let d = x.shape().dims();
        if d.len() != 2 || x.dtype() != DType::F32 {
            return Err(Error::Shape);
        }
        let (seq, hidden) = (d[0], d[1]);
        if config.heads == 0 || hidden % config.heads != 0
            || (hidden / config.heads) % 2 != 0
            || !config.epsilon.is_finite() || config.epsilon <= 0.0
            || position_offset.checked_add(seq - 1).map_or(true, |v| v > 1_000_000)
        {
            return Err(Error::Shape);
        }
        check(self.attention_norm, &[hidden])?;
        check(self.ffn_norm, &[hidden])?;
        for w in [self.q, self.k, self.v, self.o] {
            check(w, &[hidden, hidden])?;
        }
        let gd = self.gate.shape().dims();
        if gd.len() != 2 { return Err(Error::Shape); }
        let ff = gd[1];
        check(self.gate, &[hidden, ff])?;
        check(self.up, &[hidden, ff])?;
        check(self.down, &[ff, hidden])?;

        let norm = backend.normalize_last(x, self.attention_norm, None, false, config.epsilon, budget)?;
        let q0 = backend.matmul(&norm, self.q, available(budget, &[&norm])?)?;
        let q = backend.rope(&q0, config.heads, position_offset, available(budget, &[&norm, &q0])?)?;
        drop(q0);
        let k0 = backend.matmul(&norm, self.k, available(budget, &[&norm, &q])?)?;
        let k = backend.rope(&k0, config.heads, position_offset, available(budget, &[&norm, &q, &k0])?)?;
        drop(k0);
        let v = backend.matmul(&norm, self.v, available(budget, &[&norm, &q, &k])?)?;
        drop(norm);

        let context = backend.attention(&q, &k, &v, config.heads, true, 0,
            available(budget, &[&q, &k, &v])?)?;
        drop((q,k,v));
        let projected = backend.matmul(&context, self.o, available(budget, &[&context])?)?;
        drop(context);
        let residual = backend.add(x, &projected, available(budget, &[&projected])?)?;
        drop(projected);

        let norm = backend.normalize_last(&residual, self.ffn_norm, None, false, config.epsilon,
            available(budget, &[&residual])?)?;
        let gate = backend.matmul(&norm, self.gate, available(budget, &[&residual, &norm])?)?;
        let up = backend.matmul(&norm, self.up, available(budget, &[&residual, &norm, &gate])?)?;
        drop(norm);
        let activated = backend.swiglu(&gate, &up, available(budget, &[&residual, &gate, &up])?)?;
        drop((gate,up));
        let down = backend.matmul(&activated, self.down, available(budget, &[&residual, &activated])?)?;
        drop(activated);
        backend.add(&residual, &down, available(budget, &[&residual, &down])?)
    }
}


/// CPU reference backward pass. Recomputes activations; conservative aggregate
/// numeric payload reservation, excluding borrowed inputs and weights.
pub struct BlockGrad {
    pub input:Tensor, pub attention_norm:Tensor, pub q:Tensor,pub k:Tensor,
    pub v:Tensor,pub o:Tensor,pub ffn_norm:Tensor,pub gate:Tensor,pub up:Tensor,pub down:Tensor,
}
impl BlockWeights<'_>{
    pub fn backward(&self,c:BlockConfig,x:&Tensor,dy:&Tensor,offset:usize,budget:usize)->Result<BlockGrad,Error>{
        use crate::{backend::CpuReference,backward::*};
        if x.shape()!=dy.shape(){return Err(Error::Shape);}
        let d=x.shape().dims();
        if d.len()!=2 || self.gate.shape().dims().len()!=2{return Err(Error::Shape);}
        let ff=d[0].checked_mul(self.gate.shape().dims()[1]).ok_or(Error::Budget)?;
        let mut units=x.shape().elements().checked_add(ff).ok_or(Error::Budget)?;
        for w in [self.attention_norm,self.q,self.k,self.v,self.o,self.ffn_norm,self.gate,self.up,self.down]{
            units=units.checked_add(w.shape().elements()).ok_or(Error::Budget)?;
        }
        let required=units.checked_mul(256).ok_or(Error::Budget)?;
        if required>budget{return Err(Error::Budget);}
        let b=CpuReference;
        // Reuse forward validation before recomputing the tape.
        self.forward(&b,c,x,offset,budget)?;
        let n=b.normalize_last(x,self.attention_norm,None,false,c.epsilon,budget)?;
        let q=b.rope(&b.matmul(&n,self.q,budget)?,c.heads,offset,budget)?;
        let k=b.rope(&b.matmul(&n,self.k,budget)?,c.heads,offset,budget)?;
        let v=b.matmul(&n,self.v,budget)?;
        let a=b.attention(&q,&k,&v,c.heads,true,0,budget)?;
        let r=b.add(x,&b.matmul(&a,self.o,budget)?,budget)?;
        let m=b.normalize_last(&r,self.ffn_norm,None,false,c.epsilon,budget)?;
        let g=b.matmul(&m,self.gate,budget)?;
        let u=b.matmul(&m,self.up,budget)?;
        let h=b.swiglu(&g,&u,budget)?;
        let dd=matmul_backward(&h,self.down,dy,budget)?;
        let gu=swiglu_backward(&g,&u,&dd.first,budget)?;
        let dg=matmul_backward(&m,self.gate,&gu.first,budget)?;
        let du=matmul_backward(&m,self.up,&gu.second,budget)?;
        let dn=rms_norm_backward(&r,self.ffn_norm,&b.add(&dg.first,&du.first,budget)?,c.epsilon,budget)?;
        let dr=b.add(dy,&dn.first,budget)?;
        let o=matmul_backward(&a,self.o,&dr,budget)?;
        let att=attention_backward(&q,&k,&v,&o.first,c.heads,true,0,budget)?;
        let dq=matmul_backward(&n,self.q,&rope_backward(&att.q,c.heads,offset,budget)?,budget)?;
        let dk=matmul_backward(&n,self.k,&rope_backward(&att.k,c.heads,offset,budget)?,budget)?;
        let dv=matmul_backward(&n,self.v,&att.v,budget)?;
        let sum=b.add(&b.add(&dq.first,&dk.first,budget)?,&dv.first,budget)?;
        let dx=rms_norm_backward(x,self.attention_norm,&sum,c.epsilon,budget)?;
        Ok(BlockGrad{input:b.add(&dr,&dx.first,budget)?,attention_norm:dx.second,
            q:dq.second,k:dk.second,v:dv.second,o:o.second,ffn_norm:dn.second,
            gate:dg.second,up:du.second,down:dd.second})
    }
}

#[cfg(test)]
mod tests {
    #[test] fn block_backward_input_and_budget(){
        let x=t(&[2,2], &[0.3,0.7,-0.2,0.4]);let s=t(&[2], &[1.,0.8]);
        let w=t(&[2,2], &[0.2,0.3,-0.1,0.4]);let g=t(&[2,2], &[0.1,-0.2,0.4,0.3]);
        let weights=weights(&s,&w,&w);let budget=65536;
        let grad=weights.backward(cfg(),&x,&g,3,budget).unwrap();
        for i in 0..4{
            let mut p=values(&x).to_vec();let mut m=p.clone();p[i]+=0.001;m[i]-=0.001;
            let loss=|z:&[f32]|values(&weights.forward(&CpuReference,cfg(),&t(&[2,2],z),3,budget).unwrap()).iter().zip(values(&g)).map(|(a,b)|a*b).sum::<f32>();
            let numeric=(loss(&p)-loss(&m))/(p[i]-m[i]);
            assert!((numeric-values(&grad.input)[i]).abs()<0.002);
        }
        assert!(matches!(weights.backward(cfg(),&x,&g,3,1),Err(Error::Budget)));
    }

    use super::*;
    use crate::{backend::CpuReference, storage::Storage, tensor::Shape};
    fn t(d: &[usize], v: &[f32]) -> Tensor {
        Tensor::from_f32(Shape::new(d).unwrap(), v.to_vec(), 1024).unwrap()
    }
    fn values(t: &Tensor) -> &[f32] {
        match t.storage() { Storage::F32(v) => v, _ => panic!("expected FP32") }
    }
    fn close(a: f32,b: f32) { assert!((a-b).abs()<2e-5, "{a} != {b}"); }
    fn cfg() -> BlockConfig { BlockConfig { heads: 1, epsilon: 1e-5 } }
    fn weights<'a>(scale: &'a Tensor, attn: &'a Tensor, ff: &'a Tensor) -> BlockWeights<'a> {
        BlockWeights { attention_norm: scale, q: attn, k: attn, v: attn, o: attn,
            ffn_norm: scale, gate: ff, up: ff, down: ff }
    }
    #[test] fn zero_weights_identity() {
        let x=t(&[2,2], &[1.,2.,3.,4.]); let s=t(&[2], &[1.,1.]); let z=t(&[2,2], &[0.;4]);
        let out=weights(&s,&z,&z).forward(&CpuReference,cfg(),&x,0,1024).unwrap();
        assert_eq!(out.shape(),x.shape());
        assert_eq!(values(&out),values(&x));
    }
    #[test] fn single_token_attention_residual() {
        let x=t(&[1,2], &[1.,0.]); let s=t(&[2], &[1.,1.]);
        let id=t(&[2,2], &[1.,0.,0.,1.]); let z=t(&[2,2], &[0.;4]);
        let out=weights(&s,&id,&z).forward(&CpuReference,cfg(),&x,77,1024).unwrap();
        close(values(&out)[0],1.+(0.5_f32+1e-5).sqrt().recip());
        close(values(&out)[1],0.);
    }
    #[test] fn feedforward_residual() {
        let x=t(&[1,2], &[1.,0.]); let s=t(&[2], &[1.,1.]);
        let id=t(&[2,2], &[1.,0.,0.,1.]); let z=t(&[2,2], &[0.;4]);
        let out=weights(&s,&z,&id).forward(&CpuReference,cfg(),&x,0,1024).unwrap();
        let n=(0.5_f32+1e-5).sqrt().recip();
        close(values(&out)[0],1.+n*n/(1.+(-n).exp()));
        close(values(&out)[1],0.);
    }
    #[test] fn prefix_invariant_and_multiple_blocks() {
        let x=t(&[3,2], &[1.,2.,3.,4.,5.,6.]); let prefix=t(&[2,2], &[1.,2.,3.,4.]);
        let s=t(&[2], &[1.,1.]); let id=t(&[2,2], &[1.,0.,0.,1.]);
        let w=weights(&s,&id,&id);
        let full=w.forward(&CpuReference,cfg(),&x,0,1024).unwrap();
        let short=w.forward(&CpuReference,cfg(),&prefix,0,1024).unwrap();
        assert_eq!(&values(&full)[..4],values(&short));
        let second=w.forward(&CpuReference,cfg(),&full,0,1024).unwrap();
        assert_eq!(second.shape(),x.shape());
        assert_ne!(values(&second),values(&full));
    }
    #[test] fn rectangular_ffn_and_budget() {
        let x=t(&[2,2], &[1.,2.,3.,4.]); let s=t(&[2], &[1.,1.]);
        let id=t(&[2,2], &[1.,0.,0.,1.]); let up=t(&[2,3], &[0.;6]); let down=t(&[3,2], &[0.;6]);
        let w=BlockWeights { gate:&up, up:&up, down:&down, ..weights(&s,&id,&id) };
        // Peak: residual (16) plus gate, up and activation (24 each).
        assert!(matches!(w.forward(&CpuReference,cfg(),&x,0,87),Err(Error::Budget)));
        let y=w.forward(&CpuReference,cfg(),&x,0,88).unwrap();
        assert_eq!(y.shape(),x.shape());
    }
    #[test] fn validation() {
        let x=t(&[2,2], &[1.,2.,3.,4.]); let s=t(&[2], &[1.,1.]); let id=t(&[2,2], &[1.,0.,0.,1.]);
        let w=weights(&s,&id,&id);
        for c in [BlockConfig{heads:0,..cfg()},BlockConfig{heads:2,..cfg()},BlockConfig{epsilon:0.,..cfg()},BlockConfig{epsilon:f32::NAN,..cfg()}] {
            assert!(matches!(w.forward(&CpuReference,c,&x,0,1024),Err(Error::Shape)));
        }
        assert!(matches!(w.forward(&CpuReference,cfg(),&x,usize::MAX,1024),Err(Error::Shape)));
        let a=t(&[2], &[1.,2.]);
        assert!(matches!(w.forward(&CpuReference,cfg(),&a,0,1024),Err(Error::Shape)));
        let bad=BlockWeights{q:&a,..weights(&s,&id,&id)};
        assert!(matches!(bad.forward(&CpuReference,cfg(),&x,0,1024),Err(Error::Shape)));
        let quant=Tensor::zeros(Shape::new(&[2,2]).unwrap(),DType::I8,8).unwrap();
        let bad=BlockWeights{down:&quant,..weights(&s,&id,&id)};
        assert!(matches!(bad.forward(&CpuReference,cfg(),&x,0,1024),Err(Error::Shape)));
    }
}

// Bounded per-layer FP32 KV storage. Keys must already include RoPE.
pub struct KvCache {
    hidden: usize,
    capacity: usize,
    keys: Vec<f32>,
    values: Vec<f32>,
}
impl KvCache {
    pub fn new(hidden:usize,capacity:usize,budget:usize)->Result<Self,Error>{
        if hidden==0 || capacity==0{return Err(Error::Shape);}
        let n=hidden.checked_mul(capacity).ok_or(Error::Budget)?;
        if n.checked_mul(8).ok_or(Error::Budget)?>budget{return Err(Error::Budget);}
        let mut keys=Vec::new();let mut values=Vec::new();
        keys.try_reserve_exact(n).map_err(|_|Error::Budget)?;
        values.try_reserve_exact(n).map_err(|_|Error::Budget)?;
        Ok(Self{hidden,capacity,keys,values})
    }
    pub fn len(&self)->usize{self.keys.len()/self.hidden}
    pub fn is_empty(&self)->bool{self.keys.is_empty()}
    pub fn reset(&mut self){self.keys.clear();self.values.clear();}
    pub fn truncate(&mut self,len:usize)->Result<(),Error>{
        if len>self.len(){return Err(Error::Shape);}
        self.keys.truncate(len*self.hidden);self.values.truncate(len*self.hidden);Ok(())
    }
    pub fn append(&mut self,position:usize,k:&[f32],v:&[f32])->Result<(),Error>{
        if position!=self.len() || k.len()!=self.hidden || v.len()!=self.hidden{return Err(Error::Shape);}
        if position>=self.capacity{return Err(Error::Budget);}
        if k.iter().chain(v).any(|x|!x.is_finite()){return Err(Error::NonFinite);}
        self.keys.extend_from_slice(k);self.values.extend_from_slice(v);Ok(())
    }
    /// Single-query multi-head attention using stable online softmax.
    /// No sequence-sized scratch allocation; caller supplies output.
    pub fn attend(&self,q:&[f32],heads:usize,out:&mut[f32])->Result<(),Error>{
        if self.is_empty() || heads==0 || self.hidden%heads!=0 || q.len()!=self.hidden || out.len()!=self.hidden{return Err(Error::Shape);}
        if q.iter().any(|x|!x.is_finite()){return Err(Error::NonFinite);}
        let d=self.hidden/heads;
        for h in 0..heads{
            let start=h*d;let end=start+d;
            let score=|t:usize|->f64{
                q[start..end].iter().zip(&self.keys[t*self.hidden+start..t*self.hidden+end]).map(|(a,b)|f64::from(*a)*f64::from(*b)).sum::<f64>()/(d as f64).sqrt()
            };
            let max=(0..self.len()).map(&score).fold(f64::NEG_INFINITY,f64::max);
            let sum=(0..self.len()).map(|t|(score(t)-max).exp()).sum::<f64>();
            for j in start..end{
                out[j]=((0..self.len()).map(|t|(score(t)-max).exp()*f64::from(self.values[t*self.hidden+j])).sum::<f64>()/sum) as f32;
            }
        }
        Ok(())
    }
}
#[cfg(test)]
mod kv_tests{
    use super::*;
    #[test]fn bounds_and_rollback(){
        assert!(KvCache::new(2,3,47).is_err());
        let mut c=KvCache::new(2,3,48).unwrap();
        assert!(c.append(1,&[1.,2.],&[3.,4.]).is_err());
        assert!(c.append(0,&[f32::NAN,2.],&[3.,4.]).is_err());
        assert!(c.is_empty());
        for i in 0..3{c.append(i,&[1.,2.],&[3.,4.]).unwrap();}
        assert!(c.append(3,&[1.,2.],&[3.,4.]).is_err());
        c.truncate(1).unwrap();assert_eq!(c.len(),1);c.reset();assert!(c.is_empty());
    }
    #[test]fn attention_oracle(){
        let mut c=KvCache::new(2,2,32).unwrap();
        c.append(0,&[0.,0.],&[2.,4.]).unwrap();
        c.append(1,&[1.,0.],&[6.,8.]).unwrap();
        let mut out=[0.;2];c.attend(&[0.,0.],1,&mut out).unwrap();assert_eq!(out,[4.,6.]);
        c.attend(&[1.,0.],2,&mut out).unwrap();
        assert!((out[0]-(2.+6.*1_f32.exp())/(1.+1_f32.exp())).abs()<1e-6);
        assert_eq!(out[1],6.);
    }
}

impl BlockWeights<'_> {
    /// One-token forward pass. Cache belongs to this layer and sequence.
    /// Budget covers temporary payloads, excluding preallocated cache and weights.
    pub fn forward_token(&self,b:&dyn Backend,c:BlockConfig,x:&Tensor,cache:&mut KvCache,budget:usize)->Result<Tensor,Error>{
        use crate::{storage::Storage,tensor::Shape};
        let h=cache.hidden;let pos=cache.len();
        if pos>=cache.capacity{return Err(Error::Budget);}
        check(x,&[1,h])?;
        if c.heads==0 || h%c.heads!=0 || (h/c.heads)%2!=0 || !c.epsilon.is_finite() || c.epsilon<=0. || pos>1_000_000{return Err(Error::Shape);}
        check(self.attention_norm,&[h])?;check(self.ffn_norm,&[h])?;
        for w in [self.q,self.k,self.v,self.o]{check(w,&[h,h])?;}
        let gd=self.gate.shape().dims();if gd.len()!=2{return Err(Error::Shape);}
        let ff=gd[1];check(self.gate,&[h,ff])?;check(self.up,&[h,ff])?;check(self.down,&[ff,h])?;
        fn vals(t:&Tensor)->Result<&[f32],Error>{match t.storage(){Storage::F32(v)=>Ok(v),_=>Err(Error::Shape)}}
        let n=b.normalize_last(x,self.attention_norm,None,false,c.epsilon,budget)?;
        let q0=b.matmul(&n,self.q,available(budget,&[&n])?)?;
        let q=b.rope(&q0,c.heads,pos,available(budget,&[&n,&q0])?)?;drop(q0);
        let k0=b.matmul(&n,self.k,available(budget,&[&n,&q])?)?;
        let k=b.rope(&k0,c.heads,pos,available(budget,&[&n,&q,&k0])?)?;drop(k0);
        let v=b.matmul(&n,self.v,available(budget,&[&n,&q,&k])?)?;drop(n);
        cache.append(pos,vals(&k)?,vals(&v)?)?;drop((k,v));
        let result=(||{
            let left=available(budget,&[&q])?;
            if h.checked_mul(4).ok_or(Error::Budget)?>left{return Err(Error::Budget);}
            let mut a=Vec::new();a.try_reserve_exact(h).map_err(|_|Error::Budget)?;a.resize(h,0.);
            cache.attend(vals(&q)?,c.heads,&mut a)?;
            drop(q);
            let a=Tensor::from_f32(Shape::new(&[1,h])?,a,budget)?;
            let p=b.matmul(&a,self.o,available(budget,&[&a])?)?;drop(a);
            let r=b.add(x,&p,available(budget,&[&p])?)?;drop(p);
            let n=b.normalize_last(&r,self.ffn_norm,None,false,c.epsilon,available(budget,&[&r])?)?;
            let g=b.matmul(&n,self.gate,available(budget,&[&r,&n])?)?;
            let u=b.matmul(&n,self.up,available(budget,&[&r,&n,&g])?)?;drop(n);
            let a=b.swiglu(&g,&u,available(budget,&[&r,&g,&u])?)?;drop((g,u));
            let d=b.matmul(&a,self.down,available(budget,&[&r,&a])?)?;drop(a);
            b.add(&r,&d,available(budget,&[&r,&d])?)
        })();
        if result.is_err(){cache.truncate(pos)?;}
        result
    }
}
#[cfg(test)]
mod incremental_tests{
    use super::*;
    use crate::{backend::CpuReference,storage::Storage,tensor::Shape};
    fn t(d:&[usize],v:&[f32])->Tensor{Tensor::from_f32(Shape::new(d).unwrap(),v.to_vec(),4096).unwrap()}
    fn vals(t:&Tensor)->&[f32]{match t.storage(){Storage::F32(v)=>v,_=>panic!("FP32")}}
    #[test]fn full_sequence_parity_and_rollback(){
        let s=t(&[2],&[1.,0.8]);let w=t(&[2,2],&[0.2,0.3,-0.1,0.4]);
        let weights=BlockWeights{attention_norm:&s,q:&w,k:&w,v:&w,o:&w,ffn_norm:&s,gate:&w,up:&w,down:&w};
        let c=BlockConfig{heads:1,epsilon:1e-5};let x=[1.,2.,-1.,0.5,0.3,-0.7];
        let full=weights.forward(&CpuReference,c,&t(&[3,2],&x),0,4096).unwrap();
        let mut cache=KvCache::new(2,4,64).unwrap();
        for (i,row) in x.chunks_exact(2).enumerate(){
            let y=weights.forward_token(&CpuReference,c,&t(&[1,2],row),&mut cache,4096).unwrap();
            for (a,b) in vals(&y).iter().zip(&vals(&full)[i*2..i*2+2]){assert!((a-b).abs()<2e-5);}
        }
        assert!(weights.forward_token(&CpuReference,c,&t(&[1,2],&[1.,2.]),&mut cache,1).is_err());
        assert_eq!(cache.len(),3);
    }
}
