//! Analytic backward kernels for the native FP32 Transformer.
//! CPU reference; budgets count output and temporary numeric payloads.
use crate::{storage::{Storage,Tensor},tensor::Shape,Error};

fn vals(t:&Tensor)->Result<&[f32],Error>{
    match t.storage(){Storage::F32(v)=>Ok(v),_=>Err(Error::Shape)}
}
fn same(a:&Tensor,b:&Tensor)->Result<(),Error>{
    if a.shape()!=b.shape(){return Err(Error::Shape);}Ok(())
}
fn reserve<T>(n:usize)->Result<Vec<T>,Error>{
    let mut v=Vec::new();v.try_reserve_exact(n).map_err(|_|Error::Budget)?;Ok(v)
}
fn zeros(n:usize)->Result<Vec<f64>,Error>{
    let mut v=reserve(n)?;v.resize(n,0.0);Ok(v)
}
fn guard(budget:usize,parts:&[(usize,usize)])->Result<(),Error>{
    let size=parts.iter().try_fold(0usize,|sum,&(n,bytes)|{
        sum.checked_add(n.checked_mul(bytes).ok_or(Error::Budget)?).ok_or(Error::Budget)
    })?;
    if size>budget{return Err(Error::Budget);}Ok(())
}
fn work(n:usize,m:usize,k:usize)->Result<(),Error>{
    if n.checked_mul(m).and_then(|v|v.checked_mul(k)).ok_or(Error::Budget)?>crate::DENSE_WORK_LIMIT{
        return Err(Error::Budget);
    }Ok(())
}
fn finish(shape:Shape,data:Vec<f64>,budget:usize)->Result<Tensor,Error>{
    let mut out=reserve(data.len())?;
    out.extend(data.into_iter().map(|x|x as f32));
    Tensor::from_f32(shape,out,budget)
}

#[derive(Debug)]
pub struct PairGrad{pub first:Tensor,pub second:Tensor}

/// dA = dY B^T, dB = A^T dY; no explicit transposed matrices.
pub fn matmul_backward(a:&Tensor,b:&Tensor,dy:&Tensor,budget:usize)->Result<PairGrad,Error>{
    let (ad,bd,gd)=(a.shape().dims(),b.shape().dims(),dy.shape().dims());
    if ad.len()!=2 || bd.len()!=2 || ad[1]!=bd[0] || gd!=[ad[0],bd[1]]{
        return Err(Error::Shape);
    }
    let(m,k,n)=(ad[0],ad[1],bd[1]);
    let(av,bv,g)=(vals(a)?,vals(b)?,vals(dy)?);
    work(m,k,n)?;
    guard(budget,&[(av.len(),4),(bv.len(),4)])?;
    let mut da=reserve(av.len())?;let mut db=reserve(bv.len())?;
    for i in 0..m{for p in 0..k{
        let sum=(0..n).map(|j|g[i*n+j] as f64*bv[p*n+j] as f64).sum::<f64>();
        da.push(sum as f32);
    }}
    // Fixed-size tiles keep upstream reads contiguous without heap scratch.
    for p in 0..k{
        for base in (0..n).step_by(32){
            let width=(n-base).min(32);
            let mut sums=[0.0f64;32];
            for i in 0..m{
                let a=av[i*k+p] as f64;
                for (s,&v) in sums[..width].iter_mut().zip(&g[i*n+base..i*n+base+width]){
                    *s+=a*v as f64;
                }
            }
            db.extend(sums[..width].iter().map(|&s|s as f32));
        }
    }
    Ok(PairGrad{first:Tensor::from_f32(a.shape().clone(),da,budget)?,
        second:Tensor::from_f32(b.shape().clone(),db,budget)?})
}

/// RMSNorm y = x * scale / sqrt(mean(x^2)+eps).
/// Returns input and shared scale gradients.
pub fn rms_norm_backward(x:&Tensor,scale:&Tensor,dy:&Tensor,eps:f32,budget:usize)->Result<PairGrad,Error>{
    same(x,dy)?;
    let w=*x.shape().dims().last().ok_or(Error::Shape)?;
    if scale.shape().dims()!=[w] || !eps.is_finite() || eps<=0.0{return Err(Error::Shape);}
    let(xv,s,g)=(vals(x)?,vals(scale)?,vals(dy)?);
    guard(budget,&[(xv.len(),4),(w,12)])?;
    let mut dx=reserve(xv.len())?;let mut ds=zeros(w)?;
    for (row,grad) in xv.chunks_exact(w).zip(g.chunks_exact(w)){
        let inv=(row.iter().map(|&v|(v as f64).powi(2)).sum::<f64>()/w as f64+eps as f64).sqrt().recip();
        // dot of scaled upstream with normalized input avoids forming inv^3.
        let dot=(0..w).map(|j|grad[j] as f64*s[j] as f64*row[j] as f64*inv).sum::<f64>()/w as f64;
        for j in 0..w{
            let z=row[j] as f64*inv;
            dx.push((inv*(grad[j] as f64*s[j] as f64-z*dot)) as f32);
            ds[j]+=grad[j] as f64*z;
        }
    }
    Ok(PairGrad{first:Tensor::from_f32(x.shape().clone(),dx,budget)?,
        second:finish(scale.shape().clone(),ds,budget)?})
}

/// Derivatives of SiLU(gate) * value with stable sigmoid.
pub fn swiglu_backward(gate:&Tensor,value:&Tensor,dy:&Tensor,budget:usize)->Result<PairGrad,Error>{
    same(gate,value)?;same(gate,dy)?;
    let(g,v,d)=(vals(gate)?,vals(value)?,vals(dy)?);
    guard(budget,&[(g.len(),8)])?;
    let mut dg=reserve(g.len())?;let mut dv=reserve(g.len())?;
    for i in 0..g.len(){
        let a=g[i] as f64;
        let s=if a>=0.0{1.0/(1.0+(-a).exp())}else{let e=a.exp();e/(1.0+e)};
        dg.push((d[i] as f64*v[i] as f64*s*(1.0+a*(1.0-s))) as f32);
        dv.push((d[i] as f64*a*s) as f32);
    }
    Ok(PairGrad{first:Tensor::from_f32(gate.shape().clone(),dg,budget)?,
        second:Tensor::from_f32(value.shape().clone(),dv,budget)?})
}

/// Transpose of each RoPE rotation is its inverse.
pub fn rope_backward(dy:&Tensor,heads:usize,offset:usize,budget:usize)->Result<Tensor,Error>{
    let d=dy.shape().dims();
    if d.len()!=2 || heads==0 || d[1]%heads!=0{return Err(Error::Shape);}
    let w=d[1]/heads;
    if w%2!=0 || offset.checked_add(d[0]-1).map_or(true,|p|p>1_000_000){return Err(Error::Shape);}
    let g=vals(dy)?;guard(budget,&[(g.len(),4)])?;
    let mut out=reserve(g.len())?;
    for(i,row)in g.chunks_exact(d[1]).enumerate(){
        for head in row.chunks_exact(w){
            for(j,pair)in head.chunks_exact(2).enumerate(){
                let angle=(i+offset) as f64/10000_f64.powf(2.0*j as f64/w as f64);
                let(s,c)=angle.sin_cos();let(a,b)=(pair[0] as f64,pair[1] as f64);
                out.push((a*c+b*s) as f32);out.push((-a*s+b*c) as f32);
            }
        }
    }
    Tensor::from_f32(dy.shape().clone(),out,budget)
}

#[derive(Debug)]
pub struct AttentionGrad{pub q:Tensor,pub k:Tensor,pub v:Tensor}

/// Recompute the same stable softmax rows as the forward backend.
/// Uses two score rows, not a full attention matrix. Masked keys receive
/// no contribution from queries for which they are in the future.
pub fn attention_backward(q:&Tensor,k:&Tensor,v:&Tensor,dy:&Tensor,
    heads:usize,causal:bool,query_offset:usize,budget:usize)->Result<AttentionGrad,Error>{
    let(qd,kd,vd)=(q.shape().dims(),k.shape().dims(),v.shape().dims());
    if qd.len()!=2 || kd.len()!=2 || vd!=kd || qd[1]!=kd[1] || heads==0 || qd[1]%heads!=0{
        return Err(Error::Shape);
    }
    same(q,dy)?;
    let(nq,nk,width)=(qd[0],kd[0],qd[1]);
    let visible=if causal{query_offset.checked_add(nq).filter(|&n|n<=nk).ok_or(Error::Shape)?}
        else{if query_offset!=0{return Err(Error::Shape);}nk};
    let(qv,kv,vv,g)=(vals(q)?,vals(k)?,vals(v)?,vals(dy)?);
    work(nq,visible,width)?;
    guard(budget,&[(qv.len(),12),(kv.len(),24),(visible,16)])?;
    let mut dq=zeros(qv.len())?;let mut dk=zeros(kv.len())?;let mut dv=zeros(vv.len())?;
    let mut p:Vec<f64>=reserve(visible)?;let mut dp:Vec<f64>=reserve(visible)?;
    let w=width/heads;let scale=(w as f64).sqrt().recip();
    for i in 0..nq{
        let count=if causal{query_offset+i+1}else{nk};
        for h in 0..heads{
            let qi=i*width+h*w;
            p.clear();dp.clear();let mut peak=f64::NEG_INFINITY;
            for j in 0..count{
                let kj=j*width+h*w;
                let score=(0..w).map(|d|qv[qi+d] as f64*kv[kj+d] as f64).sum::<f64>()*scale;
                peak=peak.max(score);p.push(score);
                dp.push((0..w).map(|d|g[qi+d] as f64*vv[kj+d] as f64).sum::<f64>());
            }
            let mut sum=0.0;
            for s in &mut p{*s=(*s-peak).exp();sum+=*s;}
            for s in &mut p{*s/=sum;}
            let weighted=p.iter().zip(&dp).map(|(&a,&b)|a*b).sum::<f64>();
            for j in 0..count{
                let kj=j*width+h*w;let ds=p[j]*(dp[j]-weighted)*scale;
                for d in 0..w{
                    dq[qi+d]+=ds*kv[kj+d] as f64;
                    dk[kj+d]+=ds*qv[qi+d] as f64;
                    dv[kj+d]+=p[j]*g[qi+d] as f64;
                }
            }
        }
    }
    drop((p,dp));
    Ok(AttentionGrad{q:finish(q.shape().clone(),dq,budget)?,
        k:finish(k.shape().clone(),dk,budget)?,v:finish(v.shape().clone(),dv,budget)?})
}

/// Scatter-add upstream embedding gradients; repeated IDs accumulate.
pub fn embedding_backward(ids:&[usize],dy:&Tensor,vocab:usize,budget:usize)->Result<Tensor,Error>{
    let d=dy.shape().dims();
    if d.len()!=2 || ids.len()!=d[0] || vocab==0 || ids.iter().any(|&id|id>=vocab){
        return Err(Error::Shape);
    }
    let shape=Shape::new(&[vocab,d[1]])?;
    if shape.elements()>crate::PARAMETER_LIMIT{return Err(Error::Budget);}
    let g=vals(dy)?;
    guard(budget,&[(shape.elements(),12)])?;
    let mut out=zeros(shape.elements())?;
    for(i,&id)in ids.iter().enumerate(){for j in 0..d[1]{
        out[id*d[1]+j]+=g[i*d[1]+j] as f64;
    }}
    finish(shape,out,budget)
}

#[cfg(test)]
mod tests{
    use super::*;
    use crate::{backend::{Backend,CpuReference},storage::DType};
    const B:usize=65536;
    fn t(d:&[usize],v:&[f32])->Tensor{Tensor::from_f32(Shape::new(d).unwrap(),v.to_vec(),B).unwrap()}
    fn dot(a:&Tensor,b:&Tensor)->f64{
        vals(a).unwrap().iter().zip(vals(b).unwrap()).map(|(&x,&y)|x as f64*y as f64).sum()
    }
    fn check_grad(x:&Tensor,grad:&Tensor,mut f:impl FnMut(&Tensor)->f64,tol:f64){
        same(x,grad).unwrap();
        let base=vals(x).unwrap();
        for(i,&a)in vals(grad).unwrap().iter().enumerate(){
            let(mut p,mut m)=(base.to_vec(),base.to_vec());p[i]+=0.001;m[i]-=0.001;
            let denom=(p[i]-m[i]) as f64;
            let numeric=(f(&t(x.shape().dims(),&p))-f(&t(x.shape().dims(),&m)))/denom;
            assert!((numeric-a as f64).abs()<tol,"index {i}: {a} vs {numeric}");
        }
    }
    #[test] fn matmul_tiled_matches_scalar(){
        for n in [1,31,32,33,65]{
            let (m,k)=(7,5);
            let a:Vec<f32>=(0..m*k).map(|i|((i%13) as f32-6.0)/7.0).collect();
            let b=vec![0.25;k*n];
            let g:Vec<f32>=(0..m*n).map(|i|((i%17) as f32-8.0)/9.0).collect();
            let d=matmul_backward(&t(&[m,k],&a),&t(&[k,n],&b),&t(&[m,n],&g),B).unwrap();
            for p in 0..k{for j in 0..n{
                let expected=(0..m).map(|i|a[i*k+p] as f64*g[i*n+j] as f64).sum::<f64>() as f32;
                assert_eq!(vals(&d.second).unwrap()[p*n+j].to_bits(),expected.to_bits());
            }}
        }
    }
    #[test]
    #[ignore = "release performance measurement"]
    fn matmul_backward_benchmark(){
        use std::{hint::black_box,time::Instant};
        let budget=64*1024*1024;
        for (m,k,n) in [(128,768,768),(128,768,2048)]{
            let make=|rows,cols| Tensor::from_f32(Shape::new(&[rows,cols]).unwrap(),
                (0..rows*cols).map(|i|((i%97) as f32-48.0)/49.0).collect(),budget).unwrap();
            let (a,b,g)=(make(m,k),make(k,n),make(m,n));
            let (av,bv,gv)=(vals(&a).unwrap(),vals(&b).unwrap(),vals(&g).unwrap());
            let scalar=||{
                let da:Vec<f32>=(0..m).flat_map(|i|(0..k).map(move |p|
                    (0..n).map(|j|gv[i*n+j] as f64*bv[p*n+j] as f64).sum::<f64>() as f32)).collect();
                let db:Vec<f32>=(0..k).flat_map(|p|(0..n).map(move |j|
                    (0..m).map(|i|av[i*k+p] as f64*gv[i*n+j] as f64).sum::<f64>() as f32)).collect();
                (da,db)
            };
            let reference=scalar();
            let actual=matmul_backward(&a,&b,&g,budget).unwrap();
            for (expected,observed) in [(&reference.0,&actual.first),(&reference.1,&actual.second)]{
                assert!(expected.iter().zip(vals(observed).unwrap()).all(|(x,y)|x.to_bits()==y.to_bits()));
            }
            let mut old=Vec::new();let mut new=Vec::new();
            for _ in 0..3{
                let start=Instant::now();black_box(scalar());old.push(start.elapsed().as_secs_f64());
                let start=Instant::now();black_box(matmul_backward(&a,&b,&g,budget).unwrap());new.push(start.elapsed().as_secs_f64());
            }
            old.sort_by(f64::total_cmp);new.sort_by(f64::total_cmp);
            println!("BACKWARD_BENCH m={m} k={k} n={n} scalar_s={} tiled_s={} speedup={} exact=true",old[1],new[1],old[1]/new[1]);
        }
    }
    #[test] fn matmul_finite_difference(){
        let a=t(&[2,3],&[0.2,-0.4,0.7,0.1,0.3,-0.2]);
        let b=t(&[3,2],&[0.5,-0.2,0.8,0.3,-0.7,0.1]);
        let g=t(&[2,2],&[0.3,-0.9,0.8,0.7]);
        let d=matmul_backward(&a,&b,&g,B).unwrap();
        check_grad(&a,&d.first,|x|dot(&CpuReference.matmul(x,&b,B).unwrap(),&g),2e-4);
        check_grad(&b,&d.second,|x|dot(&CpuReference.matmul(&a,x,B).unwrap(),&g),2e-4);
    }
    #[test] fn rms_finite_difference(){
        let x=t(&[2,3],&[0.2,-0.4,0.7,0.1,0.3,-0.2]);
        let s=t(&[3],&[0.6,1.2,-0.5]);let g=t(&[2,3],&[0.3,-0.9,0.8,0.7,0.2,-0.4]);
        let d=rms_norm_backward(&x,&s,&g,1e-5,B).unwrap();
        check_grad(&x,&d.first,|z|dot(&CpuReference.normalize_last(z,&s,None,false,1e-5,B).unwrap(),&g),4e-4);
        check_grad(&s,&d.second,|z|dot(&CpuReference.normalize_last(&x,z,None,false,1e-5,B).unwrap(),&g),4e-4);
    }
    #[test] fn swiglu_finite_difference(){
        let a=t(&[3],&[-1.,0.2,2.]);let b=t(&[3],&[0.6,1.2,-0.5]);let g=t(&[3],&[0.3,-0.9,0.8]);
        let d=swiglu_backward(&a,&b,&g,B).unwrap();
        check_grad(&a,&d.first,|x|dot(&CpuReference.swiglu(x,&b,B).unwrap(),&g),2e-4);
        check_grad(&b,&d.second,|x|dot(&CpuReference.swiglu(&a,x,B).unwrap(),&g),2e-4);
    }
    #[test] fn rope_finite_difference(){
        let x=t(&[2,4],&[0.2,-0.4,0.7,0.1,0.3,-0.2,0.8,0.6]);
        let g=t(&[2,4],&[0.3,-0.9,0.8,0.7,0.2,-0.4,0.4,-0.3]);
        let d=rope_backward(&g,2,23,B).unwrap();
        check_grad(&x,&d,|z|dot(&CpuReference.rope(z,2,23,B).unwrap(),&g),2e-4);
    }
    #[test] fn attention_all_gradients_both_masks(){
        let q=t(&[2,4],&[0.2,-0.4,0.7,0.1,0.3,-0.2,0.8,0.6]);
        let k=t(&[3,4],&[0.6,0.3,-0.2,0.4,0.1,-0.5,0.9,0.2,0.3,0.5,-0.8,0.1]);
        let v=t(&[3,4],&[-0.2,0.4,0.7,0.1,-0.3,0.2,0.8,0.6,0.3,-0.4,0.8,0.2]);
        let g=t(&[2,4],&[0.3,-0.9,0.8,0.7,0.2,-0.4,0.4,-0.3]);
        for(causal,offset)in [(true,1),(false,0)]{
            let d=attention_backward(&q,&k,&v,&g,2,causal,offset,B).unwrap();
            check_grad(&q,&d.q,|z|dot(&CpuReference.attention(z,&k,&v,2,causal,offset,B).unwrap(),&g),2e-4);
            check_grad(&k,&d.k,|z|dot(&CpuReference.attention(&q,z,&v,2,causal,offset,B).unwrap(),&g),2e-4);
            check_grad(&v,&d.v,|z|dot(&CpuReference.attention(&q,&k,z,2,causal,offset,B).unwrap(),&g),2e-4);
        }
    }
    #[test] fn no_gradient_to_future_keys(){
        let q=t(&[2,2],&[1.,2.,3.,4.]);let k=t(&[3,2],&[1.,2.,3.,4.,5.,6.]);
        let v=t(&[3,2],&[2.,4.,6.,8.,10.,12.]);let g=t(&[2,2],&[1.,1.,0.,0.]);
        let d=attention_backward(&q,&k,&v,&g,1,true,1,B).unwrap();
        assert_eq!(&vals(&d.k).unwrap()[4..],&[0.,0.]);assert_eq!(&vals(&d.v).unwrap()[4..],&[0.,0.]);
        assert_eq!(&vals(&d.q).unwrap()[2..],&[0.,0.]);
    }
    #[test] fn embedding_repeated_id(){
        let d=t(&[3,2],&[1.,2.,3.,4.,5.,6.]);
        let a=embedding_backward(&[2,0,2],&d,4,B).unwrap();
        assert_eq!(vals(&a).unwrap(),&[3.,4.,0.,0.,6.,8.,0.,0.]);
    }
    #[test] fn shape_dtype_budget_and_overflow(){
        let a=t(&[2,2],&[1.,2.,3.,4.]);let s=t(&[2],&[1.,1.]);
        let int=Tensor::zeros(Shape::new(&[2,2]).unwrap(),DType::I8,8).unwrap();
        assert!(matches!(matmul_backward(&a,&a,&s,B),Err(Error::Shape)));
        assert!(matches!(matmul_backward(&a,&a,&a,31),Err(Error::Budget)));
        assert!(matches!(rms_norm_backward(&a,&s,&int,1e-5,B),Err(Error::Shape)));
        assert!(matches!(rms_norm_backward(&a,&s,&a,0.,B),Err(Error::Shape)));
        assert!(matches!(rms_norm_backward(&a,&s,&a,1e-5,39),Err(Error::Budget)));
        assert!(matches!(swiglu_backward(&a,&s,&a,B),Err(Error::Shape)));
        assert!(matches!(swiglu_backward(&a,&a,&a,31),Err(Error::Budget)));
        assert!(matches!(rope_backward(&a,2,0,B),Err(Error::Shape)));
        assert!(matches!(rope_backward(&a,1,usize::MAX,B),Err(Error::Shape)));
        assert!(matches!(attention_backward(&a,&a,&a,&a,1,true,1,B),Err(Error::Shape)));
        assert!(matches!(attention_backward(&a,&a,&a,&a,1,false,0,175),Err(Error::Budget)));
        assert!(matches!(embedding_backward(&[0,2],&a,2,B),Err(Error::Shape)));
        assert!(matches!(embedding_backward(&[0,1],&a,2,47),Err(Error::Budget)));
        let huge=t(&[1,1],&[f32::MAX]);
        assert!(matches!(matmul_backward(&huge,&huge,&huge,B),Err(Error::NonFinite)));
    }
}
