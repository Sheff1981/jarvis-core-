use crate::{Error,storage::{Tensor,Storage},tensor::Shape};
pub trait Backend {
    fn attention(&self,q:&Tensor,k:&Tensor,v:&Tensor,heads:usize,causal:bool,query_offset:usize,budget:usize)->Result<Tensor,Error>;
    fn rope(&self,x:&Tensor,heads:usize,offset:usize,budget:usize)->Result<Tensor,Error>;
    fn gelu(&self,x:&Tensor,budget:usize)->Result<Tensor,Error>;
    fn swiglu(&self,gate:&Tensor,value:&Tensor,budget:usize)->Result<Tensor,Error>;
    fn normalize_last(&self,x:&Tensor,scale:&Tensor,bias:Option<&Tensor>,center:bool,eps:f32,budget:usize)->Result<Tensor,Error>;
    fn silu(&self,x:&Tensor,budget:usize)->Result<Tensor,Error>;
    fn add(&self,a:&Tensor,b:&Tensor,budget:usize)->Result<Tensor,Error>;
    fn name(&self)->&'static str;
    fn matmul(&self,a:&Tensor,b:&Tensor,budget:usize)->Result<Tensor,Error>;
    fn softmax_last(&self,x:&Tensor,budget:usize)->Result<Tensor,Error>;
}
pub struct CpuReference;
fn fp32(x:&Tensor)->Result<&[f32],Error>{
    match x.storage(){Storage::F32(v)=>Ok(v),_=>Err(Error::Shape)}
}
impl Backend for CpuReference {
    /// Scaled dot-product multi-head attention of pre-projected FP32 Q, K, V.
    /// Tensors are [tokens, hidden_width]. In causal mode query_offset is the
    /// index in the key sequence of the first query (e.g. cached decoding).
    /// Scratch is one f64 score row, never a [heads, queries, keys] matrix.
    fn attention(&self,q:&Tensor,k:&Tensor,v:&Tensor,heads:usize,causal:bool,query_offset:usize,budget:usize)->Result<Tensor,Error>{
        let (qd,kd,vd)=(q.shape().dims(),k.shape().dims(),v.shape().dims());
        if qd.len()!=2 || kd.len()!=2 || vd!=kd || qd[1]!=kd[1] || heads==0 || qd[1]%heads!=0{
            return Err(Error::Shape);
        }
        let (nq,nk,width)=(qd[0],kd[0],qd[1]);
        let visible=if causal{
            query_offset.checked_add(nq).filter(|&n|n<=nk).ok_or(Error::Shape)?
        }else{
            if query_offset!=0{return Err(Error::Shape);}
            nk
        };
        let (qv,kv,vv)=(fp32(q)?,fp32(k)?,fp32(v)?);
        let work=nq.checked_mul(visible).and_then(|n|n.checked_mul(width)).ok_or(Error::Budget)?;
        if work>64*crate::LIMIT{return Err(Error::Budget);}
        let bytes=q.shape().bytes(4)?.checked_add(visible.checked_mul(8).ok_or(Error::Budget)?).ok_or(Error::Budget)?;
        if bytes>budget{return Err(Error::Budget);}
        let mut out=Vec::new();
        out.try_reserve_exact(qv.len()).map_err(|_|Error::Budget)?;
        let mut scores:Vec<f64>=Vec::new();
        scores.try_reserve_exact(visible).map_err(|_|Error::Budget)?;
        let head_width=width/heads;
        let scale=(head_width as f64).sqrt().recip();
        for i in 0..nq{
            let count=if causal{query_offset+i+1}else{nk};
            for h in 0..heads{
                let base=h*head_width;
                let query=&qv[i*width+base..i*width+base+head_width];
                scores.clear();
                let mut peak=f64::NEG_INFINITY;
                for j in 0..count{
                    let key=&kv[j*width+base..j*width+base+head_width];
                    let dot=query.iter().zip(key).map(|(&a,&b)|a as f64*b as f64).sum::<f64>()*scale;
                    peak=peak.max(dot);
                    scores.push(dot);
                }
                let mut denom=0.0;
                for score in &mut scores{
                    *score=(*score-peak).exp();
                    denom+=*score;
                }
                for d in 0..head_width{
                    let mut sum=0.0;
                    for (j,&weight) in scores.iter().enumerate(){
                        sum+=(weight/denom)*vv[j*width+base+d] as f64;
                    }
                    out.push(sum as f32);
                }
            }
        }
        Tensor::from_f32(q.shape().clone(),out,budget)
    }
    /// Rotate adjacent pairs independently in each head of [sequence, width].
    /// The absolute position is offset + row, with the standard base 10,000.
    fn rope(&self,x:&Tensor,heads:usize,offset:usize,budget:usize)->Result<Tensor,Error>{
        let d=x.shape().dims();
        if d.len()!=2 || heads==0 || d[1]%heads!=0{return Err(Error::Shape);}
        let w=d[1]/heads;
        if w%2!=0 || offset.checked_add(d[0]-1).map_or(true,|p|p>1_000_000){return Err(Error::Shape);}
        let values=fp32(x)?;
        if x.shape().bytes(4)?>budget{return Err(Error::Budget);}
        let mut out=Vec::new();
        out.try_reserve_exact(values.len()).map_err(|_|Error::Budget)?;
        for (i,row) in values.chunks_exact(d[1]).enumerate(){
            for head in row.chunks_exact(w){
                for (j,pair) in head.chunks_exact(2).enumerate(){
                    let angle=(offset+i) as f64/10000_f64.powf(2.0*j as f64/w as f64);
                    let (s,c)=angle.sin_cos();
                    let (a,b)=(pair[0] as f64,pair[1] as f64);
                    out.push((a*c-b*s) as f32);
                    out.push((a*s+b*c) as f32);
                }
            }
        }
        Tensor::from_f32(x.shape().clone(),out,budget)
    }
    /// Tanh approximation of Gaussian error linear unit.
    fn gelu(&self,x:&Tensor,budget:usize)->Result<Tensor,Error>{
        let values=fp32(x)?;
        if x.shape().bytes(4)?>budget{return Err(Error::Budget);}
        let mut out=Vec::new();
        out.try_reserve_exact(values.len()).map_err(|_|Error::Budget)?;
        out.extend(values.iter().map(|&v|{
            let x=v as f64;
            (0.5*x*(1.0+((2.0/std::f64::consts::PI).sqrt()*(x+0.044715*x*x*x)).tanh())) as f32
        }));
        Tensor::from_f32(x.shape().clone(),out,budget)
    }
    /// Gated activation, SiLU(gate) * value, without an intermediate tensor.
    fn swiglu(&self,gate:&Tensor,value:&Tensor,budget:usize)->Result<Tensor,Error>{
        if gate.shape()!=value.shape(){return Err(Error::Shape);}
        let (g,v)=(fp32(gate)?,fp32(value)?);
        if gate.shape().bytes(4)?>budget{return Err(Error::Budget);}
        let mut out=Vec::new();
        out.try_reserve_exact(g.len()).map_err(|_|Error::Budget)?;
        out.extend(g.iter().zip(v).map(|(&a,&b)|{
            let a=a as f64;
            let act=if a>=0.0{a/(1.0+(-a).exp())}else{let e=a.exp();a*e/(1.0+e)};
            (act*b as f64) as f32
        }));
        Tensor::from_f32(gate.shape().clone(),out,budget)
    }
    fn normalize_last(&self,x:&Tensor,scale:&Tensor,bias:Option<&Tensor>,center:bool,eps:f32,budget:usize)->Result<Tensor,Error>{
        let w=*x.shape().dims().last().ok_or(Error::Shape)?;
        if !eps.is_finite() || eps<=0. || scale.shape().dims()!=[w] || bias.is_some_and(|b|b.shape().dims()!=[w]) {return Err(Error::Shape);}
        if x.shape().bytes(4)?>budget{return Err(Error::Budget);}
        let s=fp32(scale)?;
        let b=bias.map(fp32).transpose()?;
        let mut out=Vec::new();
        out.try_reserve_exact(x.shape().elements()).map_err(|_|Error::Budget)?;
        for row in fp32(x)?.chunks_exact(w){
            let mean=if center {row.iter().map(|&v|v as f64).sum::<f64>()/w as f64}else{0.};
            let variance=row.iter().map(|&v|(v as f64-mean).powi(2)).sum::<f64>()/w as f64;
            let inv=(variance+eps as f64).sqrt().recip();
            for (i,&v) in row.iter().enumerate(){out.push(((v as f64-mean)*inv*s[i] as f64+b.map_or(0.,|z|z[i]) as f64) as f32);}
        }
        Tensor::from_f32(x.shape().clone(),out,budget)
    }
    fn silu(&self,x:&Tensor,budget:usize)->Result<Tensor,Error>{
        if x.shape().bytes(4)?>budget{return Err(Error::Budget);}
        let mut out=Vec::new();
        out.try_reserve_exact(x.shape().elements()).map_err(|_|Error::Budget)?;
        out.extend(fp32(x)?.iter().map(|&v|if v>=0.{v/(1.+(-v).exp())}else{let e=v.exp();v*e/(1.+e)}));
        Tensor::from_f32(x.shape().clone(),out,budget)
    }
    fn add(&self,a:&Tensor,b:&Tensor,budget:usize)->Result<Tensor,Error>{
        if a.shape()!=b.shape(){return Err(Error::Shape);}
        if a.shape().bytes(4)?>budget{return Err(Error::Budget);}
        let mut out=Vec::new();
        out.try_reserve_exact(a.shape().elements()).map_err(|_|Error::Budget)?;
        out.extend(fp32(a)?.iter().zip(fp32(b)?).map(|(x,y)|x+y));
        Tensor::from_f32(a.shape().clone(),out,budget)
    }
    fn name(&self)->&'static str{"cpu-reference"}
    fn matmul(&self,a:&Tensor,b:&Tensor,budget:usize)->Result<Tensor,Error>{
        let (ad,bd)=(a.shape().dims(),b.shape().dims());
        if ad.len()!=2 || bd.len()!=2 || ad[1]!=bd[0]{return Err(Error::Shape);}
        let shape=Shape::new(&[ad[0],bd[1]])?;
        let (m,k,n)=(ad[0],ad[1],bd[1]);
        let work=m.checked_mul(k).and_then(|v|v.checked_mul(n)).ok_or(Error::Budget)?;
        if work>crate::DENSE_WORK_LIMIT || shape.elements()>crate::PARAMETER_LIMIT || shape.bytes(4)?>budget{return Err(Error::Budget);}
        let (av,bv)=(fp32(a)?,fp32(b)?);
        if av.len()>crate::PARAMETER_LIMIT || bv.len()>crate::PARAMETER_LIMIT{return Err(Error::Budget);}
        // Borrow input weights; allocate only the result, preserving accumulation order.
        let mut out=Vec::new();
        out.try_reserve_exact(shape.elements()).map_err(|_|Error::Budget)?;
        out.resize(shape.elements(),0.0);
        for i in 0..m { for p in 0..k { for j in 0..n {
            out[i*n+j]+=av[i*k+p]*bv[p*n+j];
        }}}
        Tensor::from_f32(shape,out,budget)
    }
    fn softmax_last(&self,x:&Tensor,budget:usize)->Result<Tensor,Error>{
        let width=*x.shape().dims().last().ok_or(Error::Shape)?;
        if x.shape().bytes(4)?>budget{return Err(Error::Budget);}
        let values=fp32(x)?;
        let mut out=Vec::new();
        out.try_reserve_exact(values.len()).map_err(|_|Error::Budget)?;
        for row in values.chunks_exact(width){
            let peak=row.iter().copied().fold(f32::NEG_INFINITY,f32::max);
            let start=out.len();
            out.extend(row.iter().map(|v|(*v-peak).exp()));
            let sum:f32=out[start..].iter().sum();
            for v in &mut out[start..]{*v/=sum;}
        }
        Tensor::from_f32(x.shape().clone(),out,budget)
    }
}
#[cfg(test)]
mod tests{
    #[test] fn attention_scaled_dot_product(){
        let q=t(&[1,2],vec![2_f32.sqrt(),0.]);
        let k=t(&[2,2],vec![1.,0.,0.,1.]);
        let v=t(&[2,2],vec![10.,0.,0.,10.]);
        let y=CpuReference.attention(&q,&k,&v,1,false,0,24).unwrap();
        let p=1_f32.exp()/(1.+1_f32.exp());
        close(fp32(&y).unwrap()[0],10.*p);
        close(fp32(&y).unwrap()[1],10.*(1.-p));
    }
    #[test] fn attention_independent_heads(){
        let q=t(&[1,2],vec![1.,-1.]);
        let k=t(&[2,2],vec![1.,1.,-1.,-1.]);
        let v=t(&[2,2],vec![1.,10.,0.,0.]);
        let y=CpuReference.attention(&q,&k,&v,2,false,0,24).unwrap();
        let p=1./(1.+(-2_f32).exp());
        close(fp32(&y).unwrap()[0],p);
        close(fp32(&y).unwrap()[1],10.*(1.-p));
    }
    #[test] fn attention_causal_no_future(){
        let q=t(&[3,1],vec![0.;3]);
        let k=t(&[3,1],vec![0.;3]);
        let v=t(&[3,1],vec![2.,4.,100.]);
        let y=CpuReference.attention(&q,&k,&v,1,true,0,36).unwrap();
        assert_eq!(fp32(&y).unwrap()[..2],[2.,3.]);
        close(fp32(&y).unwrap()[2],106./3.);
        let changed=t(&[3,1],vec![2.,4.,-100.]);
        let z=CpuReference.attention(&q,&k,&changed,1,true,0,36).unwrap();
        assert_eq!(fp32(&z).unwrap()[..2],fp32(&y).unwrap()[..2]);
    }
    #[test] fn attention_cached_query_matches_full(){
        let q=t(&[3,2],vec![1.,2.,2.,-1.,-1.,3.]);
        let k=t(&[3,2],vec![1.,0.,0.,1.,-1.,2.]);
        let v=t(&[3,2],vec![1.,4.,2.,8.,3.,16.]);
        let full=CpuReference.attention(&q,&k,&v,1,true,0,48).unwrap();
        let last=t(&[1,2],vec![-1.,3.]);
        let cached=CpuReference.attention(&last,&k,&v,1,true,2,32).unwrap();
        assert_eq!(&fp32(&full).unwrap()[4..],fp32(&cached).unwrap());
    }
    #[test] fn attention_extreme_logits(){
        let q=t(&[1,1],vec![f32::MAX]);
        let k=t(&[2,1],vec![f32::MAX,-f32::MAX]);
        let v=t(&[2,1],vec![3.,7.]);
        let y=CpuReference.attention(&q,&k,&v,1,false,0,20).unwrap();
        assert_eq!(fp32(&y).unwrap(),&[3.]);
        let both=t(&[2,1],vec![f32::MAX;2]);
        let y=CpuReference.attention(&q,&both,&v,1,false,0,20).unwrap();
        assert_eq!(fp32(&y).unwrap(),&[5.]);
    }
    #[test] fn attention_validation_and_budget(){
        let a=t(&[2,2],vec![1.;4]);
        let b=t(&[1,2],vec![1.;2]);
        let c=t(&[2,1],vec![1.;2]);
        let scalar=t(&[],vec![1.]);
        let q=Tensor::zeros(Shape::new(&[2,2]).unwrap(),crate::storage::DType::F16,8).unwrap();
        for (x,y,z,h,causal,offset) in [(&a,&a,&a,0,false,0),(&a,&a,&a,3,false,0),(&a,&a,&b,1,false,0),(&a,&c,&c,1,false,0),(&scalar,&a,&a,1,false,0),(&a,&b,&b,1,true,0),(&a,&a,&a,1,true,usize::MAX),(&a,&a,&a,1,false,1),(&q,&a,&a,1,false,0),(&a,&q,&a,1,false,0),(&a,&a,&q,1,false,0)]{
            assert!(matches!(CpuReference.attention(x,y,z,h,causal,offset,64),Err(Error::Shape)));
        }
        assert!(matches!(CpuReference.attention(&a,&a,&a,1,false,0,31),Err(Error::Budget)));
        assert!(CpuReference.attention(&a,&a,&a,1,false,0,32).is_ok());
    }
    #[test] fn attention_work_guard(){
        let a=Tensor::zeros(Shape::new(&[4097,4]).unwrap(),crate::storage::DType::F32,100_000).unwrap();
        assert!(matches!(CpuReference.attention(&a,&a,&a,1,false,0,1_000_000),Err(Error::Budget)));
    }
    fn close(a:f32,b:f32){assert!((a-b).abs()<2e-6,"{a} != {b}");}
    #[test] fn rope_identity_and_offset(){
        let a=t(&[1,2],vec![1.,0.]);
        assert_eq!(fp32(&CpuReference.rope(&a,1,0,8).unwrap()).unwrap(),&[1.,0.]);
        let y=CpuReference.rope(&a,1,1,8).unwrap();
        let v=fp32(&y).unwrap();
        close(v[0],1_f32.cos());close(v[1],1_f32.sin());
    }
    #[test] fn rope_multihead_and_frequency(){
        let a=t(&[2,8],vec![1.,0.,1.,0.,2.,0.,2.,0.,1.,0.,1.,0.,2.,0.,2.,0.]);
        let y=CpuReference.rope(&a,2,1,64).unwrap();
        let v=fp32(&y).unwrap();
        for (i,row) in v.chunks_exact(8).enumerate(){
            let p=(i+1) as f32;
            for (head,m) in [(0,1.0),(4,2.0)]{
                close(row[head],m*p.cos());close(row[head+1],m*p.sin());
                close(row[head+2],m*(p/100.).cos());close(row[head+3],m*(p/100.).sin());
                close(row[head..head+4].iter().map(|x|x*x).sum(),2.*m*m);
            }
        }
    }
    #[test] fn rope_validation(){
        let a=t(&[2,4],vec![1.;8]);
        for (h,p) in [(0,0),(3,0),(4,0),(1,usize::MAX),(1,1_000_000)]{
            assert!(matches!(CpuReference.rope(&a,h,p,32),Err(Error::Shape)));
        }
        assert!(matches!(CpuReference.rope(&t(&[4],vec![1.;4]),1,0,16),Err(Error::Shape)));
        assert!(matches!(CpuReference.rope(&a,2,0,31),Err(Error::Budget)));
        let q=Tensor::zeros(Shape::new(&[1,2]).unwrap(),crate::storage::DType::I8,8).unwrap();
        assert!(matches!(CpuReference.rope(&q,1,0,8),Err(Error::Shape)));
    }
    #[test] fn gelu_known_and_extreme(){
        let a=t(&[5],vec![-1.,0.,1.,-f32::MAX,f32::MAX]);
        let y=CpuReference.gelu(&a,20).unwrap();let v=fp32(&y).unwrap();
        close(v[0],-0.158808);close(v[1],0.);close(v[2],0.841192);
        assert_eq!(v[3],0.);assert_eq!(v[4],f32::MAX);
    }
    #[test] fn swiglu_known(){
        let g=t(&[3],vec![-1.,0.,1.]);let v=t(&[3],vec![2.,3.,4.]);
        let y=CpuReference.swiglu(&g,&v,12).unwrap();let y=fp32(&y).unwrap();
        close(y[0],-0.5378828);close(y[1],0.);close(y[2],2.9242344);
    }
    #[test] fn gated_validation(){
        let a=t(&[2],vec![1.,2.]);let b=t(&[1,2],vec![1.,2.]);
        let q=Tensor::zeros(Shape::new(&[2]).unwrap(),crate::storage::DType::F16,8).unwrap();
        assert!(matches!(CpuReference.gelu(&a,7),Err(Error::Budget)));
        assert!(matches!(CpuReference.gelu(&q,8),Err(Error::Shape)));
        assert!(matches!(CpuReference.swiglu(&a,&b,8),Err(Error::Shape)));
        assert!(matches!(CpuReference.swiglu(&a,&q,8),Err(Error::Shape)));
        assert!(matches!(CpuReference.swiglu(&q,&a,8),Err(Error::Shape)));
        assert!(matches!(CpuReference.swiglu(&a,&a,7),Err(Error::Budget)));
        let huge=t(&[1],vec![f32::MAX]);
        assert!(matches!(CpuReference.swiglu(&huge,&huge,4),Err(Error::NonFinite)));
    }
    #[test] fn norm(){let a=t(&[1,2],vec![1.,3.]);let s=t(&[2],vec![1.,1.]);let y=CpuReference.normalize_last(&a,&s,None,true,1e-5,8).unwrap();assert!((fp32(&y).unwrap()[0]+1.).abs()<1e-4);}
    #[test] fn rms(){let a=t(&[2],vec![3.,3.]);let s=t(&[2],vec![1.,1.]);let y=CpuReference.normalize_last(&a,&s,None,false,1e-5,8).unwrap();assert!((fp32(&y).unwrap()[0]-1.).abs()<1e-4);}
    #[test] fn activation(){let a=t(&[2],vec![0.,-1000.]);assert_eq!(fp32(&CpuReference.silu(&a,8).unwrap()).unwrap(),&[0.,0.]);}
    #[test] fn residual(){let a=t(&[2],vec![1.,2.]);assert_eq!(fp32(&CpuReference.add(&a,&a,8).unwrap()).unwrap(),&[2.,4.]);}
    use super::*;
    fn t(d:&[usize],v:Vec<f32>)->Tensor{Tensor::from_f32(Shape::new(d).unwrap(),v,1024).unwrap()}
    #[test] fn large_borrowed_projection(){
        let a=Tensor::from_f32(Shape::new(&[1,1024]).unwrap(),vec![1.;1024],4096).unwrap();
        let b=Tensor::from_f32(Shape::new(&[1024,1025]).unwrap(),vec![1.;1024*1025],4*1024*1025).unwrap();
        let y=CpuReference.matmul(&a,&b,1025*4).unwrap();
        assert!(fp32(&y).unwrap().iter().all(|&x|x==1024.));
        assert!(matches!(CpuReference.matmul(&a,&b,1025*4-1),Err(Error::Budget)));
    }
    #[test] fn product(){let a=t(&[1,2],vec![2.,3.]);let b=t(&[2,1],vec![4.,5.]);assert_eq!(fp32(&CpuReference.matmul(&a,&b,1024).unwrap()).unwrap(),&[23.]);}
    #[test] fn stable(){let a=t(&[2,2],vec![1000.,1000.,-1000.,-1000.]);assert_eq!(fp32(&CpuReference.softmax_last(&a,16).unwrap()).unwrap(),&[0.5;4]);}
    #[test] fn budget(){let a=t(&[1,2],vec![2.,3.]);assert!(matches!(CpuReference.softmax_last(&a,4),Err(Error::Budget)));}
    #[test] fn dtype(){let a=Tensor::zeros(Shape::new(&[2]).unwrap(),crate::storage::DType::I8,8).unwrap();assert!(matches!(CpuReference.softmax_last(&a,8),Err(Error::Shape)));}
}
