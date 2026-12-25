use crate::{Error,Matrix,storage::{Tensor,Storage},tensor::Shape};
pub trait Backend {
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
        let scratch=a.shape().bytes(4)?.checked_add(b.shape().bytes(4)?).and_then(|n|n.checked_add(shape.bytes(4).ok()?.checked_mul(2)?)).ok_or(Error::Budget)?;
        if scratch>budget{return Err(Error::Budget);}
        let am=Matrix::new(ad[0],ad[1],fp32(a)?.to_vec())?;
        let bm=Matrix::new(bd[0],bd[1],fp32(b)?.to_vec())?;
        Tensor::from_f32(shape,am.matmul(&bm)?.values().to_vec(),budget)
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
    #[test] fn product(){let a=t(&[1,2],vec![2.,3.]);let b=t(&[2,1],vec![4.,5.]);assert_eq!(fp32(&CpuReference.matmul(&a,&b,1024).unwrap()).unwrap(),&[23.]);}
    #[test] fn stable(){let a=t(&[2,2],vec![1000.,1000.,-1000.,-1000.]);assert_eq!(fp32(&CpuReference.softmax_last(&a,16).unwrap()).unwrap(),&[0.5;4]);}
    #[test] fn budget(){let a=t(&[1,2],vec![2.,3.]);assert!(matches!(CpuReference.softmax_last(&a,4),Err(Error::Budget)));}
    #[test] fn dtype(){let a=Tensor::zeros(Shape::new(&[2]).unwrap(),crate::storage::DType::I8,8).unwrap();assert!(matches!(CpuReference.softmax_last(&a,8),Err(Error::Shape)));}
}
