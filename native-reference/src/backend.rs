use crate::{Error,Matrix,storage::{Tensor,Storage},tensor::Shape};
pub trait Backend {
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
