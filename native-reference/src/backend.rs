use crate::{Error,Matrix,storage::{Tensor,Storage},tensor::Shape};
pub trait Backend {
    fn name(&self)->&'static str;
    fn matmul(&self,a:&Tensor,b:&Tensor,budget:usize)->Result<Tensor,Error>;
    fn softmax_last(&self,x:&Tensor,budget:usize)->Result<Tensor,Error>;
}
pub struct CpuReference;
fn fp32(x:&Tensor)->Result<&[f32],Error>{
    match x.storage(){Storage::F32(v)=>Ok(v),_=>Err(Error::Shape)}
}
impl Backend for CpuReference {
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
    use super::*;
    fn t(d:&[usize],v:Vec<f32>)->Tensor{Tensor::from_f32(Shape::new(d).unwrap(),v,1024).unwrap()}
    #[test] fn product(){let a=t(&[1,2],vec![2.,3.]);let b=t(&[2,1],vec![4.,5.]);assert_eq!(fp32(&CpuReference.matmul(&a,&b,1024).unwrap()).unwrap(),&[23.]);}
    #[test] fn stable(){let a=t(&[2,2],vec![1000.,1000.,-1000.,-1000.]);assert_eq!(fp32(&CpuReference.softmax_last(&a,16).unwrap()).unwrap(),&[0.5;4]);}
    #[test] fn budget(){let a=t(&[1,2],vec![2.,3.]);assert!(matches!(CpuReference.softmax_last(&a,4),Err(Error::Budget)));}
    #[test] fn dtype(){let a=Tensor::zeros(Shape::new(&[2]).unwrap(),crate::storage::DType::I8,8).unwrap();assert!(matches!(CpuReference.softmax_last(&a,8),Err(Error::Shape)));}
}
