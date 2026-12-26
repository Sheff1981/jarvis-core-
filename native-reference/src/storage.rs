//! CPU reference storage; device backends must implement their own allocation.
use crate::{Error,tensor::Shape};
#[derive(Clone,Copy,Debug,PartialEq,Eq)]
pub enum DType { F32, F16, I8 }
impl DType {
    pub fn bytes(self)->usize { match self { Self::F32=>4,Self::F16=>2,Self::I8=>1 } }
}
#[derive(Debug)]
pub enum Storage { F32(Vec<f32>), F16Bits(Vec<u16>), I8(Vec<i8>) }
#[derive(Debug)]
pub struct Tensor { shape:Shape, storage:Storage }
impl Tensor {
    pub fn zeros(shape:Shape,dtype:DType,budget:usize)->Result<Self,Error> {
        if shape.bytes(dtype.bytes())?>budget { return Err(Error::Budget); }
        let n=shape.elements();
        fn allocate<T:Default+Clone>(n:usize)->Result<Vec<T>,Error> {
            let mut v=Vec::new();
            v.try_reserve_exact(n).map_err(|_|Error::Budget)?;
            v.resize(n,T::default());
            Ok(v)
        }
        let storage=match dtype {
            DType::F32=>Storage::F32(allocate(n)?),
            DType::F16=>Storage::F16Bits(allocate(n)?),
            DType::I8=>Storage::I8(allocate(n)?)
        };
        Ok(Self{shape,storage})
    }
    pub fn shape(&self)->&Shape { &self.shape }
    pub(crate) fn f32_mut(&mut self)->Option<&mut [f32]> { match &mut self.storage { Storage::F32(v)=>Some(v),_=>None } }
    pub fn storage(&self)->&Storage { &self.storage }
    pub fn dtype(&self)->DType { match &self.storage { Storage::F32(_)=>DType::F32,Storage::F16Bits(_)=>DType::F16,Storage::I8(_)=>DType::I8 } }
    pub fn from_f32(shape:Shape,data:Vec<f32>,budget:usize)->Result<Self,Error> {
        if shape.bytes(4)?>budget { return Err(Error::Budget); }
        if shape.elements()!=data.len() { return Err(Error::Shape); }
        if data.iter().any(|v|!v.is_finite()) { return Err(Error::NonFinite); }
        Ok(Self{shape,storage:Storage::F32(data)})
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test] fn types() {
        for d in [DType::F32,DType::F16,DType::I8] {
            let t=Tensor::zeros(Shape::new(&[2,3]).unwrap(),d,24).unwrap();
            assert_eq!(t.dtype(),d);
            assert_eq!(t.shape().elements(),6);
        }
    }
    #[test] fn budget() { assert!(matches!(Tensor::zeros(Shape::new(&[1028_000_000]).unwrap(),DType::F32,1024),Err(Error::Budget))); }
    #[test] fn finite() { assert!(matches!(Tensor::from_f32(Shape::new(&[1]).unwrap(),vec![f32::NAN],4),Err(Error::NonFinite))); }
    #[test] fn shape() { assert!(matches!(Tensor::from_f32(Shape::new(&[2]).unwrap(),vec![1.],8),Err(Error::Shape))); }
    #[test] fn values() {
        let t=Tensor::from_f32(Shape::new(&[2]).unwrap(),vec![1.,2.],8).unwrap();
        assert!(matches!(t.storage(),Storage::F32(v) if v==&[1.,2.]));
    }
}
