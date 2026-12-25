//! Shape contract independent of storage and compute backend.
use crate::Error;
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Shape { dims: Vec<usize>, elements: usize }
impl Shape {
    pub fn new(dims: &[usize]) -> Result<Self, Error> {
        if dims.len()>8 || dims.contains(&0) { return Err(Error::Shape); }
        let elements=dims.iter().try_fold(1usize, |n,&d| n.checked_mul(d)).ok_or(Error::Budget)?;
        Ok(Self { dims:dims.to_vec(), elements })
    }
    pub fn dims(&self)->&[usize] { &self.dims }
    pub fn elements(&self)->usize { self.elements }
    pub fn bytes(&self, element_bytes:usize)->Result<usize,Error> {
        if element_bytes==0 { return Err(Error::Shape); }
        self.elements.checked_mul(element_bytes).ok_or(Error::Budget)
    }
    pub fn reshape(&self,dims:&[usize])->Result<Self,Error> {
        let next=Self::new(dims)?;
        if next.elements!=self.elements { return Err(Error::Shape); }
        Ok(next)
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test] fn billion_without_allocation() {
        let s=Shape::new(&[1_028_000_000]).unwrap();
        assert_eq!(s.bytes(2).unwrap(),2_056_000_000);
    }
    #[test] fn scalar() { assert_eq!(Shape::new(&[]).unwrap().elements(),1); }
    #[test] fn overflow() { assert_eq!(Shape::new(&[usize::MAX,2]),Err(Error::Budget)); }
    #[test] fn zero() { assert_eq!(Shape::new(&[0]),Err(Error::Shape)); }
    #[test] fn reshape() {
        let s=Shape::new(&[2,3,4]).unwrap();
        assert_eq!(s.reshape(&[6,4]).unwrap().dims(), &[6,4]);
        assert_eq!(s.reshape(&[5]),Err(Error::Shape));
    }
}
