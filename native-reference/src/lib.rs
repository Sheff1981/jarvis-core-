#![forbid(unsafe_code)]
pub mod tensor;
pub mod parameters;
pub mod initializer;
pub mod memory_planner;
pub mod sharded_storage;
pub mod checkpoint;
pub mod inference;
pub mod storage;
pub mod backend;
pub mod transformer;
pub mod language;
pub mod tokenizer;
pub mod corpus;
pub mod reading;
pub mod generation;
pub mod memory;
pub mod training;
pub mod backward;
const LIMIT: usize = 1 << 20;
// Dense tensor cap accommodates the 32K vocabulary embedding and output head.
// Per-operation work and caller memory budgets remain independent.
const PARAMETER_LIMIT: usize = 32 << 20;
// 16-token reference CPU windows with a 32K vocabulary (402M multiply-adds).
// Allow a bounded 128-token, 32K-vocabulary projection on the 135M pilot.
const DENSE_WORK_LIMIT: usize = 4096 * LIMIT;
#[derive(Debug, PartialEq)]
pub enum Error { Shape, Budget, NonFinite }
#[derive(Debug, PartialEq)]
pub struct Matrix { rows: usize, cols: usize, data: Vec<f32> }
impl Matrix {
    pub fn new(rows: usize, cols: usize, data: Vec<f32>) -> Result<Self, Error> {
        let n = rows.checked_mul(cols).ok_or(Error::Budget)?;
        if n > LIMIT { return Err(Error::Budget); }
        if n == 0 || n != data.len() { return Err(Error::Shape); }
        if data.iter().any(|x| !x.is_finite()) { return Err(Error::NonFinite); }
        Ok(Self { rows, cols, data })
    }
    pub fn values(&self) -> &[f32] { &self.data }
    pub fn matmul(&self, rhs: &Self) -> Result<Self, Error> {
        if self.cols != rhs.rows { return Err(Error::Shape); }
        let n = self.rows.checked_mul(rhs.cols).ok_or(Error::Budget)?;
        if n > LIMIT || n.checked_mul(self.cols).ok_or(Error::Budget)? > 64*LIMIT { return Err(Error::Budget); }
        let mut out = vec![0.0; n];
        for i in 0..self.rows {
            for k in 0..self.cols {
                for j in 0..rhs.cols {
                    out[i*rhs.cols+j] += self.data[i*self.cols+k]*rhs.data[k*rhs.cols+j];
                }
            }
        }
        Self::new(self.rows, rhs.cols, out)
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test] fn product() {
        let a=Matrix::new(2,3,vec![1.,2.,3.,4.,5.,6.]).unwrap();
        let b=Matrix::new(3,2,vec![7.,8.,9.,10.,11.,12.]).unwrap();
        assert_eq!(a.matmul(&b).unwrap().values(), &[58.,64.,139.,154.]);
    }
    #[test] fn shape() { assert_eq!(Matrix::new(2,2,vec![1.]),Err(Error::Shape)); }
    #[test] fn budget() { assert_eq!(Matrix::new(usize::MAX,2,vec![]),Err(Error::Budget)); }
    #[test] fn finite() { assert_eq!(Matrix::new(1,1,vec![f32::NAN]),Err(Error::NonFinite)); }
    #[test] fn overflow() {
        let a=Matrix::new(1,1,vec![f32::MAX]).unwrap();
        assert_eq!(a.matmul(&a),Err(Error::NonFinite));
    }
}
