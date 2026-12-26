//! Lazy per-tensor chunk planning; budget covers payload, not process RSS.
use crate::parameters::{DType, Registry};
#[derive(Debug, PartialEq, Eq)]
pub enum PlanError { Budget, Overflow }
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Chunk { pub offset: u64, pub elements: u64, pub byte_offset: u64, pub bytes: u64 }
#[derive(Debug, Clone)]
pub struct Chunks { dtype: DType, total: u64, next: u64, capacity: u64 }
impl Chunks {
    pub fn new(dtype: DType, total: u64, budget: u64) -> Result<Self, PlanError> {
        dtype.bytes(total).ok_or(PlanError::Overflow)?;
        let capacity = match dtype {
            DType::F32 => budget / 4,
            DType::F16 | DType::BF16 => budget / 2,
            DType::I8 => budget,
            DType::I4 => budget.saturating_mul(2) & !1,
        };
        if capacity == 0 { return Err(PlanError::Budget); }
        Ok(Self { dtype, total, next: 0, capacity })
    }
    pub fn count_chunks(&self) -> u64 {
        let n = self.total - self.next;
        n / self.capacity + u64::from(n % self.capacity != 0)
    }
}
impl Iterator for Chunks {
    type Item = Chunk;
    fn next(&mut self) -> Option<Chunk> {
        if self.next == self.total { return None; }
        let elements = self.capacity.min(self.total - self.next);
        let chunk = Chunk { offset: self.next, elements, byte_offset: self.dtype.bytes(self.next)?, bytes: self.dtype.bytes(elements)? };
        self.next += elements;
        Some(chunk)
    }
}
#[derive(Debug, PartialEq, Eq)]
pub struct Plan { pub weight_bytes: u64, pub chunks: u64, pub payload_budget: u64, pub peak_payload_bytes: u64 }
pub fn plan(registry: &Registry, ram_budget: u64, reserved: u64) -> Result<Plan, PlanError> {
    let budget = ram_budget.checked_sub(reserved).filter(|&n| n > 0).ok_or(PlanError::Budget)?;
    let mut chunks = 0u64;
    let mut peak = 0u64;
    for (_, p) in registry.iter() {
        let mut c = Chunks::new(p.dtype,p.elements,budget)?;
        chunks = chunks.checked_add(c.count_chunks()).ok_or(PlanError::Overflow)?;
        if let Some(first) = c.next() { peak = peak.max(first.bytes); }
    }
    Ok(Plan { weight_bytes: registry.bytes(), chunks, payload_budget: budget, peak_payload_bytes: peak })
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test] fn billion_lazy() {
        let mut r=Registry::new(u64::MAX);
        r.register("weight",&[1_028_000_000],DType::F32).unwrap();
        let p=plan(&r,64*1024*1024,16*1024*1024).unwrap();
        assert_eq!(p.weight_bytes,4_112_000_000);
        assert_eq!(p.chunks,82);
        assert_eq!(p.peak_payload_bytes,48*1024*1024);
    }
    #[test] fn packed_offsets() {
        let c=Chunks::new(DType::I4,9,2).unwrap().collect::<Vec<_>>();
        assert_eq!(c,vec![Chunk{offset:0,elements:4,byte_offset:0,bytes:2},Chunk{offset:4,elements:4,byte_offset:2,bytes:2},Chunk{offset:8,elements:1,byte_offset:4,bytes:1}]);
    }
    #[test] fn exact_and_tail() {
        for dtype in [DType::F32,DType::F16,DType::BF16,DType::I8,DType::I4] {
            let c=Chunks::new(dtype,19,8).unwrap().collect::<Vec<_>>();
            assert_eq!(c.iter().map(|x|x.elements).sum::<u64>(),19);
            assert_eq!(c.iter().map(|x|x.bytes).sum::<u64>(),dtype.bytes(19).unwrap());
            assert!(c.iter().all(|x|x.bytes<=8));
        }
    }
    #[test] fn invalid_budgets() {
        assert!(matches!(Chunks::new(DType::F32,1,3),Err(PlanError::Budget)));
        assert!(matches!(Chunks::new(DType::F32,u64::MAX,8),Err(PlanError::Overflow)));
        assert_eq!(plan(&Registry::new(0),1,2),Err(PlanError::Budget));
    }
}
