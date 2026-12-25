//! Metadata-only parameter registry. No weight allocation.
use std::collections::BTreeMap;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DType { F32, F16, BF16, I8, I4 }
impl DType {
    pub fn bytes(self, n: u64) -> Option<u64> {
        match self {
            Self::F32 => n.checked_mul(4),
            Self::F16 | Self::BF16 => n.checked_mul(2),
            Self::I8 => Some(n),
            Self::I4 => Some(n / 2 + n % 2),
        }
    }
}
#[derive(Debug, PartialEq, Eq)]
pub enum RegistryError { InvalidName, InvalidShape, Duplicate, Overflow, Budget }
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Parameter {
    pub shape: Vec<u64>,
    pub dtype: DType,
    pub elements: u64,
    pub bytes: u64,
}
#[derive(Debug)]
pub struct Registry {
    entries: BTreeMap<String, Parameter>,
    elements: u64,
    bytes: u64,
    budget: u64,
}
impl Registry {
    pub fn new(budget: u64) -> Self {
        Self { entries: BTreeMap::new(), elements: 0, bytes: 0, budget }
    }
    pub fn register(&mut self, name: &str, shape: &[u64], dtype: DType) -> Result<(), RegistryError> {
        use RegistryError::*;
        if name.is_empty() || name.len() > 256 || !name.bytes().all(|b| b.is_ascii_alphanumeric() || b"._-".contains(&b)) { return Err(InvalidName); }
        if self.entries.contains_key(name) { return Err(Duplicate); }
        if shape.is_empty() || shape.len() > 16 || shape.contains(&0) { return Err(InvalidShape); }
        let elements = shape.iter().try_fold(1u64, |a, &b| a.checked_mul(b)).ok_or(Overflow)?;
        let bytes = dtype.bytes(elements).ok_or(Overflow)?;
        let total_elements = self.elements.checked_add(elements).ok_or(Overflow)?;
        let total_bytes = self.bytes.checked_add(bytes).ok_or(Overflow)?;
        if total_bytes > self.budget { return Err(Budget); }
        self.entries.insert(name.to_owned(), Parameter { shape: shape.to_vec(), dtype, elements, bytes });
        self.elements = total_elements;
        self.bytes = total_bytes;
        Ok(())
    }
    pub fn elements(&self) -> u64 { self.elements }
    pub fn bytes(&self) -> u64 { self.bytes }
    pub fn get(&self, name: &str) -> Option<&Parameter> { self.entries.get(name) }
    pub fn iter(&self) -> impl Iterator<Item = (&str, &Parameter)> {
        self.entries.iter().map(|(k,v)| (k.as_str(),v))
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test] fn billion_metadata() {
        let mut r = Registry::new(4_112_000_000);
        r.register("model.weight", &[1_028_000_000], DType::F32).unwrap();
        assert_eq!(r.elements(), 1_028_000_000);
        assert_eq!(r.bytes(), 4_112_000_000);
    }
    #[test] fn formats() {
        assert_eq!(DType::F32.bytes(3), Some(12));
        assert_eq!(DType::F16.bytes(3), Some(6));
        assert_eq!(DType::BF16.bytes(3), Some(6));
        assert_eq!(DType::I8.bytes(3), Some(3));
        assert_eq!(DType::I4.bytes(3), Some(2));
        assert_eq!(DType::I4.bytes(u64::MAX), Some(u64::MAX/2+1));
    }
    #[test] fn atomic_rejection() {
        let mut r = Registry::new(4);
        r.register("a", &[1], DType::F32).unwrap();
        assert_eq!(r.register("a", &[1], DType::F32), Err(RegistryError::Duplicate));
        assert_eq!(r.register("b", &[1], DType::F32), Err(RegistryError::Budget));
        assert_eq!(r.register("b", &[0], DType::F32), Err(RegistryError::InvalidShape));
        assert_eq!(r.register("b", &[u64::MAX,2], DType::I8), Err(RegistryError::Overflow));
        assert_eq!(r.register("b", &[u64::MAX], DType::F32), Err(RegistryError::Overflow));
        assert_eq!(r.register("", &[1], DType::I8), Err(RegistryError::InvalidName));
        assert_eq!((r.elements(),r.bytes(),r.iter().count()),(1,4,1));
        assert!(r.get("b").is_none());
    }
    #[test] fn stable_order_and_packing() {
        let mut r = Registry::new(4);
        r.register("z", &[3], DType::I4).unwrap();
        r.register("a", &[3], DType::I4).unwrap();
        assert_eq!(r.bytes(),4);
        assert_eq!(r.iter().map(|(k,_)| k).collect::<Vec<_>>(),vec!["a","z"]);
    }
}
