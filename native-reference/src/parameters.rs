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

/// Dense decoder layout matching language::LanguageModel (untied output head).
#[derive(Debug, Clone, Copy)]
pub struct DecoderLayout {
    pub vocab:u64, pub hidden:u64, pub heads:u64, pub layers:u32, pub ff:u64,
}
impl DecoderLayout {
    pub fn registry(self,dtype:DType,budget:u64)->Result<Registry,RegistryError>{
        let Self{vocab,hidden,heads,layers,ff}=self;
        if vocab==0 || hidden==0 || heads==0 || ff==0 || layers==0 || layers>4096
            || hidden%heads!=0 || (hidden/heads)%2!=0 {
            return Err(RegistryError::InvalidShape);
        }
        let mut r=Registry::new(budget);
        r.register("embedding",&[vocab,hidden],dtype)?;
        for i in 0..layers{
            for (name,shape) in [
                ("attention_norm",vec![hidden]),("q",vec![hidden,hidden]),
                ("k",vec![hidden,hidden]),("v",vec![hidden,hidden]),
                ("o",vec![hidden,hidden]),("ffn_norm",vec![hidden]),
                ("gate",vec![hidden,ff]),("up",vec![hidden,ff]),
                ("down",vec![ff,hidden])] {
                r.register(&format!("layers.{i:04}.{name}"),&shape,dtype)?;
            }
        }
        r.register("final_norm",&[hidden],dtype)?;
        r.register("head",&[hidden,vocab],dtype)?;
        Ok(r)
    }
    /// Experimental scale ladder with fixed vocabulary for controlled comparisons.
    pub const PILOT_1M:Self=Self{vocab:512,hidden:128,heads:4,layers:4,ff:384};
    pub const PILOT_10M:Self=Self{vocab:512,hidden:384,heads:6,layers:6,ff:896};
    /// Russian-language 100M candidate; metadata only until runtime validation.
    pub const PILOT_100M:Self=Self{vocab:10240,hidden:768,heads:12,layers:12,ff:2048};
    /// Expanded Russian dialogue candidate; keeps the 100M checkpoint layout intact.
    pub const PILOT_135M_RU:Self=Self{vocab:32768,..Self::PILOT_100M};
    /// Persistent FP32 weights and two FP64 AdamW moments only.
    pub fn adamw_persistent_bytes(self)->Result<u64,RegistryError>{
        self.registry(DType::F32,u64::MAX)?.elements().checked_mul(20).ok_or(RegistryError::Overflow)
    }
    /// Candidate billion-scale configuration, not a trained model.
    pub const BILLION:Self=Self{vocab:32000,hidden:2048,heads:16,layers:20,ff:4608};
}
#[cfg(test)]
mod layout_tests{
    use super::*;
    #[test]fn small_exact(){
        let c=DecoderLayout{vocab:10,hidden:4,heads:2,layers:2,ff:8};
        let r=c.registry(DType::F32,1680).unwrap();
        assert_eq!(r.elements(),420);
    }
    #[test]fn scale_ladder(){
        for (layout,min,max) in [(DecoderLayout::PILOT_1M,900_000,1_100_000),(DecoderLayout::PILOT_10M,9_000_000,11_000_000)]{
            let r=layout.registry(DType::F32,u64::MAX).unwrap();
            assert!((min..=max).contains(&r.elements()),"{}",r.elements());
            assert_eq!(layout.adamw_persistent_bytes().unwrap(),r.elements()*20);
        }
    }
    #[test]fn hundred_million_layout(){
        let c=DecoderLayout::PILOT_100M;
        let r=c.registry(DType::F32,u64::MAX).unwrap();
        assert_eq!(r.elements(),100682496);
        assert_eq!(r.bytes(),402729984);
        assert_eq!(c.adamw_persistent_bytes().unwrap(),2013649920);
        assert_eq!(r.iter().count(),111);
        assert!(matches!(c.registry(DType::F32,402729983),Err(RegistryError::Budget)));
    }
    #[test]fn expanded_russian_layout(){
        let c=DecoderLayout::PILOT_135M_RU;
        let r=c.registry(DType::F32,u64::MAX).unwrap();
        assert_eq!(r.elements(),135285504);
        assert_eq!(r.bytes(),541142016);
        assert_eq!(c.adamw_persistent_bytes().unwrap(),2705710080);
        assert_eq!(r.get("embedding").unwrap().shape,vec![32768,768]);
        assert_eq!(r.get("head").unwrap().shape,vec![768,32768]);
    }
    #[test]fn billion(){
        let r=DecoderLayout::BILLION.registry(DType::F32,u64::MAX).unwrap();
        assert_eq!(r.elements(),1032931328);
        assert_eq!(r.iter().count(),183);
        assert_eq!(r.get("layers.0019.down").unwrap().shape,vec![4608,2048]);
    }
    #[test]fn invalid_and_budget(){
        let c=DecoderLayout::BILLION;
        assert!(matches!(c.registry(DType::F32,1),Err(RegistryError::Budget)));
        assert!(matches!(DecoderLayout{heads:3,..c}.registry(DType::F32,u64::MAX),Err(RegistryError::InvalidShape)));
        assert!(matches!(DecoderLayout{vocab:u64::MAX,..c}.registry(DType::F32,u64::MAX),Err(RegistryError::Overflow)));
    }
}
