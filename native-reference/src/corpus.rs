//! Bounded document ingestion and exact normalized deduplication.
use std::{collections::BTreeSet,io::{self,Read}};
#[derive(Debug,PartialEq,Eq)]
pub enum Admission { Accepted(String), Duplicate, Empty }
pub struct CorpusIndex { seen:BTreeSet<String>, max_bytes:usize, max_documents:usize, used:usize }
impl CorpusIndex {
    pub fn new(max_bytes:usize,max_documents:usize)->Self{
        Self{seen:BTreeSet::new(),max_bytes,max_documents,used:0}
    }
    pub fn len(&self)->usize{self.seen.len()}
    pub fn is_empty(&self)->bool{self.seen.is_empty()}
    pub fn payload_bytes(&self)->usize{self.used}
    pub fn ingest(&mut self,reader:impl Read,max_document_bytes:usize)->io::Result<Admission>{
        let limit=u64::try_from(max_document_bytes).unwrap_or(u64::MAX).saturating_add(1);
        let mut raw=String::new();
        reader.take(limit).read_to_string(&mut raw)?;
        if raw.len()>max_document_bytes{return Err(io::Error::other("Document budget exceeded"));}
        let clean=raw.trim_start_matches('\u{feff}').replace("\r\n","\n").replace('\r',"\n");
        if clean.chars().any(|c|c.is_control() && c!='\n' && c!='\t'){return Err(io::Error::other("Unsupported control character"));}
        let clean=clean.lines().map(str::trim).collect::<Vec<_>>().join("\n");
        let clean=clean.trim().to_owned();
        if clean.is_empty(){return Ok(Admission::Empty);}
        let key=clean.split_whitespace().collect::<Vec<_>>().join(" ").to_lowercase();
        if self.seen.contains(&key){return Ok(Admission::Duplicate);}
        let next=self.used.checked_add(key.len()).ok_or_else(||io::Error::other("Index overflow"))?;
        if next>self.max_bytes || self.len()>=self.max_documents{return Err(io::Error::other("Index budget exceeded"));}
        self.seen.insert(key);self.used=next;
        Ok(Admission::Accepted(clean))
    }
}
#[cfg(test)]
mod tests{
    use super::*;
    #[test] fn normalization_and_duplicate(){
        let mut x=CorpusIndex::new(1024,10);
        assert_eq!(x.ingest("\u{feff}  Привет\r\n мир  ".as_bytes(),100).unwrap(),Admission::Accepted("Привет\nмир".into()));
        assert_eq!(x.ingest("ПРИВЕТ мир".as_bytes(),100).unwrap(),Admission::Duplicate);
        assert_eq!(x.len(),1);
    }
    #[test] fn rejects_without_mutation(){
        let mut x=CorpusIndex::new(3,1);
        assert!(x.ingest(&b"abcd"[..],3).is_err());
        assert!(x.ingest(&b"abcd"[..],4).is_err());
        assert!(x.ingest(&b"\xff"[..],4).is_err());
        assert!(x.ingest(&b"a\0"[..],4).is_err());
        assert_eq!(x.ingest(&b"  "[..],4).unwrap(),Admission::Empty);
        assert!(x.is_empty());
        assert_eq!(x.ingest(&b"abc"[..],3).unwrap(),Admission::Accepted("abc".into()));
        assert!(x.ingest(&b"d"[..],3).is_err());
        assert_eq!(x.payload_bytes(),3);
    }
}
