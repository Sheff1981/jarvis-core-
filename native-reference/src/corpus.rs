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


/// Single-writer persistent corpus. Numbered immutable UTF-8 documents are the
/// durable index; a rebuilt in-memory fingerprint index narrows duplicate checks.
pub struct DiskCorpus { root:std::path::PathBuf, max_document_bytes:usize, max_documents:usize, fingerprints:std::collections::BTreeMap<u64,Vec<usize>>, count:usize }
impl DiskCorpus {
    pub fn open(root:&std::path::Path,max_document_bytes:usize,max_documents:usize)->io::Result<Self>{
        if max_document_bytes==0 || max_documents==0{return Err(io::Error::other("Invalid corpus limits"));}
        std::fs::create_dir_all(root)?;
        if !std::fs::symlink_metadata(root)?.is_dir(){return Err(io::Error::other("Invalid corpus directory"));}
        let mut corpus=Self{root:root.to_path_buf(),max_document_bytes,max_documents,fingerprints:std::collections::BTreeMap::new(),count:0};
        for (i,p) in corpus.paths()?.iter().enumerate(){
            let text=corpus.read_document(p)?;
            corpus.fingerprints.entry(Self::fingerprint(&text)).or_default().push(i);
            corpus.count+=1;
        }
        Ok(corpus)
    }
    fn paths(&self)->io::Result<Vec<std::path::PathBuf>>{
        let mut paths=Vec::new();
        for entry in std::fs::read_dir(&self.root)?{
            let entry=entry?;
            let name=entry.file_name();
            let name=name.to_str().ok_or_else(||io::Error::other("Invalid filename"))?;
            if !entry.file_type()?.is_file() || name.len()!=24 || !name.ends_with(".txt") || !name[..20].bytes().all(|b|b.is_ascii_digit()){
                return Err(io::Error::other("Unexpected corpus entry"));
            }
            if paths.len()>=self.max_documents{return Err(io::Error::other("Document count exceeded"));}
            paths.push(entry.path());
        }
        paths.sort();
        for (i,p) in paths.iter().enumerate(){
            if p.file_name().and_then(|n|n.to_str())!=Some(format!("{i:020}.txt").as_str()){return Err(io::Error::other("Non-contiguous corpus index"));}
        }
        Ok(paths)
    }
    fn fingerprint(text:&str)->u64{
        let key=text.split_whitespace().collect::<Vec<_>>().join(" ").to_lowercase();
        key.bytes().fold(0xcbf29ce484222325u64,|h,b|(h^u64::from(b)).wrapping_mul(0x100000001b3))
    }
    fn read_document(&self,p:&std::path::Path)->io::Result<String>{
        let mut normalizer=CorpusIndex::new(usize::MAX,1);
        match normalizer.ingest(std::fs::File::open(p)?,self.max_document_bytes)?{
            Admission::Accepted(s)=>Ok(s),_=>Err(io::Error::other("Invalid stored document"))
        }
    }
    pub fn len(&self)->io::Result<usize>{Ok(self.count)}
    pub fn is_empty(&self)->io::Result<bool>{Ok(self.len()?==0)}
    pub fn ingest(&mut self,reader:impl Read)->io::Result<Admission>{
        use std::io::Write;
        let mut normalizer=CorpusIndex::new(usize::MAX,1);
        let clean=match normalizer.ingest(reader,self.max_document_bytes)?{
            Admission::Accepted(s)=>s,other=>return Ok(other)
        };
        let key=clean.split_whitespace().collect::<Vec<_>>().join(" ").to_lowercase();
        let hash=Self::fingerprint(&clean);
        if let Some(candidates)=self.fingerprints.get(&hash){
            for i in candidates{
                let text=self.read_document(&self.root.join(format!("{i:020}.txt")))?;
                if text.split_whitespace().collect::<Vec<_>>().join(" ").to_lowercase()==key{return Ok(Admission::Duplicate);}
            }
        }
        if self.count>=self.max_documents{return Err(io::Error::other("Document count exceeded"));}
        let path=self.root.join(format!("{:020}.txt",self.count));
        let mut file=std::fs::OpenOptions::new().write(true).create_new(true).open(&path)?;
        let result=file.write_all(clean.as_bytes()).and_then(|_|file.sync_all());
        drop(file);
        if let Err(e)=result{let _=std::fs::remove_file(&path);return Err(e);}
        self.fingerprints.entry(hash).or_default().push(self.count);
        self.count+=1;
        Ok(Admission::Accepted(clean))
    }
    pub fn visit(&self,mut emit:impl FnMut(&str)->io::Result<()>)->io::Result<()>{
        for p in self.paths()?{
            let mut normalizer=CorpusIndex::new(usize::MAX,1);
            match normalizer.ingest(std::fs::File::open(p)?,self.max_document_bytes)?{
                Admission::Accepted(s)=>emit(&s)?,_=>return Err(io::Error::other("Invalid stored document"))
            }
        }
        Ok(())
    }
}
#[cfg(test)]
mod disk_tests{
    use super::*;
    #[test] fn persistent_reopen(){
        let root=std::env::temp_dir().join(format!("jarvis-corpus-{}-{}",std::process::id(),std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_nanos()));
        let mut c=DiskCorpus::open(&root,128,2).unwrap();
        assert_eq!(c.ingest("Наука".as_bytes()).unwrap(),Admission::Accepted("Наука".into()));
        drop(c);
        let mut c=DiskCorpus::open(&root,128,2).unwrap();
        assert_eq!(c.ingest(" НАУКА ".as_bytes()).unwrap(),Admission::Duplicate);
        c.ingest("Физика".as_bytes()).unwrap();
        assert!(c.ingest("Математика".as_bytes()).is_err());
        let mut docs=Vec::new();
        c.visit(|s|{docs.push(s.to_owned());Ok(())}).unwrap();
        assert_eq!(docs,vec!["Наука","Физика"]);
        std::fs::remove_dir_all(root).unwrap();
    }
}

 /// Provenance is supplied by the importer; it is not proof of licensing.
#[derive(Debug,Clone,PartialEq,Eq)]
pub struct Provenance {
    pub source:String,pub author:String,pub license:String,pub language:String,pub discipline:String,
}
#[derive(Debug,Clone,PartialEq,Eq)]
pub struct DocumentManifest {
    pub provenance:Provenance,pub bytes:u64,pub sha256:[u8;32],
}
impl DocumentManifest {
    pub fn new(text:&str,mut provenance:Provenance)->io::Result<Self>{
        if provenance.author.trim().is_empty(){provenance.author="UNKNOWN".into();}
        for field in [&provenance.source,&provenance.author,&provenance.license,&provenance.language,&provenance.discipline]{
            if field.trim().is_empty() || field.len()>4096 || field.chars().any(char::is_control){
                return Err(io::Error::other("Invalid provenance field"));
            }
        }
        if text.trim().is_empty(){return Err(io::Error::other("Empty document"));}
        Ok(Self{provenance,bytes:text.len() as u64,sha256:crate::training::checkpoint::sha256(text.as_bytes())})
    }
    pub fn verify(&self,text:&str)->bool{
        self.bytes==text.len() as u64 && self.sha256==crate::training::checkpoint::sha256(text.as_bytes())
    }
    pub fn to_tsv(&self)->String{
        let p=&self.provenance;
        let hash=self.sha256.iter().map(|b|format!("{b:02x}")).collect::<String>();
        format!("JRVPROV1\t{}\t{}\t{}\t{}\t{}\t{}\t{}",self.bytes,hash,p.source,p.author,p.license,p.language,p.discipline)
    }
}
#[cfg(test)]
mod provenance_tests{
    use super::*;
    fn provenance()->Provenance{Provenance{source:"local:test".into(),author:"Test author".into(),license:"CC0-1.0".into(),language:"ru".into(),discipline:"physics".into()}}
    #[test] fn integrity_and_metadata(){
        let m=DocumentManifest::new("abc",provenance()).unwrap();
        assert!(m.verify("abc"));assert!(!m.verify("abd"));
        assert!(m.to_tsv().contains("ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"));
        for author in ["","  ","UNKNOWN","Аноним","Коллектив авторов","Автор А"]{
            let mut p=provenance();p.author=author.into();
            let m=DocumentManifest::new("abc",p).unwrap();
            assert_eq!(m.provenance.author,if author.trim().is_empty(){"UNKNOWN"}else{author});
        }
        let mut p=provenance();p.license.clear();
        assert!(DocumentManifest::new("abc",p).is_err());
    }
}

 /// Import one local text with declared provenance. Metadata is written before
 /// document publication; a failed import removes its newly created sidecar.
 /// Single writer only; interrupted imports require reconciliation.
pub fn import_text(corpus:&mut DiskCorpus,metadata_root:&std::path::Path,reader:impl Read,provenance:Provenance)->io::Result<Admission>{
    import_text_checked(corpus,metadata_root,reader,provenance,|_|Ok(()))
}
/// Optional quality gate runs on normalized text before any persistent write.
pub fn import_text_checked(corpus:&mut DiskCorpus,metadata_root:&std::path::Path,reader:impl Read,provenance:Provenance,check:impl FnOnce(&str)->io::Result<()>)->io::Result<Admission>{
    use std::io::Write;
    let mut normalizer=CorpusIndex::new(usize::MAX,1);
    let text=match normalizer.ingest(reader,corpus.max_document_bytes)?{
        Admission::Accepted(s)=>s,other=>return Ok(other)
    };
    check(&text)?;
    let manifest=DocumentManifest::new(&text,provenance)?;
    std::fs::create_dir_all(metadata_root)?;
    if !std::fs::symlink_metadata(metadata_root)?.is_dir() || std::fs::canonicalize(metadata_root)?==std::fs::canonicalize(&corpus.root)?{
        return Err(io::Error::other("Metadata must use a separate directory"));
    }
    let path=metadata_root.join(format!("{:020}.tsv",corpus.count));
    let mut file=std::fs::OpenOptions::new().write(true).create_new(true).open(&path)?;
    let result=file.write_all(manifest.to_tsv().as_bytes()).and_then(|_|file.sync_all());
    drop(file);
    if let Err(e)=result{let _=std::fs::remove_file(&path);return Err(e);}
    match corpus.ingest(text.as_bytes()){
        Ok(Admission::Accepted(s))=>Ok(Admission::Accepted(s)),
        other=>{std::fs::remove_file(&path)?;other}
    }
}
#[cfg(test)]
mod import_tests{
    use super::*;
    #[test] fn import_and_duplicate(){
        let root=std::env::temp_dir().join(format!("jarvis-import-{}-{}",std::process::id(),std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_nanos()));
        let mut corpus=DiskCorpus::open(&root.join("docs"),1024,10).unwrap();
        let meta=root.join("meta");
        let p=Provenance{source:"local:science".into(),author:"Author".into(),license:"CC0-1.0".into(),language:"ru".into(),discipline:"science".into()};
        assert!(import_text_checked(&mut corpus,&meta,"123 !!!".as_bytes(),p.clone(),|text|{
            if quality_signals(text,1024)?.alphabetic==0{return Err(io::Error::other("No letters"));}
            Ok(())
        }).is_err());
        assert_eq!(corpus.len().unwrap(),0);
        assert!(!meta.exists());
        assert_eq!(import_text(&mut corpus,&meta,"Наука".as_bytes(),p.clone()).unwrap(),Admission::Accepted("Наука".into()));
        assert_eq!(import_text(&mut corpus,&meta," НАУКА ".as_bytes(),p).unwrap(),Admission::Duplicate);
        assert_eq!(std::fs::read_dir(&meta).unwrap().count(),1);
        assert!(std::fs::read_to_string(meta.join("00000000000000000000.tsv")).unwrap().starts_with("JRVPROV1\t"));
        std::fs::remove_dir_all(root).unwrap();
    }
}

#[derive(Debug,Default,PartialEq,Eq)]
pub struct ImportStats {pub accepted:u64,pub duplicates:u64,pub empty:u64,pub failed:u64,pub accepted_bytes:u64}
/// Import explicitly catalogued local files, in caller-supplied order.
/// Fail fast on storage/import errors; report unreadable source files individually.
pub fn import_batch(
    corpus:&mut DiskCorpus,metadata_root:&std::path::Path,
    entries:impl IntoIterator<Item=(std::path::PathBuf,Provenance)>,
    max_entries:usize,report:impl FnMut(&std::path::Path,&str)->io::Result<()>
)->io::Result<ImportStats>{
    import_batch_checked(corpus,metadata_root,entries,max_entries,|_,_|Ok(()),report)
}
/// Batch admission policy checks provenance and normalized text before writes.
pub fn import_batch_checked(
    corpus:&mut DiskCorpus,metadata_root:&std::path::Path,
    entries:impl IntoIterator<Item=(std::path::PathBuf,Provenance)>,
    max_entries:usize,mut check:impl FnMut(&Provenance,&str)->io::Result<()>,
    mut report:impl FnMut(&std::path::Path,&str)->io::Result<()>
)->io::Result<ImportStats>{
    let mut stats=ImportStats::default();
    for (i,(path,provenance)) in entries.into_iter().enumerate(){
        if i>=max_entries{return Err(io::Error::other("Batch entry limit exceeded"));}
        let file=match std::fs::symlink_metadata(&path).and_then(|m|{
            if !m.is_file(){return Err(io::Error::other("Source is not a regular file"));}
            std::fs::File::open(&path)
        }){
            Ok(f)=>f,Err(e)=>{stats.failed+=1;report(&path,&format!("SOURCE_ERROR: {e}"))?;continue;}
        };
        let policy_provenance=provenance.clone();
        match import_text_checked(corpus,metadata_root,file,provenance,|text|check(&policy_provenance,text)){
            Ok(Admission::Accepted(s))=>{
                stats.accepted+=1;
                stats.accepted_bytes=stats.accepted_bytes.checked_add(s.len() as u64).ok_or_else(||io::Error::other("Statistics overflow"))?;
                report(&path,"ACCEPTED")?;
            }
            Ok(Admission::Duplicate)=>{stats.duplicates+=1;report(&path,"DUPLICATE")?;}
            Ok(Admission::Empty)=>{stats.empty+=1;report(&path,"EMPTY")?;}
            Err(e)=>{report(&path,&format!("IMPORT_ERROR: {e}"))?;return Err(e);}
        }
    }
    Ok(stats)
}
#[cfg(test)]
mod batch_tests{
    use super::*;
    #[test] fn batch_statistics(){
        let root=std::env::temp_dir().join(format!("jarvis-batch-{}-{}",std::process::id(),std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_nanos()));
        let mut corpus=DiskCorpus::open(&root.join("docs"),1024,10).unwrap();
        let p=Provenance{source:"local:test".into(),author:"Author".into(),license:"CC0-1.0".into(),language:"ru".into(),discipline:"science".into()};
        let mut entries=Vec::new();
        for (name,content) in [("a","Наука"),("b"," НАУКА "),("c"," ")]{
            let path=root.join(name);std::fs::write(&path,content).unwrap();entries.push((path,p.clone()));
        }
        entries.push((root.join("missing"),p));
        let mut log=Vec::new();
        let stats=import_batch(&mut corpus,&root.join("meta"),entries,4,|_,s|{log.push(s.to_owned());Ok(())}).unwrap();
        assert_eq!(stats,ImportStats{accepted:1,duplicates:1,empty:1,failed:1,accepted_bytes:10});
        assert_eq!(log.len(),4);assert_eq!(corpus.len().unwrap(),1);
        let path=root.join("rejected");std::fs::write(&path,"Другой документ").unwrap();
        let p=Provenance{source:"local:test".into(),author:"Author".into(),license:"unknown".into(),language:"ru".into(),discipline:"science".into()};
        assert!(import_batch_checked(&mut corpus,&root.join("meta"),[(path,p)],1,
            |p,_|if p.license=="CC0-1.0"{Ok(())}else{Err(io::Error::other("License not approved"))},
            |_,_|Ok(())).is_err());
        assert_eq!(corpus.len().unwrap(),1);
        assert_eq!(audit_library(&corpus,&root.join("meta")).unwrap(),1);
        std::fs::remove_dir_all(root).unwrap();
    }
}

impl DocumentManifest {
    pub fn from_tsv(line:&str)->io::Result<Self>{
        let fields:Vec<_>=line.split('\t').collect();
        if fields.len()!=8 || fields[0]!="JRVPROV1" || fields[2].len()!=64 || !fields[2].bytes().all(|b|b.is_ascii_hexdigit()){
            return Err(io::Error::other("Invalid manifest format"));
        }
        let bytes=fields[1].parse::<u64>().map_err(io::Error::other)?;
        let mut sha256=[0u8;32];
        for (i,b) in sha256.iter_mut().enumerate(){*b=u8::from_str_radix(&fields[2][i*2..i*2+2],16).map_err(io::Error::other)?;}
        let provenance=Provenance{source:fields[3].into(),author:fields[4].into(),license:fields[5].into(),language:fields[6].into(),discipline:fields[7].into()};
        Self::new("validation",provenance.clone())?;
        if bytes==0{return Err(io::Error::other("Empty manifest"));}
        Ok(Self{provenance,bytes,sha256})
    }
}
/// Verify exact stored bytes and a one-to-one mapping between documents and manifests.
/// Requires exclusive access to the library during the audit.
pub fn audit_library(corpus:&DiskCorpus,metadata_root:&std::path::Path)->io::Result<u64>{
    let paths=corpus.paths()?;
    if paths.len()!=corpus.count{return Err(io::Error::other("Stale corpus index"));}
    if !std::fs::symlink_metadata(metadata_root)?.is_dir(){return Err(io::Error::other("Invalid metadata directory"));}
    let mut count=0usize;
    for entry in std::fs::read_dir(metadata_root)?{
        let entry=entry?;let name=entry.file_name();
        let name=name.to_str().ok_or_else(||io::Error::other("Invalid metadata filename"))?;
        if !entry.file_type()?.is_file() || name.len()!=24 || !name.ends_with(".tsv") || !name[..20].bytes().all(|b|b.is_ascii_digit()){
            return Err(io::Error::other("Unexpected metadata entry"));
        }
        let id=name[..20].parse::<usize>().map_err(io::Error::other)?;
        if id>=paths.len(){return Err(io::Error::other("Orphan metadata"));}
        count+=1;
    }
    if count!=paths.len(){return Err(io::Error::other("Missing metadata"));}
    for (i,path) in paths.iter().enumerate(){
        let mut raw=String::new();
        std::fs::File::open(path)?.take((corpus.max_document_bytes as u64).saturating_add(1)).read_to_string(&mut raw)?;
        if raw.len()>corpus.max_document_bytes{return Err(io::Error::other("Document budget exceeded"));}
        let mut meta=String::new();
        std::fs::File::open(metadata_root.join(format!("{i:020}.tsv")))?.take(32769).read_to_string(&mut meta)?;
        if meta.len()>32768{return Err(io::Error::other("Metadata budget exceeded"));}
        let manifest=DocumentManifest::from_tsv(&meta)?;
        if !manifest.verify(&raw){return Err(io::Error::other(format!("Integrity mismatch: document {i}")));}
    }
    Ok(count as u64)
}
#[cfg(test)]
mod audit_tests{
    use super::*;
    #[test] fn detects_corruption_and_orphans(){
        let root=std::env::temp_dir().join(format!("jarvis-audit-{}-{}",std::process::id(),std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_nanos()));
        let mut c=DiskCorpus::open(&root.join("docs"),1024,10).unwrap();
        let meta=root.join("meta");
        let p=Provenance{source:"local:test".into(),author:"Author".into(),license:"CC0-1.0".into(),language:"ru".into(),discipline:"science".into()};
        import_text(&mut c,&meta,"Наука".as_bytes(),p).unwrap();
        assert_eq!(audit_library(&c,&meta).unwrap(),1);
        let orphan=meta.join("00000000000000000001.tsv");
        std::fs::write(&orphan,"invalid").unwrap();
        assert!(audit_library(&c,&meta).is_err());
        std::fs::remove_file(orphan).unwrap();
        std::fs::write(root.join("docs/00000000000000000000.txt"),"Наука ").unwrap();
        assert!(audit_library(&c,&meta).is_err());
        std::fs::remove_dir_all(root).unwrap();
    }
}

/// Observable quality signals; policy decisions remain with the caller.
#[derive(Debug,PartialEq,Eq)]
pub struct QualitySignals {
    pub words:usize,
    pub alphabetic:usize,
    pub characters:usize,
    pub repeated_lines:usize,
}
pub fn quality_signals(text:&str,max_bytes:usize)->io::Result<QualitySignals>{
    if text.len()>max_bytes{return Err(io::Error::other("Quality byte budget exceeded"));}
    let mut seen=BTreeSet::new();
    let mut repeated_lines=0;
    for line in text.lines().map(str::trim).filter(|s|!s.is_empty()){
        if !seen.insert(line.to_lowercase()){repeated_lines+=1;}
    }
    Ok(QualitySignals{words:text.split_whitespace().count(),
        alphabetic:text.chars().filter(|c|c.is_alphabetic()).count(),
        characters:text.chars().count(),repeated_lines})
}
#[cfg(test)]
mod quality_tests{
    use super::*;
    #[test] fn unicode_quality_signals(){
        assert_eq!(quality_signals("Ёж 42\nёж 42",100).unwrap(),
            QualitySignals{words:4,alphabetic:4,characters:11,repeated_lines:1});
        assert_eq!(quality_signals("123 !!!",100).unwrap().alphabetic,0);
        assert!(quality_signals("ёж",3).is_err());
    }
}

/// Lexical near-duplicate score using unique consecutive three-word shingles.
 /// This is a bounded reference comparison, not semantic similarity.
pub fn near_duplicate_score(a:&str,b:&str,max_words:usize)->io::Result<f64>{
    fn shingles(text:&str,limit:usize)->io::Result<BTreeSet<[String;3]>>{
        let words:Vec<String>=text.split_whitespace().take(limit.saturating_add(1)).map(str::to_lowercase).collect();
        if words.len()>limit{return Err(io::Error::other("Shingle word budget exceeded"));}
        Ok(words.windows(3).map(|w|[w[0].clone(),w[1].clone(),w[2].clone()]).collect())
    }
    let a=shingles(a,max_words)?;
    let b=shingles(b,max_words)?;
    let union=a.union(&b).count();
    if union==0{return Ok(0.0);}
    Ok(a.intersection(&b).count() as f64/union as f64)
}
#[cfg(test)]
mod near_duplicate_tests{
    use super::*;
    #[test] fn lexical_overlap_oracle(){
        assert_eq!(near_duplicate_score("а б в г д","А Б В Г Д",10).unwrap(),1.0);
        assert_eq!(near_duplicate_score("а б в г д","а б в г е",10).unwrap(),0.5);
        assert_eq!(near_duplicate_score("а б в","г д е",10).unwrap(),0.0);
        assert_eq!(near_duplicate_score("а б","а б",10).unwrap(),0.0);
        assert!(near_duplicate_score("а б в","а б в",2).is_err());
    }
}

#[derive(Debug,Clone,Copy,PartialEq,Eq)]
pub enum DatasetSplit { Train, Validation, Test }
/// Stable content-based assignment; percentages are expected proportions, not quotas.
pub fn dataset_split(text:&str,seed:u64,train_percent:u8,validation_percent:u8)->io::Result<DatasetSplit>{
    let cutoff=u16::from(train_percent)+u16::from(validation_percent);
    if train_percent==0 || validation_percent==0 || cutoff>=100{return Err(io::Error::other("Invalid split ratios"));}
    let key=text.split_whitespace().collect::<Vec<_>>().join(" ").to_lowercase();
    if key.is_empty(){return Err(io::Error::other("Empty split document"));}
    let mut bytes=seed.to_le_bytes().to_vec();bytes.extend_from_slice(key.as_bytes());
    let hash=crate::training::checkpoint::sha256(&bytes);
    let bucket=u64::from_le_bytes(hash[..8].try_into().unwrap())%100;
    Ok(if bucket<u64::from(train_percent){DatasetSplit::Train}else if bucket<u64::from(cutoff){DatasetSplit::Validation}else{DatasetSplit::Test})
}
#[derive(Debug,Default,PartialEq,Eq)]
pub struct SplitStats {pub train:u64,pub validation:u64,pub test:u64}
/// Audit first, then emit one document at a time with its stable split.
/// Caller must keep exclusive access for the entire operation.
pub fn visit_dataset(corpus:&DiskCorpus,metadata_root:&std::path::Path,seed:u64,train_percent:u8,validation_percent:u8,mut emit:impl FnMut(DatasetSplit,&str)->io::Result<()>)->io::Result<SplitStats>{
    dataset_split("ratio check",seed,train_percent,validation_percent)?;
    audit_library(corpus,metadata_root)?;
    let mut stats=SplitStats::default();
    corpus.visit(|text|{
        let split=dataset_split(text,seed,train_percent,validation_percent)?;
        emit(split,text)?;
        match split{DatasetSplit::Train=>stats.train+=1,DatasetSplit::Validation=>stats.validation+=1,DatasetSplit::Test=>stats.test+=1}
        Ok(())
    })?;
    Ok(stats)
}
#[cfg(test)]
mod split_tests{
    use super::*;
    #[test] fn normalized_duplicates_never_cross_splits(){
        let variants=["Наука и техника"," НАУКА  И ТЕХНИКА ","Наука\r\nи\tтехника","наука и техника"];
        for seed in 0..256 {
            let expected=dataset_split(variants[0],seed,90,5).unwrap();
            for text in variants {
                assert_eq!(dataset_split(text,seed,90,5).unwrap(),expected);
            }
        }
        let mut index=CorpusIndex::new(4096,16);
        assert!(matches!(index.ingest(variants[0].as_bytes(),1024).unwrap(),Admission::Accepted(_)));
        for text in &variants[1..] {
            assert_eq!(index.ingest(text.as_bytes(),1024).unwrap(),Admission::Duplicate);
        }
        assert_eq!(index.len(),1);
    }
    #[test] fn stable_and_normalized(){
        assert_eq!(dataset_split("Наука  и техника",42,90,5).unwrap(),dataset_split(" НАУКА\nИ ТЕХНИКА ",42,90,5).unwrap());
        assert!(dataset_split("x",42,95,5).is_err());
        assert!(dataset_split(" ",42,90,5).is_err());
        let mut stats=SplitStats::default();
        for i in 0..10000{
            match dataset_split(&format!("document {i}"),42,90,5).unwrap(){
                DatasetSplit::Train=>stats.train+=1,DatasetSplit::Validation=>stats.validation+=1,DatasetSplit::Test=>stats.test+=1
            }
        }
        assert!((8700..9300).contains(&stats.train));
        assert!((350..650).contains(&stats.validation));
        assert!((350..650).contains(&stats.test));
    }
}

const TOKEN_MAGIC:&[u8;8]=b"JRVTOK01";
/// One bounded document per record; little-endian u32 IDs, SHA-256 per record.
/// Header binds the stream to the exact tokenizer artifact.
pub fn write_token_dataset(mut out:impl std::io::Write,corpus:&DiskCorpus,metadata_root:&std::path::Path,tok:&crate::tokenizer::ByteBpe,seed:u64,max_tokens:usize)->io::Result<SplitStats>{
    if max_tokens<2 || max_tokens>u32::MAX as usize{return Err(io::Error::other("Invalid token limit"));}
    let artifact=tok.to_artifact(64*1024*1024).map_err(|e|io::Error::other(format!("{e:?}")))?;
    out.write_all(TOKEN_MAGIC)?;
    out.write_all(&crate::training::checkpoint::sha256(&artifact))?;
    let stats=visit_dataset(corpus,metadata_root,seed,90,5,|split,text|{
        let ids=tok.encode(text,max_tokens-2).map_err(|e|io::Error::other(format!("{e:?}")))?;
        let count=ids.len().checked_add(2).ok_or_else(||io::Error::other("Token count overflow"))?;
        if count>max_tokens{return Err(io::Error::other("Token budget exceeded"));}
        let mut record=vec![match split{DatasetSplit::Train=>0,DatasetSplit::Validation=>1,DatasetSplit::Test=>2}];
        record.extend_from_slice(&(count as u32).to_le_bytes());
        for id in std::iter::once(crate::tokenizer::BOS).chain(ids).chain(std::iter::once(crate::tokenizer::EOS)){
            record.extend_from_slice(&u32::try_from(id).map_err(io::Error::other)?.to_le_bytes());
        }
        out.write_all(&record)?;
        out.write_all(&crate::training::checkpoint::sha256(&record))?;
        Ok(())
    })?;
    out.write_all(&[255])?;
    out.flush()?;
    Ok(stats)
}
pub fn read_token_dataset(mut input:impl Read,tok:&crate::tokenizer::ByteBpe,max_tokens:usize,mut emit:impl FnMut(DatasetSplit,&[usize])->io::Result<()>)->io::Result<SplitStats>{
    let mut magic=[0;8];input.read_exact(&mut magic)?;
    if &magic!=TOKEN_MAGIC{return Err(io::Error::other("Invalid token dataset magic"));}
    let artifact=tok.to_artifact(64*1024*1024).map_err(|e|io::Error::other(format!("{e:?}")))?;
    let mut digest=[0;32];input.read_exact(&mut digest)?;
    if digest!=crate::training::checkpoint::sha256(&artifact){return Err(io::Error::other("Tokenizer mismatch"));}
    let mut stats=SplitStats::default();
    loop{
        let mut tag=[0];input.read_exact(&mut tag)?;
        if tag[0]==255{if input.read(&mut tag)?!=0{return Err(io::Error::other("Trailing dataset bytes"));}return Ok(stats);}
        let split=match tag[0]{0=>DatasetSplit::Train,1=>DatasetSplit::Validation,2=>DatasetSplit::Test,_=>return Err(io::Error::other("Invalid split tag"))};
        let mut size=[0;4];input.read_exact(&mut size)?;
        let n=u32::from_le_bytes(size) as usize;
        if n<2 || n>max_tokens{return Err(io::Error::other("Token budget exceeded"));}
        let bytes=n.checked_mul(4).and_then(|x|x.checked_add(5)).ok_or_else(||io::Error::other("Record overflow"))?;
        let mut record=Vec::new();record.try_reserve_exact(bytes).map_err(io::Error::other)?;
        record.push(tag[0]);record.extend_from_slice(&size);record.resize(bytes,0);
        input.read_exact(&mut record[5..])?;input.read_exact(&mut digest)?;
        if digest!=crate::training::checkpoint::sha256(&record){return Err(io::Error::other("Token record integrity mismatch"));}
        let mut ids=Vec::new();ids.try_reserve_exact(n).map_err(io::Error::other)?;
        for chunk in record[5..].chunks_exact(4){let id=u32::from_le_bytes(chunk.try_into().unwrap()) as usize;if id>=tok.vocab_size(){return Err(io::Error::other("Invalid token ID"));}ids.push(id);}
        if ids[0]!=crate::tokenizer::BOS || ids[n-1]!=crate::tokenizer::EOS || ids[1..n-1].iter().any(|&id|(256..263).contains(&id)){return Err(io::Error::other("Invalid document boundaries"));}
        emit(split,&ids)?;
        match split{DatasetSplit::Train=>stats.train+=1,DatasetSplit::Validation=>stats.validation+=1,DatasetSplit::Test=>stats.test+=1}
    }
}
#[cfg(test)]
mod token_dataset_tests{
    use super::*;
    #[test] fn roundtrip_and_truncation(){
        let root=std::env::temp_dir().join(format!("jarvis-tokens-{}-{}",std::process::id(),std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_nanos()));
        let mut c=DiskCorpus::open(&root.join("docs"),1024,10).unwrap();
        let meta=root.join("meta");
        import_text(&mut c,&meta,"Наука".as_bytes(),Provenance{source:"local:test".into(),author:"Author".into(),license:"CC0-1.0".into(),language:"ru".into(),discipline:"science".into()}).unwrap();
        let tok=crate::tokenizer::ByteBpe::new(&[]).unwrap();
        let mut data=Vec::new();
        let expected=write_token_dataset(&mut data,&c,&meta,&tok,42,128).unwrap();
        assert_eq!(read_token_dataset(&data[..],&tok,128,|_,ids|{assert_eq!(tok.decode_bytes(&ids[1..ids.len()-1],128).unwrap(),"Наука".as_bytes());Ok(())}).unwrap(),expected);
        data.pop();assert!(read_token_dataset(&data[..],&tok,128,|_,_|Ok(())).is_err());
        std::fs::remove_dir_all(root).unwrap();
    }
}

#[derive(Debug,PartialEq,Eq)]
pub struct TrainingWindow {pub inputs:Vec<usize>,pub targets:Vec<Option<usize>>}
#[derive(Debug,Default,PartialEq,Eq)]
pub struct LoaderStats {pub documents:u64,pub windows:u64,pub targets:u64,pub batches:u64}
/// Sequential, split-filtered causal batches. No padding or cross-document targets.
/// Callbacks may run before the final stream marker is verified; callers must
/// discard any derived checkpoint if the loader returns an error.
pub fn load_training_batches(
    input:impl Read,tok:&crate::tokenizer::ByteBpe,split:DatasetSplit,
    max_document_tokens:usize,context:usize,batch_size:usize,max_batch_tokens:usize,
    mut emit:impl FnMut(&[TrainingWindow])->io::Result<()>
)->io::Result<LoaderStats>{
    if context==0 || batch_size==0 || context.checked_mul(batch_size).ok_or_else(||io::Error::other("Batch overflow"))?>max_batch_tokens{
        return Err(io::Error::other("Invalid batch limits"));
    }
    let mut batch=Vec::new();
    let mut stats=LoaderStats::default();
    read_token_dataset(input,tok,max_document_tokens,|kind,ids|{
        if kind!=split{return Ok(());}
        stats.documents+=1;
        for start in (0..ids.len()-1).step_by(context){
            let end=start.saturating_add(context).min(ids.len()-1);
            batch.push(TrainingWindow{inputs:ids[start..end].to_vec(),targets:ids[start+1..=end].iter().copied().map(Some).collect()});
            stats.windows+=1;stats.targets+=(end-start) as u64;
            if batch.len()==batch_size{emit(&batch)?;stats.batches+=1;batch.clear();}
        }
        Ok(())
    })?;
    if !batch.is_empty(){emit(&batch)?;stats.batches+=1;}
    if stats.targets==0{return Err(io::Error::other("Selected split is empty"));}
    Ok(stats)
}
#[cfg(test)]
mod loader_tests{
    use super::*;
    #[test] fn causal_windows_and_split_filter(){
        let tok=crate::tokenizer::ByteBpe::new(&[]).unwrap();
        let mut data=TOKEN_MAGIC.to_vec();
        data.extend_from_slice(&crate::training::checkpoint::sha256(&tok.to_artifact(64*1024*1024).unwrap()));
        for (tag,ids) in [(0u8,vec![256u32,1,2,3,257]),(1,vec![256,9,257]),(0,vec![256,4,257]) ]{
            let mut r=vec![tag];r.extend_from_slice(&(ids.len() as u32).to_le_bytes());
            for id in ids{r.extend_from_slice(&id.to_le_bytes());}
            data.extend_from_slice(&r);data.extend_from_slice(&crate::training::checkpoint::sha256(&r));
        }
        data.push(255);
        let mut windows=Vec::new();
        let stats=load_training_batches(&data[..],&tok,DatasetSplit::Train,128,2,2,4,|b|{
            windows.extend(b.iter().map(|w|(w.inputs.clone(),w.targets.clone())));Ok(())
        }).unwrap();
        assert_eq!(stats,LoaderStats{documents:2,windows:3,targets:6,batches:2});
        assert_eq!(windows,vec![(vec![256,1],vec![Some(1),Some(2)]),(vec![2,3],vec![Some(3),Some(257)]),(vec![256,4],vec![Some(4),Some(257)])]);
        assert!(load_training_batches(&data[..],&tok,DatasetSplit::Test,128,2,2,4,|_|Ok(())).is_err());
        assert!(load_training_batches(&data[..],&tok,DatasetSplit::Train,128,2,2,3,|_|Ok(())).is_err());
    }
}

/// Reviewed source registry. Unknown sources and incomplete reviews fail closed.
pub struct SourceRegistry {
    approved:BTreeSet<String>,
}
impl SourceRegistry {
    pub fn from_tsv(text:&str)->io::Result<Self>{
        if text.len()>1024*1024{return Err(io::Error::other("Registry budget exceeded"));}
        let mut lines=text.lines();
        if lines.next()!=Some("id\turl\tlanguage_hint\tdiscipline_hint\tlicense_status\treview_status\tadmission"){
            return Err(io::Error::other("Invalid registry header"));
        }
        let mut ids=BTreeSet::new();
        let mut urls=BTreeSet::new();
        let mut approved=BTreeSet::new();
        for line in lines{
            let f:Vec<_>=line.split('\t').collect();
            if f.len()!=7 || f.iter().any(|v|v.is_empty() || v.trim()!=*v)
                || !f[1].starts_with("https://") || !ids.insert(f[0]) || !urls.insert(f[1]){
                return Err(io::Error::other("Invalid or duplicate source"));
            }
            match f[6]{
                "DENY"=>{},
                "ALLOW" if f[4]=="VERIFIED" && f[5]=="APPROVED"=>{approved.insert(f[1].to_owned());},
                _=>return Err(io::Error::other("Invalid admission state")),
            }
        }
        Ok(Self{approved})
    }
    pub fn allows(&self,source:&str)->bool{self.approved.contains(source)}
}
/// Reviewed external imports use exact registered provenance URLs.
pub fn import_reviewed_batch(
    corpus:&mut DiskCorpus,metadata_root:&std::path::Path,
    entries:impl IntoIterator<Item=(std::path::PathBuf,Provenance)>,
    max_entries:usize,registry:&SourceRegistry,
    mut quality:impl FnMut(&str)->io::Result<()>,
    report:impl FnMut(&std::path::Path,&str)->io::Result<()>
)->io::Result<ImportStats>{
    import_batch_checked(corpus,metadata_root,entries,max_entries,|p,text|{
        if !registry.allows(&p.source){return Err(io::Error::other("Source not approved"));}
        quality(text)
    },report)
}
#[cfg(test)]
mod registry_tests{
    use super::*;
    #[test] fn reviewed_import_end_to_end(){
        let root=std::env::temp_dir().join(format!("jarvis-reviewed-{}-{}",std::process::id(),std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_nanos()));
        let mut corpus=DiskCorpus::open(&root.join("docs"),1024,10).unwrap();
        let meta=root.join("meta");
        let registry=SourceRegistry::from_tsv("id\turl\tlanguage_hint\tdiscipline_hint\tlicense_status\treview_status\tadmission\ntest\thttps://example.org/\tru\tscience\tVERIFIED\tAPPROVED\tALLOW\n").unwrap();
        let p=Provenance{source:"https://example.org/".into(),author:"Test".into(),license:"CC0-1.0".into(),language:"ru".into(),discipline:"science".into()};
        let path=root.join("input.txt");
        std::fs::write(&path,"Наука изучает мир").unwrap();
        let mut denied=p.clone();denied.source="https://unknown.example/".into();
        assert!(import_reviewed_batch(&mut corpus,&meta,[(path.clone(),denied)],1,&registry,|_|Ok(()),|_,_|Ok(())).is_err());
        assert_eq!(corpus.len().unwrap(),0);
        assert!(!meta.exists());
        assert!(import_reviewed_batch(&mut corpus,&meta,[(path.clone(),p.clone())],1,&registry,|_|Err(io::Error::other("Quality rejected")),|_,_|Ok(())).is_err());
        assert_eq!(corpus.len().unwrap(),0);
        let stats=import_reviewed_batch(&mut corpus,&meta,[(path,p)],1,&registry,|text|{assert_eq!(text,"Наука изучает мир");Ok(())},|_,_|Ok(())).unwrap();
        assert_eq!(stats.accepted,1);
        assert_eq!(audit_library(&corpus,&meta).unwrap(),1);
        std::fs::remove_dir_all(root).unwrap();
    }
    #[test] fn registry_default_deny(){
        let registry=SourceRegistry::from_tsv(include_str!("../corpora/SOURCE_REGISTRY.tsv")).unwrap();
        assert!(!registry.allows("https://rus-imperia.ru/"));
        assert!(!registry.allows("https://unknown.example/"));
        let header="id\turl\tlanguage_hint\tdiscipline_hint\tlicense_status\treview_status\tadmission\n";
        let row="test\thttps://example.org/\tru\tscience\tVERIFIED\tAPPROVED\tALLOW\n";
        let registry=SourceRegistry::from_tsv(&format!("{header}{row}")).unwrap();
        assert!(registry.allows("https://example.org/"));
        assert!(!registry.allows("https://example.org/other"));
        assert!(SourceRegistry::from_tsv(&format!("{header}{row}{row}")).is_err());
        assert!(SourceRegistry::from_tsv(&format!("{header}{}",row.replace("VERIFIED","UNVERIFIED"))).is_err());
    }
}

/// Bounded staging of authorized local UTF-8 originals, before normalization.
pub struct StagedText {
    pub text:String,
    pub original_sha256:[u8;32],
    pub original_bytes:usize,
}
pub fn stage_local_text(path:&std::path::Path,max_bytes:usize)->io::Result<StagedText>{
    if max_bytes==0 || max_bytes>16*1024*1024{return Err(io::Error::other("Invalid staging budget"));}
    if !std::fs::symlink_metadata(path)?.is_file(){return Err(io::Error::other("Not a regular source file"));}
    let mut bytes=Vec::new();
    std::fs::File::open(path)?.take(max_bytes as u64+1).read_to_end(&mut bytes)?;
    if bytes.len()>max_bytes{return Err(io::Error::other("Staging budget exceeded"));}
    let original_sha256=crate::training::checkpoint::sha256(&bytes);
    let original_bytes=bytes.len();
    let text=String::from_utf8(bytes).map_err(io::Error::other)?;
    Ok(StagedText{text,original_sha256,original_bytes})
}
#[cfg(test)]
mod staging_tests{
    use super::*;
    #[test]fn local_staging_preserves_original(){
        let path=std::env::temp_dir().join(format!("jarvis-stage-{}-{}",std::process::id(),std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_nanos()));
        let raw="\u{feff}Наука\r\n";
        std::fs::write(&path,raw).unwrap();
        let staged=stage_local_text(&path,1024).unwrap();
        assert_eq!(staged.text,raw);
        assert_eq!(staged.original_bytes,raw.len());
        assert_eq!(staged.original_sha256,crate::training::checkpoint::sha256(raw.as_bytes()));
        assert!(stage_local_text(&path,1).is_err());
        std::fs::write(&path,[0xff]).unwrap();
        assert!(stage_local_text(&path,1024).is_err());
        std::fs::remove_file(path).unwrap();
    }
}

/// Original-document identity, distinct from normalized training provenance.
pub struct AcquisitionManifest {
    pub source:Provenance,
    pub document_url:String,
    pub retrieved_unix_seconds:u64,
    pub original_bytes:usize,
    pub original_sha256:[u8;32],
}
impl AcquisitionManifest {
    pub fn new(registry:&SourceRegistry,source:Provenance,document_url:String,retrieved_unix_seconds:u64,staged:&StagedText)->io::Result<Self>{
        if !registry.allows(&source.source) || !document_url.starts_with("https://")
            || document_url.len()>4096 || document_url.chars().any(|c|c.is_control()||c.is_whitespace())
            || retrieved_unix_seconds==0 || staged.original_bytes==0 {
            return Err(io::Error::other("Invalid acquisition provenance"));
        }
        let source=DocumentManifest::new(&staged.text,source)?.provenance;
        if staged.original_bytes!=staged.text.len() || staged.original_sha256!=crate::training::checkpoint::sha256(staged.text.as_bytes()){
            return Err(io::Error::other("Staged original integrity mismatch"));
        }
        Ok(Self{source,document_url,retrieved_unix_seconds,original_bytes:staged.original_bytes,original_sha256:staged.original_sha256})
    }
    pub fn verify_original(&self,bytes:&[u8])->bool{
        bytes.len()==self.original_bytes && crate::training::checkpoint::sha256(bytes)==self.original_sha256
    }
}
#[cfg(test)]
mod acquisition_manifest_tests{
    use super::*;
    #[test]fn acquisition_identity(){
        let registry=SourceRegistry::from_tsv("id\turl\tlanguage_hint\tdiscipline_hint\tlicense_status\treview_status\tadmission\ntest\thttps://example.org/\tru\tscience\tVERIFIED\tAPPROVED\tALLOW\n").unwrap();
        let p=Provenance{source:"https://example.org/".into(),author:"Test".into(),license:"CC0-1.0".into(),language:"ru".into(),discipline:"science".into()};
        let raw="Наука\r\n";
        let staged=StagedText{text:raw.into(),original_bytes:raw.len(),original_sha256:crate::training::checkpoint::sha256(raw.as_bytes())};
        let m=AcquisitionManifest::new(&registry,p.clone(),"https://example.org/book".into(),1,&staged).unwrap();
        assert!(m.verify_original(raw.as_bytes()));
        assert!(!m.verify_original("Наука\n".as_bytes()));
        let root=std::env::temp_dir().join(format!("jarvis-original-{}-{}",std::process::id(),std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_nanos()));
        let path=store_acquisition_original(&root,&m,raw.as_bytes()).unwrap();
        assert_eq!(std::fs::read(&path).unwrap(),raw.as_bytes());
        let metadata=store_acquisition_metadata(&root,&m,raw.as_bytes()).unwrap();
        assert_eq!(std::fs::read_to_string(&metadata).unwrap(),m.to_tsv().unwrap());
        assert_eq!(audit_acquisition_record(&metadata,&root).unwrap().to_tsv().unwrap(),m.to_tsv().unwrap());
        let originals_dir=root.join("originals");
        let metadata_dir=root.join("metadata");
        store_acquisition_original(&originals_dir,&m,raw.as_bytes()).unwrap();
        let published=commit_acquisition(&metadata_dir,&originals_dir,&m,raw.as_bytes()).unwrap();
        assert_eq!(commit_acquisition(&metadata_dir,&originals_dir,&m,raw.as_bytes()).unwrap(),published);
        assert!(commit_acquisition(&metadata_dir,&originals_dir,&m,b"wrong").is_err());
        assert!(commit_acquisition(&originals_dir,&originals_dir,&m,raw.as_bytes()).is_err());
        assert_eq!(audit_acquisition_library(&metadata_dir,&originals_dir,10).unwrap(),AcquisitionAudit{records:1,originals:1});
        let mut corpus=DiskCorpus::open(&root.join("training-docs"),1024,10).unwrap();
        let corpus_meta=root.join("training-meta");
        assert!(matches!(import_acquisition_record(&mut corpus,&corpus_meta,&published,&originals_dir,&registry,|_|Ok(())).unwrap(),Admission::Accepted(_)));
        assert!(matches!(import_acquisition_record(&mut corpus,&corpus_meta,&published,&originals_dir,&registry,|_|Ok(())).unwrap(),Admission::Duplicate));
        assert_eq!(audit_library(&corpus,&corpus_meta).unwrap(),1);
        let lineage=acquisition_lineage(&published,&originals_dir,1024).unwrap();
        assert_eq!(lineage,acquisition_lineage(&published,&originals_dir,1024).unwrap());
        assert_eq!(lineage.split('\t').count(),5);
        let lineage_root=root.join("lineage");
        assert!(matches!(import_acquisition_with_lineage(&mut corpus,&corpus_meta,&lineage_root,&published,&originals_dir,&registry,|_|Ok(())).unwrap(),Admission::Duplicate));
        assert_eq!(std::fs::read_dir(&lineage_root).unwrap().count(),1);
        let lineage_path=store_acquisition_lineage(&lineage_root,&published,&originals_dir,1024).unwrap();
        assert_eq!(std::fs::read_to_string(&lineage_path).unwrap(),lineage);
        assert!(verify_acquisition_lineage(&corpus,&corpus_meta,&lineage_path,&published,&originals_dir).unwrap());
        assert_eq!(store_acquisition_lineage(&lineage_root,&published,&originals_dir,1024).unwrap(),lineage_path);
        std::fs::write(&lineage_path,b"corrupt").unwrap();
        assert!(verify_acquisition_lineage(&corpus,&corpus_meta,&lineage_path,&published,&originals_dir).is_err());
        assert!(store_acquisition_lineage(&lineage_root,&published,&originals_dir,1024).is_err());
        assert!(acquisition_lineage(&published,&originals_dir,1).is_err());
        assert!(audit_acquisition_library(&metadata_dir,&originals_dir,0).is_err());
        std::fs::write(originals_dir.join("orphan.original"),b"orphan").unwrap();
        assert!(audit_acquisition_library(&metadata_dir,&originals_dir,10).is_err());
        let plan=plan_acquisition_recovery(&metadata_dir,&originals_dir,10).unwrap();
        assert!(plan.invalid_metadata.is_empty());
        assert_eq!(plan.unreferenced_originals,vec![originals_dir.join("orphan.original")]);
        assert!(originals_dir.join("orphan.original").exists());
        std::fs::write(metadata_dir.join("broken.tsv"),b"broken").unwrap();
        let plan=plan_acquisition_recovery(&metadata_dir,&originals_dir,10).unwrap();
        assert_eq!(plan.invalid_metadata,vec![metadata_dir.join("broken.tsv")]);
        assert!(metadata_dir.join("broken.tsv").exists());
        assert!(AcquisitionManifest::from_tsv("invalid").is_err());
        assert_eq!(store_acquisition_metadata(&root,&m,raw.as_bytes()).unwrap(),metadata);
        assert!(store_acquisition_metadata(&root,&m,b"wrong").is_err());
        std::fs::write(&metadata,b"corrupt").unwrap();
        assert!(audit_acquisition_record(&metadata,&root).is_err());
        assert!(store_acquisition_metadata(&root,&m,raw.as_bytes()).is_err());
        assert_eq!(store_acquisition_original(&root,&m,raw.as_bytes()).unwrap(),path);
        assert!(store_acquisition_original(&root,&m,b"wrong").is_err());
        std::fs::write(&path,b"corrupt").unwrap();
        assert!(store_acquisition_original(&root,&m,raw.as_bytes()).is_err());
        std::fs::remove_dir_all(root).unwrap();
        assert!(AcquisitionManifest::new(&registry,p,"http://example.org/book".into(),1,&staged).is_err());
    }
}

/// Store verified original bytes by content digest. Single writer required.
pub fn store_acquisition_original(root:&std::path::Path,manifest:&AcquisitionManifest,bytes:&[u8])->io::Result<std::path::PathBuf>{
    if !manifest.verify_original(bytes){return Err(io::Error::other("Original integrity mismatch"));}
    std::fs::create_dir_all(root)?;
    if !std::fs::symlink_metadata(root)?.is_dir(){return Err(io::Error::other("Invalid originals directory"));}
    let hash=manifest.original_sha256.iter().map(|b|format!("{b:02x}")).collect::<String>();
    let path=root.join(format!("{hash}.original"));
    publish_acquisition_file(&path,bytes)?;
    Ok(path)
}

impl AcquisitionManifest {
    /// Versioned metadata record; original and metadata identities are separate.
    pub fn to_tsv(&self)->io::Result<String>{
        let p=&self.source;
        for field in [&p.source,&p.author,&p.license,&p.language,&p.discipline,&self.document_url]{
            if field.trim().is_empty() || field.len()>4096 || field.chars().any(char::is_control){
                return Err(io::Error::other("Invalid acquisition metadata"));
            }
        }
        let hash=self.original_sha256.iter().map(|b|format!("{b:02x}")).collect::<String>();
        Ok(format!("JRVACQ1\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}",self.original_bytes,hash,self.retrieved_unix_seconds,p.source,p.author,p.license,p.language,p.discipline,self.document_url))
    }
}
/// Persist a provenance record after verifying its original. Distinct sources
/// for identical original bytes retain distinct metadata records.
pub fn store_acquisition_metadata(root:&std::path::Path,manifest:&AcquisitionManifest,original:&[u8])->io::Result<std::path::PathBuf>{
    if !manifest.verify_original(original){return Err(io::Error::other("Original integrity mismatch"));}
    let record=manifest.to_tsv()?;
    let hash=crate::training::checkpoint::sha256(record.as_bytes()).iter().map(|b|format!("{b:02x}")).collect::<String>();
    std::fs::create_dir_all(root)?;
    if !std::fs::symlink_metadata(root)?.is_dir(){return Err(io::Error::other("Invalid acquisition metadata directory"));}
    let path=root.join(format!("{hash}.acq.tsv"));
    publish_acquisition_file(&path,record.as_bytes())?;
    Ok(path)
}

impl AcquisitionManifest {
    pub fn from_tsv(record:&str)->io::Result<Self>{
        if record.len()>32768{return Err(io::Error::other("Acquisition record too large"));}
        let f:Vec<_>=record.split('\t').collect();
        if f.len()!=10 || f[0]!="JRVACQ1" || f[2].len()!=64 || !f[2].bytes().all(|b|b.is_ascii_hexdigit()){
            return Err(io::Error::other("Invalid acquisition record"));
        }
        let original_bytes=f[1].parse::<usize>().map_err(io::Error::other)?;
        let retrieved_unix_seconds=f[3].parse::<u64>().map_err(io::Error::other)?;
        if original_bytes==0 || original_bytes>16*1024*1024 || retrieved_unix_seconds==0 || !f[9].starts_with("https://") || f[9].chars().any(char::is_whitespace){
            return Err(io::Error::other("Invalid acquisition identity"));
        }
        let mut original_sha256=[0u8;32];
        for (i,b) in original_sha256.iter_mut().enumerate(){*b=u8::from_str_radix(&f[2][2*i..2*i+2],16).map_err(io::Error::other)?;}
        let m=Self{source:Provenance{source:f[4].into(),author:f[5].into(),license:f[6].into(),language:f[7].into(),discipline:f[8].into()},document_url:f[9].into(),retrieved_unix_seconds,original_bytes,original_sha256};
        if m.to_tsv()?!=record{return Err(io::Error::other("Noncanonical acquisition record"));}
        Ok(m)
    }
}
/// Audit a stored metadata record and its corresponding original.
pub fn audit_acquisition_record(metadata:&std::path::Path,originals:&std::path::Path)->io::Result<AcquisitionManifest>{
    if !std::fs::symlink_metadata(metadata)?.is_file(){return Err(io::Error::other("Invalid metadata file"));}
    let mut record=String::new();
    std::fs::File::open(metadata)?.take(32769).read_to_string(&mut record)?;
    let m=AcquisitionManifest::from_tsv(&record)?;
    let hash=crate::training::checkpoint::sha256(record.as_bytes()).iter().map(|b|format!("{b:02x}")).collect::<String>();
    if metadata.file_name().and_then(|n|n.to_str())!=Some(format!("{hash}.acq.tsv").as_str()){return Err(io::Error::other("Metadata digest mismatch"));}
    let hash=m.original_sha256.iter().map(|b|format!("{b:02x}")).collect::<String>();
    let path=originals.join(format!("{hash}.original"));
    let staged=stage_local_text(&path,m.original_bytes)?;
    if !m.verify_original(staged.text.as_bytes()){return Err(io::Error::other("Original digest mismatch"));}
    Ok(m)
}

#[derive(Debug,PartialEq,Eq)]
pub struct AcquisitionAudit {pub records:usize,pub originals:usize}
/// Strict offline audit. Run with no concurrent writers.
pub fn audit_acquisition_library(metadata:&std::path::Path,originals:&std::path::Path,max_entries:usize)->io::Result<AcquisitionAudit>{
    use std::collections::BTreeSet;
    if max_entries==0{return Err(io::Error::other("Invalid audit budget"));}
    for root in [metadata,originals]{
        if !std::fs::symlink_metadata(root)?.is_dir(){return Err(io::Error::other("Invalid acquisition directory"));}
    }
    if std::fs::canonicalize(metadata)?==std::fs::canonicalize(originals)?{return Err(io::Error::other("Acquisition directories must be separate"));}
    let mut referenced=BTreeSet::new();
    let mut records=0usize;
    for entry in std::fs::read_dir(metadata)?{
        if records>=max_entries{return Err(io::Error::other("Metadata audit budget exceeded"));}
        let m=audit_acquisition_record(&entry?.path(),originals)?;
        let hash=m.original_sha256.iter().map(|b|format!("{b:02x}")).collect::<String>();
        referenced.insert(format!("{hash}.original"));
        records+=1;
    }
    let mut count=0usize;
    for entry in std::fs::read_dir(originals)?{
        if count>=max_entries{return Err(io::Error::other("Original audit budget exceeded"));}
        let entry=entry?;
        let name=entry.file_name();
        if !entry.file_type()?.is_file() || !name.to_str().is_some_and(|n|referenced.remove(n)){
            return Err(io::Error::other("Unexpected or orphaned original"));
        }
        count+=1;
    }
    if !referenced.is_empty(){return Err(io::Error::other("Missing originals"));}
    Ok(AcquisitionAudit{records,originals:count})
}

#[derive(Debug,PartialEq,Eq)]
pub struct AcquisitionRecoveryPlan {
    pub invalid_metadata:Vec<std::path::PathBuf>,
    pub unreferenced_originals:Vec<std::path::PathBuf>,
}
/// Non-destructive recovery inspection. Never deletes or invents provenance.
/// Run offline; an operator must review the resulting plan.
pub fn plan_acquisition_recovery(metadata:&std::path::Path,originals:&std::path::Path,max_entries:usize)->io::Result<AcquisitionRecoveryPlan>{
    use std::collections::BTreeSet;
    if max_entries==0{return Err(io::Error::other("Invalid recovery budget"));}
    for root in [metadata,originals]{
        if !std::fs::symlink_metadata(root)?.is_dir(){return Err(io::Error::other("Invalid acquisition directory"));}
    }
    if std::fs::canonicalize(metadata)?==std::fs::canonicalize(originals)?{return Err(io::Error::other("Acquisition directories must be separate"));}
    let mut referenced=BTreeSet::new();
    let mut plan=AcquisitionRecoveryPlan{invalid_metadata:Vec::new(),unreferenced_originals:Vec::new()};
    for (i,entry) in std::fs::read_dir(metadata)?.enumerate(){
        if i>=max_entries{return Err(io::Error::other("Recovery budget exceeded"));}
        let path=entry?.path();
        match audit_acquisition_record(&path,originals){
            Ok(m)=>{
                let hash=m.original_sha256.iter().map(|b|format!("{b:02x}")).collect::<String>();
                referenced.insert(format!("{hash}.original"));
            }
            Err(_)=>plan.invalid_metadata.push(path),
        }
    }
    for (i,entry) in std::fs::read_dir(originals)?.enumerate(){
        if i>=max_entries{return Err(io::Error::other("Recovery budget exceeded"));}
        let entry=entry?;
        if !entry.file_type()?.is_file() || !entry.file_name().to_str().is_some_and(|n|referenced.contains(n)){
            plan.unreferenced_originals.push(entry.path());
        }
    }
    plan.invalid_metadata.sort();
    plan.unreferenced_originals.sort();
    Ok(plan)
}

/// Publish original before metadata. Retain the original on failure so a retry
/// can complete publication without destroying evidence. Single writer only.
pub fn commit_acquisition(metadata:&std::path::Path,originals:&std::path::Path,manifest:&AcquisitionManifest,bytes:&[u8])->io::Result<std::path::PathBuf>{
    if !manifest.verify_original(bytes){return Err(io::Error::other("Original integrity mismatch"));}
    let record=manifest.to_tsv()?;
    AcquisitionManifest::from_tsv(&record)?;
    for root in [metadata,originals]{
        std::fs::create_dir_all(root)?;
        if !std::fs::symlink_metadata(root)?.is_dir(){return Err(io::Error::other("Invalid acquisition directory"));}
    }
    let meta_root=std::fs::canonicalize(metadata)?;
    let original_root=std::fs::canonicalize(originals)?;
    if meta_root.starts_with(&original_root) || original_root.starts_with(&meta_root){
        return Err(io::Error::other("Acquisition directories must be disjoint"));
    }
    store_acquisition_original(originals,manifest,bytes)?;
    let path=store_acquisition_metadata(metadata,manifest,bytes)?;
    audit_acquisition_record(&path,originals)?;
    Ok(path)
}

/// Write and sync a temporary file before publishing its immutable name.
/// Hard links provide no-replace publication on supported filesystems.
fn publish_acquisition_file(path:&std::path::Path,bytes:&[u8])->io::Result<()>{
    use std::io::Write;
    fn verify(path:&std::path::Path,bytes:&[u8])->io::Result<()>{
        if !std::fs::symlink_metadata(path)?.is_file(){return Err(io::Error::other("Invalid acquisition file"));}
        let mut existing=Vec::new();
        std::fs::File::open(path)?.take(bytes.len() as u64+1).read_to_end(&mut existing)?;
        if existing!=bytes{return Err(io::Error::other("Stored acquisition integrity mismatch"));}
        Ok(())
    }
    match std::fs::symlink_metadata(path){
        Ok(_)=>return verify(path,bytes),
        Err(e) if e.kind()==io::ErrorKind::NotFound=>{},
        Err(e)=>return Err(e),
    }
    let tmp=path.with_extension(format!("pending-{}-{}",std::process::id(),std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map_err(io::Error::other)?.as_nanos()));
    let mut file=std::fs::OpenOptions::new().write(true).create_new(true).open(&tmp)?;
    let result=file.write_all(bytes).and_then(|_|file.sync_all());
    drop(file);
    let result=result.and_then(|_|match std::fs::hard_link(&tmp,path){
        Ok(())=>Ok(()),
        Err(e) if e.kind()==io::ErrorKind::AlreadyExists=>verify(path,bytes),
        Err(e)=>Err(e),
    });
    let cleanup=std::fs::remove_file(&tmp);
    result?;
    cleanup?;
    #[cfg(unix)]
    std::fs::File::open(path.parent().ok_or_else(||io::Error::other("Missing parent"))?)?.sync_all()?;
    Ok(())
}

/// Import one verified acquisition into the existing normalized training corpus.
/// The acquisition record remains immutable and retains full original provenance.
pub fn import_acquisition_record(corpus:&mut DiskCorpus,corpus_metadata:&std::path::Path,record:&std::path::Path,originals:&std::path::Path,registry:&SourceRegistry,quality:impl FnOnce(&str)->io::Result<()>)->io::Result<Admission>{
    let m=audit_acquisition_record(record,originals)?;
    if !registry.allows(&m.source.source){return Err(io::Error::other("Source not approved"));}
    let hash=m.original_sha256.iter().map(|b|format!("{b:02x}")).collect::<String>();
    let staged=stage_local_text(&originals.join(format!("{hash}.original")),m.original_bytes)?;
    if !m.verify_original(staged.text.as_bytes()){return Err(io::Error::other("Original changed during import"));}
    import_text_checked(corpus,corpus_metadata,staged.text.as_bytes(),m.source,quality)
}

/// Deterministic link from an acquisition record to its normalized document.
/// This is a lineage proof, not an assertion that the document was trained on.
pub fn acquisition_lineage(record:&std::path::Path,originals:&std::path::Path,max_document_bytes:usize)->io::Result<String>{
    let m=audit_acquisition_record(record,originals)?;
    let hash=m.original_sha256.iter().map(|b|format!("{b:02x}")).collect::<String>();
    let staged=stage_local_text(&originals.join(format!("{hash}.original")),m.original_bytes)?;
    if !m.verify_original(staged.text.as_bytes()){return Err(io::Error::other("Original changed during lineage verification"));}
    let mut normalizer=CorpusIndex::new(usize::MAX,1);
    let normalized=match normalizer.ingest(staged.text.as_bytes(),max_document_bytes)?{
        Admission::Accepted(text)=>text,
        _=>return Err(io::Error::other("No normalized document")),
    };
    let digest=crate::training::checkpoint::sha256(normalized.as_bytes()).iter().map(|b|format!("{b:02x}")).collect::<String>();
    let record_digest=crate::training::checkpoint::sha256(m.to_tsv()?.as_bytes()).iter().map(|b|format!("{b:02x}")).collect::<String>();
    Ok(format!("JRVLINEAGE1\t{record_digest}\t{hash}\t{digest}\t{}",normalized.len()))
}

/// Persist the reproducible lineage proof without replacing existing evidence.
pub fn store_acquisition_lineage(root:&std::path::Path,record:&std::path::Path,originals:&std::path::Path,max_document_bytes:usize)->io::Result<std::path::PathBuf>{
    let lineage=acquisition_lineage(record,originals,max_document_bytes)?;
    std::fs::create_dir_all(root)?;
    if !std::fs::symlink_metadata(root)?.is_dir(){return Err(io::Error::other("Invalid lineage directory"));}
    let hash=crate::training::checkpoint::sha256(lineage.as_bytes()).iter().map(|b|format!("{b:02x}")).collect::<String>();
    let path=root.join(format!("{hash}.lineage.tsv"));
    publish_acquisition_file(&path,lineage.as_bytes())?;
    Ok(path)
}

/// Register source lineage before importing into the training corpus.
/// A lineage record alone does not certify corpus membership.
pub fn import_acquisition_with_lineage(corpus:&mut DiskCorpus,corpus_metadata:&std::path::Path,lineage_root:&std::path::Path,record:&std::path::Path,originals:&std::path::Path,registry:&SourceRegistry,quality:impl FnOnce(&str)->io::Result<()>)->io::Result<Admission>{
    let m=audit_acquisition_record(record,originals)?;
    if !registry.allows(&m.source.source){return Err(io::Error::other("Source not approved"));}
    store_acquisition_lineage(lineage_root,record,originals,corpus.max_document_bytes)?;
    import_acquisition_record(corpus,corpus_metadata,record,originals,registry,quality)
}

/// Verify a stored lineage proof against its original and exact corpus content.
/// Case-insensitive deduplication can yield false membership for a variant;
/// only exact normalized bytes are accepted here.
pub fn verify_acquisition_lineage(corpus:&DiskCorpus,corpus_metadata:&std::path::Path,lineage_path:&std::path::Path,record:&std::path::Path,originals:&std::path::Path)->io::Result<bool>{
    let expected=acquisition_lineage(record,originals,corpus.max_document_bytes)?;
    let hash=crate::training::checkpoint::sha256(expected.as_bytes()).iter().map(|b|format!("{b:02x}")).collect::<String>();
    if lineage_path.file_name().and_then(|n|n.to_str())!=Some(format!("{hash}.lineage.tsv").as_str()) || !std::fs::symlink_metadata(lineage_path)?.is_file(){
        return Err(io::Error::other("Invalid lineage identity"));
    }
    let mut stored=Vec::new();
    std::fs::File::open(lineage_path)?.take(expected.len() as u64+1).read_to_end(&mut stored)?;
    if stored!=expected.as_bytes(){return Err(io::Error::other("Lineage integrity mismatch"));}
    audit_library(corpus,corpus_metadata)?;
    let digest=expected.split('\t').nth(3).ok_or_else(||io::Error::other("Missing lineage digest"))?;
    let mut found=false;
    corpus.visit(|text|{
        let hash=crate::training::checkpoint::sha256(text.as_bytes()).iter().map(|b|format!("{b:02x}")).collect::<String>();
        if hash==digest{found=true;}
        Ok(())
    })?;
    Ok(found)
}


/// Assistant-only next-token supervision using exactly the generation role
/// template. Each answer byte/token and assistant EOS is supervised once;
/// system/user content and role markers are context, never targets.
pub fn visit_dialogue_windows(
    tok:&crate::tokenizer::ByteBpe,
    system:&str,
    turns:&[crate::generation::Turn<'_>],
    max_document_tokens:usize,
    context:usize,
    mut emit:impl FnMut(TrainingWindow)->Result<(),crate::Error>,
)->Result<usize,crate::Error>{
    use crate::{Error,tokenizer::{BOS,EOS,SYSTEM,USER,ASSISTANT}};
    if turns.is_empty() || context==0 || max_document_tokens<7 ||
        turns.iter().any(|t|t.user.trim().is_empty() || t.assistant.trim().is_empty()){
        return Err(Error::Shape);
    }
    let mut ids=Vec::new();
    let mut supervised=Vec::new();
    fn push(ids:&mut Vec<usize>,mask:&mut Vec<bool>,token:usize,learn:bool,limit:usize)->Result<(),Error>{
        if ids.len()>=limit{return Err(Error::Budget);}
        ids.try_reserve(1).map_err(|_|Error::Budget)?;
        mask.try_reserve(1).map_err(|_|Error::Budget)?;
        ids.push(token);mask.push(learn);Ok(())
    }
    push(&mut ids,&mut supervised,BOS,false,max_document_tokens)?;
    let mut message=|role,text:&str,learn|->Result<(),Error>{
        push(&mut ids,&mut supervised,role,false,max_document_tokens)?;
        let remaining=max_document_tokens.checked_sub(ids.len()).ok_or(Error::Budget)?;
        for id in tok.encode(text,remaining)?{
            push(&mut ids,&mut supervised,id,learn,max_document_tokens)?;
        }
        push(&mut ids,&mut supervised,EOS,learn,max_document_tokens)
    };
    message(SYSTEM,system,false)?;
    for turn in turns{
        message(USER,turn.user,false)?;
        message(ASSISTANT,turn.assistant,true)?;
    }
    // Sliding causal windows. For later windows reserve up to half of the
    // context for preceding tokens, masking already-consumed target positions.
    let mut first=1usize;
    let mut count=0usize;
    while first<ids.len(){
        let start=(first-1).saturating_sub(context/2);
        let end=start.saturating_add(context).min(ids.len()-1);
        let mut targets=Vec::new();
        targets.try_reserve_exact(end-start).map_err(|_|Error::Budget)?;
        for pos in start+1..=end{
            targets.push(if pos>=first && supervised[pos]{Some(ids[pos])}else{None});
        }
        if targets.iter().any(Option::is_some){
            emit(TrainingWindow{inputs:ids[start..end].to_vec(),targets})?;
            count+=1;
        }
        first=end+1;
    }
    Ok(count)
}

#[cfg(test)]
mod dialogue_window_tests{
    use super::*;
    use crate::{generation::{Turn,dialogue_prompt},tokenizer::{ByteBpe,BOS,EOS,SYSTEM,USER,ASSISTANT},Error};
    #[test] fn prompt_layout_and_assistant_mask(){
        let tok=ByteBpe::new(&[]).unwrap();
        let turns=[Turn{user:"Я",assistant:"Да"},Turn{user:"?",assistant:"!"}];
        let mut wins=Vec::new();
        visit_dialogue_windows(&tok,"S",&turns,100,100,|w|{wins.push(w);Ok(())}).unwrap();
        assert_eq!(wins.len(),1);
        let w=&wins[0];
        let prompt=dialogue_prompt(&tok,"S",&turns[..1],"?",100).unwrap();
        assert_eq!(&w.inputs[..prompt.len()],&prompt);
        assert_eq!(&w.inputs[..4],&[BOS,SYSTEM,83,EOS]);
        assert!(w.inputs.contains(&USER));assert!(w.inputs.contains(&ASSISTANT));
        let got:Vec<_>=w.targets.iter().flatten().copied().collect();
        let mut expected=tok.encode("Да",100).unwrap();
        expected.extend([EOS,b'!' as usize,EOS]);
        assert_eq!(got,expected);
    }
    #[test] fn every_answer_target_once_across_context_sizes(){
        let tok=ByteBpe::new(&[]).unwrap();
        let turns=[Turn{user:"Длинный вопрос",assistant:"Ответ"},Turn{user:"x",assistant:"abc"}];
        let mut expected=tok.encode("Ответ",100).unwrap();
        expected.push(EOS);expected.extend(tok.encode("abc",100).unwrap());expected.push(EOS);
        for context in 1..=32{
            let mut got=Vec::new();
            visit_dialogue_windows(&tok,"",&turns,200,context,|w|{
                assert!(!w.inputs.is_empty() && w.inputs.len()<=context);
                assert_eq!(w.inputs.len(),w.targets.len());
                got.extend(w.targets.into_iter().flatten());Ok(())
            }).unwrap();
            assert_eq!(got,expected,"context={context}");
        }
    }
    #[test] fn invalid_or_over_budget_before_emission(){
        let tok=ByteBpe::new(&[]).unwrap();
        let good=[Turn{user:"question",assistant:"answer"}];
        let bad=[Turn{user:"q",assistant:" "}];
        assert_eq!(visit_dialogue_windows(&tok,"",&bad,100,8,|_|panic!("emitted")),Err(Error::Shape));
        assert_eq!(visit_dialogue_windows(&tok,"",&good,7,8,|_|panic!("emitted")),Err(Error::Budget));
        assert_eq!(visit_dialogue_windows(&tok,"",&good,100,0,|_|panic!("emitted")),Err(Error::Shape));
    }
}
