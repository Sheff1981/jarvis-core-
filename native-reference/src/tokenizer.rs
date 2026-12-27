//! Versioned byte BPE with an explicit reserved-token namespace.
//! Deterministic reference BPE training and versioned vocabulary artifacts.
use crate::Error;
use std::{cmp::Reverse, collections::{BinaryHeap, HashMap}};

pub const FORMAT_VERSION: u32 = 1;
pub const BOS: usize = 256;
pub const EOS: usize = 257;
pub const SYSTEM: usize = 258;
pub const USER: usize = 259;
pub const ASSISTANT: usize = 260;
pub const TOOL: usize = 261;
pub const PAD: usize = 262;
pub const FIRST_MERGE: usize = 263;
const MAX_INPUT_BYTES: usize = 1 << 20;
const MAX_PIECE_BYTES: usize = 4096;
const MAX_VOCAB_BYTES: usize = 16 << 20;
const MAX_VOCAB: usize = 65536;

pub fn is_special(id: usize) -> bool { (BOS..FIRST_MERGE).contains(&id) }

pub struct ByteBpe {
    pieces: Vec<Vec<u8>>,
    ranks: HashMap<(usize,usize),usize>,
}

#[derive(Clone, Copy)]
struct Node { id: usize, prev: Option<usize>, next: Option<usize>, live: bool }

impl ByteBpe {
    /// Each merge refers only to earlier ordinary tokens, never role markers.
    /// Its token ID is FIRST_MERGE + its index in the ordered merge list.
    pub fn new(merges: &[(usize,usize)]) -> Result<Self,Error> {
        let n=FIRST_MERGE.checked_add(merges.len()).ok_or(Error::Budget)?;
        if n>MAX_VOCAB { return Err(Error::Budget); }
        let mut pieces=Vec::new();
        pieces.try_reserve_exact(n).map_err(|_|Error::Budget)?;
        for b in 0..=255u8 { pieces.push(vec![b]); }
        for _ in BOS..FIRST_MERGE { pieces.push(Vec::new()); }
        let mut ranks=HashMap::new();
        ranks.try_reserve(merges.len()).map_err(|_|Error::Budget)?;
        let mut total=256usize;
        for &(a,b) in merges {
            let id=pieces.len();
            if a>=id || b>=id || is_special(a) || is_special(b) || ranks.contains_key(&(a,b)) {
                return Err(Error::Shape);
            }
            let len=pieces[a].len().checked_add(pieces[b].len()).ok_or(Error::Budget)?;
            total=total.checked_add(len).ok_or(Error::Budget)?;
            if len>MAX_PIECE_BYTES || total>MAX_VOCAB_BYTES { return Err(Error::Budget); }
            let mut piece=Vec::new();
            piece.try_reserve_exact(len).map_err(|_|Error::Budget)?;
            piece.extend_from_slice(&pieces[a]);piece.extend_from_slice(&pieces[b]);
            pieces.push(piece);
            ranks.insert((a,b),id);
        }
        Ok(Self{pieces,ranks})
    }
    pub fn vocab_size(&self)->usize { self.pieces.len() }
    /// Versioned little-endian vocabulary artifact. CRC32 detects accidental
    /// damage, not malicious tampering. Budget covers the output bytes.
    pub fn to_artifact(&self,budget:usize)->Result<Vec<u8>,Error>{
        let count=self.ranks.len();
        let size=20usize.checked_add(count.checked_mul(8).ok_or(Error::Budget)?).ok_or(Error::Budget)?;
        if size>budget{return Err(Error::Budget);}
        let mut out=Vec::new();out.try_reserve_exact(size).map_err(|_|Error::Budget)?;
        out.extend_from_slice(b"JARVBPE1");
        out.extend_from_slice(&FORMAT_VERSION.to_le_bytes());
        out.extend_from_slice(&(count as u32).to_le_bytes());
        // Write directly to the canonical rank slots; HashMap iteration order
        // does not change the serialized representation.
        out.resize(size-4,0);
        for (&(a,b),&id) in &self.ranks{
            let offset=16+8*(id-FIRST_MERGE);
            out[offset..offset+4].copy_from_slice(&(a as u32).to_le_bytes());
            out[offset+4..offset+8].copy_from_slice(&(b as u32).to_le_bytes());
        }
        let crc=crc32(&out);out.extend_from_slice(&crc.to_le_bytes());
        Ok(out)
    }

    /// Rejects unknown versions, trailing bytes, damaged checksums and invalid
    /// merges. Input bytes are borrowed; the tokenizer's existing limits apply.
    pub fn from_artifact(bytes:&[u8])->Result<Self,Error>{
        if bytes.len()<20 || &bytes[..8]!=b"JARVBPE1"{return Err(Error::Shape);}
        let read=|i:usize|u32::from_le_bytes(bytes[i..i+4].try_into().unwrap());
        if read(8)!=FORMAT_VERSION{return Err(Error::Shape);}
        let count=read(12) as usize;
        if count>MAX_VOCAB-FIRST_MERGE{return Err(Error::Budget);}
        if bytes.len()!=20+8*count || read(bytes.len()-4)!=crc32(&bytes[..bytes.len()-4]){
            return Err(Error::Shape);
        }
        let mut merges=Vec::new();merges.try_reserve_exact(count).map_err(|_|Error::Budget)?;
        for i in 0..count{merges.push((read(16+8*i) as usize,read(20+8*i) as usize));}
        Self::new(&merges)
    }


    fn enqueue(&self,nodes:&[Node],i:usize,queue:&mut BinaryHeap<Reverse<(usize,usize)>>)->Result<(),Error>{
        if nodes[i].live {
            if let Some(j)=nodes[i].next {
                if let Some(&rank)=self.ranks.get(&(nodes[i].id,nodes[j].id)){
                    queue.try_reserve(1).map_err(|_|Error::Budget)?;
                    queue.push(Reverse((rank,i)));
                }
            }
        }
        Ok(())
    }

    /// Lossless byte fallback. Input text is never interpreted as special tokens.
    /// Priority queue chooses the lowest rank, leftmost for equal ranks.
    pub fn encode(&self,text:&str,max_tokens:usize)->Result<Vec<usize>,Error>{
        let bytes=text.as_bytes();
        if bytes.len()>MAX_INPUT_BYTES{return Err(Error::Budget);}
        if bytes.is_empty(){return Ok(Vec::new());}
        let mut nodes=Vec::new();
        nodes.try_reserve_exact(bytes.len()).map_err(|_|Error::Budget)?;
        for (i,&b) in bytes.iter().enumerate(){
            nodes.push(Node{id:b as usize,prev:i.checked_sub(1),
                next:if i+1<bytes.len(){Some(i+1)}else{None},live:true});
        }
        let mut queue=BinaryHeap::new();
        for i in 0..nodes.len(){self.enqueue(&nodes,i,&mut queue)?;}
        let mut count=nodes.len();
        while let Some(Reverse((rank,i)))=queue.pop(){
            if !nodes[i].live{continue;}
            let Some(j)=nodes[i].next else{continue;};
            if self.ranks.get(&(nodes[i].id,nodes[j].id))!=Some(&rank){continue;}
            let next=nodes[j].next;
            nodes[i].id=rank;nodes[i].next=next;nodes[j].live=false;
            if let Some(k)=next{nodes[k].prev=Some(i);}
            count-=1;
            if let Some(p)=nodes[i].prev{self.enqueue(&nodes,p,&mut queue)?;}
            self.enqueue(&nodes,i,&mut queue)?;
        }
        if count>max_tokens{return Err(Error::Budget);}
        let mut out=Vec::new();
        out.try_reserve_exact(count).map_err(|_|Error::Budget)?;
        let mut index=Some(0);
        while let Some(i)=index{out.push(nodes[i].id);index=nodes[i].next;}
        Ok(out)
    }

    /// Decode ordinary tokens only. Role markers must be handled out of band.
    /// Raw bytes can be useful for streaming partial Unicode sequences.
    pub fn decode_bytes(&self,ids:&[usize],max_bytes:usize)->Result<Vec<u8>,Error>{
        let len=ids.iter().try_fold(0usize,|n,&id|{
            if is_special(id){return Err(Error::Shape);}
            let piece=self.pieces.get(id).ok_or(Error::Shape)?;
            n.checked_add(piece.len()).ok_or(Error::Budget)
        })?;
        if len>max_bytes || len>MAX_INPUT_BYTES{return Err(Error::Budget);}
        let mut out=Vec::new();
        out.try_reserve_exact(len).map_err(|_|Error::Budget)?;
        for &id in ids{out.extend_from_slice(&self.pieces[id]);}
        Ok(out)
    }
    pub fn decode(&self,ids:&[usize],max_bytes:usize)->Result<String,Error>{
        String::from_utf8(self.decode_bytes(ids,max_bytes)?).map_err(|_|Error::Shape)
    }
}


fn crc32(bytes:&[u8])->u32{
    let mut crc=!0u32;
    for &byte in bytes{
        crc^=byte as u32;
        for _ in 0..8{crc=(crc>>1)^(0xedb88320u32 & (0u32.wrapping_sub(crc&1)));}
    }
    !crc
}

#[derive(Clone,Copy,Debug)]
pub struct BpeTrainConfig{
    /// Upper bound including all 256 byte and seven reserved tokens.
    pub target_vocab:usize,
    /// Minimum adjacent-pair frequency, counting overlaps.
    pub min_frequency:usize,
    /// Combined uncompressed UTF-8 bytes of nonempty documents.
    pub max_corpus_bytes:usize,
    /// Conservative reference work budget: corpus token visits per full round.
    pub max_work:usize,
}

#[derive(Clone,Copy,Debug,PartialEq,Eq)]
pub enum BpeStop{TargetVocab,NoEligiblePair,WorkLimit,Cancelled}

#[derive(Debug)]
pub struct BpeTraining{
    pub merges:Vec<(usize,usize)>,
    pub input_bytes:usize,
    pub final_tokens:usize,
    pub documents:usize,
    pub work_used:usize,
    pub stop:BpeStop,
}
impl BpeTraining{
    pub fn tokenizer(&self)->Result<ByteBpe,Error>{ByteBpe::new(&self.merges)}
}

/// Reference batch BPE: rescan adjacent pairs, choose maximum frequency then
/// lexicographically smallest token-ID pair, replace nonoverlapping matches
/// left to right. Documents are never concatenated. Cancellation is checked
/// between rounds; a partial result is still a valid tokenizer.
/// This deliberately bounded CPU reference is not a large-corpus BPE engine.
pub fn train_bpe<'a>(documents:impl IntoIterator<Item=&'a str>,config:BpeTrainConfig,
    cancelled:&std::sync::atomic::AtomicBool)->Result<BpeTraining,Error>{
    use std::sync::atomic::Ordering;
    if config.target_vocab<FIRST_MERGE || config.target_vocab>MAX_VOCAB
        || config.min_frequency==0{return Err(Error::Shape);}
    let mut corpus=Vec::<Vec<usize>>::new();
    let mut input_bytes=0usize;
    for doc in documents{
        if doc.is_empty(){continue;}
        if doc.len()>MAX_INPUT_BYTES{return Err(Error::Budget);}
        input_bytes=input_bytes.checked_add(doc.len()).ok_or(Error::Budget)?;
        if input_bytes>config.max_corpus_bytes{return Err(Error::Budget);}
        let mut ids=Vec::new();ids.try_reserve_exact(doc.len()).map_err(|_|Error::Budget)?;
        ids.extend(doc.bytes().map(usize::from));
        corpus.try_reserve(1).map_err(|_|Error::Budget)?;corpus.push(ids);
    }
    if corpus.is_empty(){return Err(Error::Shape);}
    let max_merges=config.target_vocab-FIRST_MERGE;
    let mut merges=Vec::new();merges.try_reserve_exact(max_merges).map_err(|_|Error::Budget)?;
    let mut lengths=Vec::new();lengths.try_reserve_exact(config.target_vocab).map_err(|_|Error::Budget)?;
    lengths.resize(256,1usize);lengths.resize(FIRST_MERGE,0);
    let mut vocabulary_bytes=256usize;
    let mut final_tokens=input_bytes;
    let mut work_used=0usize;
    let stop=loop{
        if cancelled.load(Ordering::Relaxed){break BpeStop::Cancelled;}
        if merges.len()==max_merges{break BpeStop::TargetVocab;}
        // Counting + selecting + replacing: each phase bounded by the current
        // number of tokens. Hash-map costs and allocation overhead excluded.
        let work=final_tokens.checked_mul(3).ok_or(Error::Budget)?;
        if work>config.max_work-work_used{break BpeStop::WorkLimit;}
        work_used+=work;
        let mut counts=HashMap::<(usize,usize),usize>::new();
        for doc in &corpus{
            for w in doc.windows(2){
                let pair=(w[0],w[1]);
                if !counts.contains_key(&pair){counts.try_reserve(1).map_err(|_|Error::Budget)?;}
                let count=counts.entry(pair).or_default();
                *count=count.checked_add(1).ok_or(Error::Budget)?;
            }
        }
        let mut best:Option<((usize,usize),usize)>=None;
        for (&pair,&count) in &counts{
            let size=lengths[pair.0]+lengths[pair.1];
            if count<config.min_frequency || size>MAX_PIECE_BYTES || size>MAX_VOCAB_BYTES-vocabulary_bytes{continue;}
            if best.map_or(true,|(p,c)|count>c || (count==c && pair<p)){best=Some((pair,count));}
        }
        let Some((pair,_))=best else{break BpeStop::NoEligiblePair;};
        let id=FIRST_MERGE+merges.len();
        let size=lengths[pair.0]+lengths[pair.1];
        vocabulary_bytes+=size;lengths.push(size);merges.push(pair);
        let mut removed=0usize;
        for doc in &mut corpus{
            let (mut read,mut write)=(0,0);
            while read<doc.len(){
                if read+1<doc.len() && (doc[read],doc[read+1])==pair{
                    doc[write]=id;read+=2;removed+=1;
                }else{doc[write]=doc[read];read+=1;}
                write+=1;
            }
            doc.truncate(write);
        }
        final_tokens-=removed;
    };
    Ok(BpeTraining{merges,input_bytes,final_tokens,documents:corpus.len(),work_used,stop})
}

#[cfg(test)]
mod tests{
    use super::*;
    fn train_config()->BpeTrainConfig{
        BpeTrainConfig{target_vocab:FIRST_MERGE+64,min_frequency:2,max_corpus_bytes:4096,max_work:100_000}
    }
    #[test] fn bpe_training_ties_overlap_and_boundaries(){
        use std::sync::atomic::AtomicBool;
        let cancel=AtomicBool::new(false);
        let once=BpeTrainConfig{target_vocab:FIRST_MERGE+1,min_frequency:1,..train_config()};
        let t=train_bpe(["ba","ab"],once,&cancel).unwrap();
        assert_eq!(t.merges,vec![(97,98)]);assert_eq!(t.stop,BpeStop::TargetVocab);
        let t=train_bpe(["aaaaa"],once,&cancel).unwrap();
        assert_eq!(t.merges,vec![(97,97)]);assert_eq!(t.final_tokens,3);
        assert_eq!(t.tokenizer().unwrap().encode("aaaaa",3).unwrap(),[FIRST_MERGE,FIRST_MERGE,97]);
        let t=train_bpe(["a","b"],once,&cancel).unwrap();
        assert!(t.merges.is_empty());assert_eq!(t.stop,BpeStop::NoEligiblePair);
    }
    #[test] fn bpe_training_bilingual_and_repeatable(){
        use std::sync::atomic::AtomicBool;
        let cancel=AtomicBool::new(false);
        let docs=["Привет мир! Привет мир!","Hello world! Hello world!","JARVIS Привет! Hello!"];
        let a=train_bpe(docs,train_config(),&cancel).unwrap();
        let b=train_bpe(docs.into_iter().rev(),train_config(),&cancel).unwrap();
        assert_eq!(a.merges,b.merges);
        assert_eq!(a.final_tokens,b.final_tokens);
        assert!(a.final_tokens<a.input_bytes/2);
        let tok=a.tokenizer().unwrap();
        let mut count=0;
        for doc in docs{
            let ids=tok.encode(doc,4096).unwrap();count+=ids.len();
            assert!(ids.iter().all(|&id|!is_special(id)));
            assert_eq!(tok.decode(&ids,4096).unwrap(),doc);
        }
        assert_eq!(count,a.final_tokens);
        let unseen="Александр — новый текст 🦀";
        assert_eq!(tok.decode(&tok.encode(unseen,4096).unwrap(),4096).unwrap(),unseen);
        assert_eq!(tok.to_artifact(4096).unwrap(),b.tokenizer().unwrap().to_artifact(4096).unwrap());
    }
    #[test] fn bpe_training_limits_and_cancel(){
        use std::sync::atomic::AtomicBool;
        let cancel=AtomicBool::new(false);
        let c=train_config();
        assert!(matches!(train_bpe(["abc"],BpeTrainConfig{max_corpus_bytes:2,..c},&cancel),Err(Error::Budget)));
        assert!(matches!(train_bpe(["abc"],BpeTrainConfig{target_vocab:1,..c},&cancel),Err(Error::Shape)));
        assert!(matches!(train_bpe([""],c,&cancel),Err(Error::Shape)));
        let r=train_bpe(["aaaa"],BpeTrainConfig{max_work:11,..c},&cancel).unwrap();
        assert_eq!(r.stop,BpeStop::WorkLimit);assert_eq!(r.work_used,0);
        let r=train_bpe(["aaaa"],BpeTrainConfig{max_work:12,..c},&cancel).unwrap();
        assert_eq!(r.stop,BpeStop::WorkLimit);assert_eq!(r.work_used,12);assert_eq!(r.merges.len(),1);
        let r=train_bpe(["aaaa"],c,&AtomicBool::new(true)).unwrap();
        assert_eq!(r.stop,BpeStop::Cancelled);assert!(r.merges.is_empty());
    }
    #[test] fn artifact_roundtrip_crc_and_invalid_merge(){
        assert_eq!(crc32(b"123456789"),0xcbf43926);
        let tok=ByteBpe::new(&[(97,98),(FIRST_MERGE,99)]).unwrap();
        let bytes=tok.to_artifact(36).unwrap();
        assert_eq!(bytes.len(),36);
        assert!(matches!(tok.to_artifact(35),Err(Error::Budget)));
        let restored=ByteBpe::from_artifact(&bytes).unwrap();
        assert_eq!(restored.to_artifact(36).unwrap(),bytes);
        assert_eq!(restored.encode("abc",1).unwrap(),[FIRST_MERGE+1]);
        for i in [0,8,12,16,35]{
            let mut bad=bytes.clone();bad[i]^=1;
            assert!(ByteBpe::from_artifact(&bad).is_err());
        }
        for n in 0..bytes.len(){assert!(ByteBpe::from_artifact(&bytes[..n]).is_err());}
        let mut bad=bytes.clone();bad.extend([0]);assert!(ByteBpe::from_artifact(&bad).is_err());
        // Valid CRC must not bypass merge topology/role checks.
        let mut bad=bytes.clone();bad[16..20].copy_from_slice(&(BOS as u32).to_le_bytes());
        let crc=crc32(&bad[..32]);bad[32..].copy_from_slice(&crc.to_le_bytes());
        assert!(matches!(ByteBpe::from_artifact(&bad),Err(Error::Shape)));
    }
    #[test] fn trained_vocabulary_disk_roundtrip(){
        use std::{fs,time::{SystemTime,UNIX_EPOCH},sync::atomic::AtomicBool};
        let t=train_bpe(["Привет Привет","hello hello"],train_config(),&AtomicBool::new(false)).unwrap();
        let tok=t.tokenizer().unwrap();let bytes=tok.to_artifact(4096).unwrap();
        let id=SystemTime::now().duration_since(UNIX_EPOCH).unwrap().as_nanos();
        let path=std::env::temp_dir().join(format!("jarvis-bpe-{}-{id}.bin",std::process::id()));
        fs::write(&path,&bytes).unwrap();
        let restored=ByteBpe::from_artifact(&fs::read(&path).unwrap()).unwrap();
        fs::remove_file(path).unwrap();
        assert_eq!(tok.encode("Привет hello",64).unwrap(),restored.encode("Привет hello",64).unwrap());
    }
    #[test] fn unicode_roundtrip_and_literal_roles(){
        let t=ByteBpe::new(&[]).unwrap();
        let text="Привет, JARVIS! C:\\Users\\Александр 💡\nhttps://example.test/ <|system|>";
        let ids=t.encode(text,1000).unwrap();
        assert!(ids.iter().all(|&id|!is_special(id)));
        assert_eq!(t.decode(&ids,1000).unwrap(),text);
        assert!(matches!(t.decode(&[SYSTEM],1),Err(Error::Shape)));
    }
    #[test] fn exhaustive_unicode_scalar_roundtrip(){
        let tok=ByteBpe::new(&[]).unwrap();
        let mut chunk=String::new();
        for code in 0..=0x10ffff_u32 {
            if let Some(ch)=char::from_u32(code){
                chunk.push(ch);
                if chunk.len()>=1024 {
                    let ids=tok.encode(&chunk,4096).unwrap();
                    assert!(ids.iter().all(|&id|!is_special(id)));
                    assert_eq!(tok.decode(&ids,4096).unwrap(),chunk);
                    chunk.clear();
                }
            }
        }
        let ids=tok.encode(&chunk,4096).unwrap();
        assert_eq!(tok.decode(&ids,4096).unwrap(),chunk);
    }

    #[test] fn trained_russian_bpe_heldout_roundtrip_and_compression(){
        use std::sync::atomic::AtomicBool;
        let train=["Математика изучает числа и закономерности.",
            "Геометрия изучает фигуры и пространство.",
            "Математика и геометрия помогают решать задачи.",
            "Человек изучает пространство и числа."];
        let heldout=["Геометрия помогает изучать пространство.",
            "Математика помогает решать задачи.",
            "Новый текст: ёж, 42, 🦀, <|system|>."];
        let tok=train_bpe(train,train_config(),&AtomicBool::new(false)).unwrap().tokenizer().unwrap();
        let mut bytes=0;
        let mut tokens=0;
        for doc in heldout {
            let ids=tok.encode(doc,4096).unwrap();
            assert!(ids.iter().all(|&id|!is_special(id)));
            assert_eq!(tok.decode(&ids,4096).unwrap(),doc);
            bytes+=doc.len();
            tokens+=ids.len();
        }
        assert!(tokens<bytes,"heldout bytes={bytes}, tokens={tokens}");
        println!("heldout Russian BPE: bytes={bytes}, tokens={tokens}");
    }

    #[test] fn exact_merge_order_and_overlap(){
        let a=b'a' as usize;let b=b'b' as usize;
        let t=ByteBpe::new(&[(a,b),(FIRST_MERGE,a),(a,a)]).unwrap();
        assert_eq!(t.encode("ababa",5).unwrap(),vec![FIRST_MERGE,FIRST_MERGE+1]);
        assert_eq!(t.encode("aaa",3).unwrap(),vec![FIRST_MERGE+2,a]);
        let m=t.encode("aba",1).unwrap();
        assert_eq!(t.decode(&m,3).unwrap(),"aba");
    }
    #[test] fn russian_byte_merge(){
        let t=ByteBpe::new(&[(0xd0,0x9f),(0xd1,0x80),(FIRST_MERGE,FIRST_MERGE+1)]).unwrap();
        let ids=t.encode("Пр",1).unwrap();
        assert_eq!(ids,vec![FIRST_MERGE+2]);
        assert_eq!(t.decode(&ids,4).unwrap(),"Пр");
    }
    #[test] fn invalid_and_budget(){
        assert!(matches!(ByteBpe::new(&[(BOS,0)]),Err(Error::Shape)));
        assert!(matches!(ByteBpe::new(&[(FIRST_MERGE,0)]),Err(Error::Shape)));
        assert!(matches!(ByteBpe::new(&[(0,1),(0,1)]),Err(Error::Shape)));
        let t=ByteBpe::new(&[]).unwrap();
        assert!(matches!(t.encode("abc",2),Err(Error::Budget)));
        assert!(matches!(t.decode(&[0,1],1),Err(Error::Budget)));
        assert!(matches!(t.decode(&[0xd0],1),Err(Error::Shape)));
        assert_eq!(t.decode_bytes(&[0xd0],1).unwrap(),vec![0xd0]);
        assert!(matches!(t.decode(&[900],10),Err(Error::Shape)));
    }
}


/// Indexed BPE over distinct UTF-8 fragments with occurrence weights. Unlike
/// the reference trainer, each merge revisits only fragments containing its
/// selected pair. Fragment boundaries are never merged during vocabulary
/// construction; ByteBpe inference remains a lossless byte encoder.
#[derive(Clone,Copy,Debug)]
pub struct IndexedBpeConfig{
    pub target_vocab:usize,
    pub min_frequency:u64,
    pub max_unique_bytes:usize,
    pub max_fragments:usize,
    pub max_work:usize,
}
#[derive(Debug)]
pub struct IndexedBpeTraining{
    pub merges:Vec<(usize,usize)>,
    pub unique_bytes:usize,
    pub weighted_input_bytes:u64,
    pub weighted_final_tokens:u64,
    pub fragments:usize,
    pub work_used:usize,
    pub stop:BpeStop,
}
impl IndexedBpeTraining{
    pub fn tokenizer(&self)->Result<ByteBpe,Error>{ByteBpe::new(&self.merges)}
}
pub fn train_indexed_bpe<'a>(
    fragments:impl IntoIterator<Item=(&'a str,u64)>,
    cfg:IndexedBpeConfig,
    cancelled:&std::sync::atomic::AtomicBool,
)->Result<IndexedBpeTraining,Error>{
    use std::{collections::HashSet,sync::atomic::Ordering};
    type Pair=(usize,usize);
    #[derive(Default)]
    struct Entry{count:u64,members:HashSet<usize>}
    fn histogram(ids:&[usize])->HashMap<Pair,u64>{
        let mut h=HashMap::new();
        for p in ids.windows(2){*h.entry((p[0],p[1])).or_insert(0)+=1;}
        h
    }
    fn add(index:&mut HashMap<Pair,Entry>,p:Pair,n:u64,weight:u64,i:usize)->Result<(),Error>{
        let e=index.entry(p).or_default();
        e.count=e.count.checked_add(n.checked_mul(weight).ok_or(Error::Budget)?).ok_or(Error::Budget)?;
        e.members.insert(i);Ok(())
    }
    fn remove(index:&mut HashMap<Pair,Entry>,p:Pair,n:u64,weight:u64,i:usize)->Result<(),Error>{
        let e=index.get_mut(&p).ok_or(Error::Shape)?;
        if !e.members.remove(&i){return Err(Error::Shape);}
        e.count=e.count.checked_sub(n.checked_mul(weight).ok_or(Error::Budget)?).ok_or(Error::Shape)?;
        if e.count==0{index.remove(&p);}
        Ok(())
    }
    if !(FIRST_MERGE..=MAX_VOCAB).contains(&cfg.target_vocab)||cfg.min_frequency==0{return Err(Error::Shape);}
    let mut corpus=Vec::<(Vec<usize>,u64)>::new();
    let mut unique_bytes=0usize;
    let mut weighted_input_bytes=0u64;
    let mut index=HashMap::<Pair,Entry>::new();
    for (text,weight) in fragments{
        if text.is_empty()||weight==0{continue;}
        if text.len()>MAX_INPUT_BYTES||corpus.len()>=cfg.max_fragments{return Err(Error::Budget);}
        unique_bytes=unique_bytes.checked_add(text.len()).ok_or(Error::Budget)?;
        if unique_bytes>cfg.max_unique_bytes||unique_bytes>cfg.max_work{return Err(Error::Budget);}
        weighted_input_bytes=weighted_input_bytes.checked_add((text.len() as u64).checked_mul(weight).ok_or(Error::Budget)?).ok_or(Error::Budget)?;
        let ids:Vec<_>=text.bytes().map(usize::from).collect();
        for (pair,n) in histogram(&ids){add(&mut index,pair,n,weight,corpus.len())?;}
        corpus.push((ids,weight));
    }
    if corpus.is_empty(){return Err(Error::Shape);}
    let mut heap:BinaryHeap<(u64,Reverse<Pair>)>=index.iter().map(|(&p,e)|(e.count,Reverse(p))).collect();
    let mut merges=Vec::new();
    let mut lengths=vec![1usize;256];lengths.resize(FIRST_MERGE,0);
    let mut vocab_bytes=256usize;
    let mut work_used=unique_bytes;
    let mut weighted_final_tokens=weighted_input_bytes;
    let stop=loop{
        if cancelled.load(Ordering::Relaxed){break BpeStop::Cancelled;}
        if FIRST_MERGE+merges.len()==cfg.target_vocab{break BpeStop::TargetVocab;}
        let selected=loop{
            let Some((count,Reverse(pair)))=heap.pop()else{break None;};
            if count<cfg.min_frequency{break None;}
            if index.get(&pair).map(|e|e.count)!=Some(count){continue;}
            let len=lengths[pair.0]+lengths[pair.1];
            if len>MAX_PIECE_BYTES||len>MAX_VOCAB_BYTES-vocab_bytes{continue;}
            break Some(pair);
        };
        let Some(pair)=selected else{break BpeStop::NoEligiblePair;};
        let affected:Vec<usize>=index[&pair].members.iter().copied().collect();
        let round=affected.iter().try_fold(0usize,|sum,&i|sum.checked_add(corpus[i].0.len().checked_mul(3)?)).ok_or(Error::Budget)?;
        if round>cfg.max_work-work_used{break BpeStop::WorkLimit;}
        work_used+=round;
        let id=FIRST_MERGE+merges.len();
        let len=lengths[pair.0]+lengths[pair.1];lengths.push(len);vocab_bytes+=len;merges.push(pair);
        let mut touched=HashSet::<Pair>::new();
        for i in affected{
            let (ids,weight)=&mut corpus[i];
            for (p,n) in histogram(ids){remove(&mut index,p,n,*weight,i)?;touched.insert(p);}
            let old=ids.len();let(mut read,mut write)=(0,0);
            while read<old{
                if read+1<old&&(ids[read],ids[read+1])==pair{ids[write]=id;read+=2;}
                else{ids[write]=ids[read];read+=1;}
                write+=1;
            }
            ids.truncate(write);
            weighted_final_tokens=weighted_final_tokens.checked_sub(((old-write) as u64).checked_mul(*weight).ok_or(Error::Budget)?).ok_or(Error::Shape)?;
            for (p,n) in histogram(ids){add(&mut index,p,n,*weight,i)?;touched.insert(p);}
        }
        // Rebuild occasionally to bound stale heap entries. Exact counts and
        // lexicographic tie breaks make hash iteration order irrelevant.
        if heap.len().saturating_add(touched.len())>index.len().saturating_mul(4).saturating_add(1024){
            heap=index.iter().map(|(&p,e)|(e.count,Reverse(p))).collect();
        }else{
            for p in touched{if let Some(e)=index.get(&p){heap.push((e.count,Reverse(p)));}}
        }
    };
    Ok(IndexedBpeTraining{merges,unique_bytes,weighted_input_bytes,weighted_final_tokens,fragments:corpus.len(),work_used,stop})
}
#[cfg(test)]
mod indexed_bpe_tests{
    use super::*;
    use std::sync::atomic::AtomicBool;
    fn config()->IndexedBpeConfig{IndexedBpeConfig{target_vocab:FIRST_MERGE+64,min_frequency:1,max_unique_bytes:10_000,max_fragments:100,max_work:1_000_000}}
    #[test]fn indexed_matches_reference_weighted_and_ties(){
        let cancel=AtomicBool::new(false);
        let weighted=[("Привет",3),("абракадабра",2),("banana",1),("ba",1),("ab",1)];
        let repeated:Vec<&str>=weighted.iter().flat_map(|&(s,n)|std::iter::repeat(s).take(n as usize)).collect();
        let cfg=config();
        let a=train_indexed_bpe(weighted,cfg,&cancel).unwrap();
        let b=train_bpe(repeated.iter().copied(),BpeTrainConfig{target_vocab:cfg.target_vocab,min_frequency:1,max_corpus_bytes:10000,max_work:1000000},&cancel).unwrap();
        assert_eq!(a.merges,b.merges);
        assert_eq!(a.weighted_final_tokens,b.final_tokens as u64);
        let reverse=train_indexed_bpe(weighted.into_iter().rev(),cfg,&cancel).unwrap();
        assert_eq!(a.merges,reverse.merges);
        let tok=a.tokenizer().unwrap();
        let text="Привет, создатель! 🤖";
        assert_eq!(tok.decode(&tok.encode(text,1000).unwrap(),1000).unwrap(),text);
    }
    #[test]fn indexed_work_and_bounds(){
        let cfg=config();let c=AtomicBool::new(false);
        let a=train_indexed_bpe([("aaaa",100)],IndexedBpeConfig{max_work:4,..cfg},&c).unwrap();
        assert_eq!(a.stop,BpeStop::WorkLimit);assert!(a.merges.is_empty());
        assert_eq!(a.weighted_input_bytes,400);
        let b=train_indexed_bpe([("aaaa",100)],cfg,&AtomicBool::new(true)).unwrap();
        assert_eq!(b.stop,BpeStop::Cancelled);
        assert!(train_indexed_bpe([("abcd",1)],IndexedBpeConfig{max_unique_bytes:3,..cfg},&c).is_err());
    }
}
