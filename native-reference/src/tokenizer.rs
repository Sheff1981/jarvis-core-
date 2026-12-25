//! Versioned byte BPE with an explicit reserved-token namespace.
//! Merge ranks are supplied by the vocabulary artifact; training is separate.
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

#[cfg(test)]
mod tests{
    use super::*;
    #[test] fn unicode_roundtrip_and_literal_roles(){
        let t=ByteBpe::new(&[]).unwrap();
        let text="Привет, JARVIS! C:\\Users\\Александр 💡\nhttps://example.test/ <|system|>";
        let ids=t.encode(text,1000).unwrap();
        assert!(ids.iter().all(|&id|!is_special(id)));
        assert_eq!(t.decode(&ids,1000).unwrap(),text);
        assert!(matches!(t.decode(&[SYSTEM],1),Err(Error::Shape)));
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
