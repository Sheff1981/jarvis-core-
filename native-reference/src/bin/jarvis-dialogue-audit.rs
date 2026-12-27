//! Read bounded streaming dialogue frames, map them to the native trainer's
//! assistant-only windows. Audit mode does not update weights.
use std::{fs::File,io::{self,Read,BufReader},path::Path};
use jarvis_native_reference::{corpus::{visit_dialogue_windows,TrainingWindow},generation::Turn,tokenizer::ByteBpe};
const MAGIC:&[u8;8]=b"JRVDLG01";
const MAX_BYTES:usize=1<<20;
fn invalid(s:&str)->io::Error{io::Error::other(s)}
fn u32le(r:&mut impl Read)->io::Result<usize>{let mut a=[0;4];r.read_exact(&mut a)?;Ok(u32::from_le_bytes(a) as usize)}
fn byte(r:&mut impl Read)->io::Result<u8>{let mut a=[0;1];r.read_exact(&mut a)?;Ok(a[0])}
#[derive(Default,Debug,PartialEq,Eq)]
struct Stats{approved:bool,dialogues:u64,windows:u64,targets:u64}
fn visit(mut r:impl Read,tok:&ByteBpe,context:usize,require_approved:bool,mut emit:impl FnMut(TrainingWindow)->io::Result<()>)->io::Result<Stats>{
    if context==0{return Err(invalid("Invalid context"));}
    let mut magic=[0;8];r.read_exact(&mut magic)?;
    if &magic!=MAGIC{return Err(invalid("Invalid dialogue format"));}
    let approved=match byte(&mut r)?{0=>false,1=>true,_=>return Err(invalid("Invalid approval flag"))};
    if require_approved&&!approved{return Err(invalid("Staging corpus not approved for training"));}
    let mut stats=Stats{approved,..Stats::default()};
    loop{
        let n=u32le(&mut r)?;
        if n==0{let mut end=[0];if r.read(&mut end)?!=0{return Err(invalid("Trailing frame bytes"));}break;}
        if n>65536{return Err(invalid("Message count budget"));}
        let mut messages=Vec::new();
        let mut total=0usize;
        for _ in 0..n{
            let role=byte(&mut r)?;let len=u32le(&mut r)?;
            total=total.checked_add(len).filter(|&v|v<=MAX_BYTES).ok_or_else(||invalid("Frame byte budget"))?;
            let mut raw=vec![0;len];r.read_exact(&mut raw)?;
            let s=String::from_utf8(raw).map_err(|_|invalid("Invalid UTF-8"))?;
            messages.push((role,s));
        }
        let (system,core)=if messages[0].0==0{(messages[0].1.as_str(),&messages[1..])}else{("",&messages[..])};
        if core.is_empty()||core.len()%2!=0{return Err(invalid("Expected complete user/assistant turns"));}
        let mut turns=Vec::new();
        for pair in core.chunks_exact(2){
            if pair[0].0!=1||pair[1].0!=2{return Err(invalid("Invalid role ordering"));}
            turns.push(Turn{user:&pair[0].1,assistant:&pair[1].1});
        }
        let mut error=None;
        visit_dialogue_windows(tok,system,&turns,MAX_BYTES+2*n+3,context,|w|{
            stats.windows+=1;stats.targets+=w.targets.iter().flatten().count() as u64;
            emit(w).map_err(|e|{error=Some(e);jarvis_native_reference::Error::Shape})
        }).map_err(|e|error.unwrap_or_else(||invalid(&format!("Invalid dialogue: {e:?}"))))?;
        stats.dialogues+=1;
    }
    if stats.dialogues==0{return Err(invalid("Empty dialogue split"));}
    Ok(stats)
}
fn run()->io::Result<()>{
    let a:Vec<_>=std::env::args().collect();
    if a.len()!=4{return Err(invalid("usage: jarvis-dialogue-audit FRAME VOCAB_OR_DASH CONTEXT"));}
    let tok=if a[2]=="-"{ByteBpe::new(&[])}else{
        let p=Path::new(&a[2]);if p.metadata()?.len()>16*1024*1024{return Err(invalid("Vocabulary artifact budget"));}
        ByteBpe::from_artifact(&std::fs::read(p)?)
    }.map_err(|e|invalid(&format!("Invalid tokenizer: {e:?}")))?;
    let context=a[3].parse().map_err(|_|invalid("Invalid context"))?;
    let stats=visit(BufReader::new(File::open(&a[1])?),&tok,context,false,|_|Ok(()))?;
    println!("PASS dialogues={} windows={} assistant_targets={} approved={} vocab={}",stats.dialogues,stats.windows,stats.targets,stats.approved,tok.vocab_size());
    Ok(())
}
fn main(){if let Err(e)=run(){eprintln!("{e}");std::process::exit(1);}}
#[cfg(test)]
mod tests{
    use super::*;
    fn frame(approval:u8)->Vec<u8>{
        let mut b=MAGIC.to_vec();b.push(approval);b.extend(2u32.to_le_bytes());
        for (role,text) in [(1,"Привет"),(2,"Да")]{b.push(role);b.extend((text.len() as u32).to_le_bytes());b.extend(text.as_bytes());}
        b.extend(0u32.to_le_bytes());b
    }
    #[test]fn roundtrip_and_approval(){
        let t=ByteBpe::new(&[]).unwrap();let b=frame(0);
        let mut targets=Vec::new();
        let s=visit(&b[..],&t,4,false,|w|{targets.extend(w.targets.into_iter().flatten());Ok(())}).unwrap();
        assert_eq!(s.dialogues,1);assert!(!s.approved);
        let mut expected=t.encode("Да",10).unwrap();expected.push(257);assert_eq!(targets,expected);
        assert!(visit(&b[..],&t,4,true,|_|panic!("unapproved")).is_err());
        assert!(visit(&frame(1)[..],&t,4,true,|_|Ok(())).unwrap().approved);
    }
    #[test]fn damaged_stream(){
        let t=ByteBpe::new(&[]).unwrap();let mut b=frame(0);
        for n in 0..b.len(){assert!(visit(&b[..n],&t,4,false,|_|Ok(())).is_err());}
        b.push(1);assert!(visit(&b[..],&t,4,false,|_|Ok(())).is_err());
    }
}
