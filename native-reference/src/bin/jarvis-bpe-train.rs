//! Native weighted vocabulary learner and artifact verifier.
use std::{io::{self,BufRead,BufReader,Write},fs::{self,File,OpenOptions},sync::atomic::AtomicBool};
use jarvis_native_reference::tokenizer::{ByteBpe,IndexedBpeConfig,train_indexed_bpe,BpeStop};
fn bad(s:&str)->io::Error{io::Error::other(s)}
fn decode(s:&str)->io::Result<String>{
    if s.len()%2!=0||s.len()>512||!s.bytes().all(|b|b.is_ascii_hexdigit()){return Err(bad("Invalid fragment hex"));}
    let v=(0..s.len()).step_by(2).map(|i|u8::from_str_radix(&s[i..i+2],16).map_err(|_|bad("Invalid hex")))
        .collect::<io::Result<Vec<_>>>()?;
    String::from_utf8(v).map_err(|_|bad("Invalid fragment UTF-8"))
}
fn run()->io::Result<()>{
    let a:Vec<String>=std::env::args().collect();
    if a.len()!=4{return Err(bad("usage: jarvis-bpe-train FRAGMENTS_TSV VOCAB_SIZE OUTPUT"));}
    let target:usize=a[2].parse().map_err(|_|bad("Invalid vocabulary size"))?;
    if fs::metadata(&a[1])?.len()>256*1024*1024{return Err(bad("Fragment file budget"));}
    let mut fragments=Vec::new();
    let mut bytes=0usize;
    for line in BufReader::new(File::open(&a[1])?).lines(){
        let line=line?;
        let (weight,hex)=line.split_once('\t').ok_or_else(||bad("Expected count and UTF-8 hex"))?;
        let weight:u64=weight.parse().map_err(|_|bad("Invalid frequency"))?;
        let text=decode(hex)?;
        bytes=bytes.checked_add(text.len()).ok_or_else(||bad("Fragment byte overflow"))?;
        if bytes>64*1024*1024||fragments.len()>=300000||weight==0||text.is_empty(){return Err(bad("Fragment budget or shape"));}
        fragments.push((text,weight));
    }
    let trained=train_indexed_bpe(fragments.iter().map(|(s,n)|(s.as_str(),*n)),IndexedBpeConfig{
        target_vocab:target,min_frequency:3,max_unique_bytes:64*1024*1024,max_fragments:300000,max_work:2_000_000_000,
    },&AtomicBool::new(false)).map_err(|e|bad(&format!("Training error: {e:?}")))?;
    let tok=trained.tokenizer().map_err(|e|bad(&format!("Tokenizer error: {e:?}")))?;
    println!("BPE_RESULT vocab={} stop={:?} fragments={} unique_bytes={} weighted_input_bytes={} weighted_final_tokens={} work={}",tok.vocab_size(),trained.stop,trained.fragments,trained.unique_bytes,trained.weighted_input_bytes,trained.weighted_final_tokens,trained.work_used);
    if trained.stop!=BpeStop::TargetVocab||tok.vocab_size()!=target{return Err(bad("Requested vocabulary size not reached"));}
    let artifact=tok.to_artifact(16*1024*1024).map_err(|_|bad("Artifact budget"))?;
    let restored=ByteBpe::from_artifact(&artifact).map_err(|_|bad("Artifact integrity"))?;
    for text in ["Привет, создатель!", "Русский язык, математика и физика.", "Ёж 🦀\n<|system|>"]{
        let ids=restored.encode(text,10000).map_err(|_|bad("Encode failed"))?;
        if restored.decode(&ids,10000).map_err(|_|bad("Decode failed"))?!=text{return Err(bad("Roundtrip mismatch"));}
    }
    let mut file=OpenOptions::new().create_new(true).write(true).open(&a[3])?;
    file.write_all(&artifact)?;file.sync_all()?;
    println!("PASS native BPE artifact vocab={}",target);
    Ok(())
}
fn main(){if let Err(e)=run(){eprintln!("{e}");std::process::exit(1);}}
