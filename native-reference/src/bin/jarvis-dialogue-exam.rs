//! Read-only deterministic exam; never updates weights or optimizer.
use std::{fs,io,path::Path,sync::atomic::AtomicBool};
use jarvis_native_reference::{training::FullModelTrainer,generation::{dialogue_prompt,stream_dialogue,TextConfig,Sampling},tokenizer::ByteBpe,backend::CpuReference};
const STATE:usize=3*1024*1024*1024;
const SCRATCH:usize=4*1024*1024*1024;
fn bad(s:&str)->io::Error{io::Error::other(s)}
fn err(e:jarvis_native_reference::Error)->io::Error{bad(&format!("{e:?}"))}
fn run()->io::Result<()>{
    let a:Vec<_>=std::env::args().collect();
    if a.len()!=4{return Err(bad("usage: jarvis-dialogue-exam VOCAB CHECKPOINT EXAM_TSV"));}
    if fs::metadata(&a[1])?.len()>16*1024*1024||fs::metadata(&a[3])?.len()>1024*1024{return Err(bad("Input budget"));}
    let tok=ByteBpe::from_artifact(&fs::read(&a[1])?).map_err(err)?;
    let t=FullModelTrainer::load_checkpoint(Path::new(&a[2]),STATE,STATE).map_err(|e|bad(&format!("Checkpoint: {e:?}")))?;
    let context=t.config().max_context;
    t.with_model(|m|if m.vocab_size()==tok.vocab_size(){Ok(())}else{Err(jarvis_native_reference::Error::Shape)}).map_err(err)?;
    let data=fs::read_to_string(&a[3])?;
    let mut cases=Vec::new();
    let mut seen=std::collections::HashSet::new();
    for line in data.lines(){
        let (q,e)=line.split_once('\t').ok_or_else(||bad("Expected question and answer"))?;
        if q.trim().is_empty()||e.trim().is_empty()||e.contains('\t')||!seen.insert(q.trim().to_lowercase()){return Err(bad("Invalid or duplicate exam case"));}
        let prompt=dialogue_prompt(&tok,"",&[],q,context).map_err(err)?;
        let available=context.checked_sub(prompt.len()).filter(|&n|n>0).ok_or_else(||bad("Prompt fills context"))?;
        cases.push((q,e,available));
    }
    if cases.is_empty()||cases.len()>1000{return Err(bad("Exam size must be 1..1000"));}
    println!("EXAM_CHECKPOINT step={} parameters={}",t.steps(),t.parameter_count());
    let mut exact=0;
    for (q,e,available) in &cases{
        let mut answer=String::new();
        let result=t.with_model(|m|stream_dialogue(m,&CpuReference,&tok,"",&[],q,
            TextConfig{sampling:Sampling{temperature:0.,top_k:1,top_p:1.,seed:42},max_new_tokens:(*available).min(64),budget:SCRATCH,max_output_bytes:4096},
            &AtomicBool::new(false),|s|{answer.push_str(s);Ok(())}));
        let pass=result.is_ok()&&answer.trim()==e.trim();
        exact+=usize::from(pass);
        println!("EXAM question={q:?} generated={answer:?} expected={e:?} exact={pass} status={:?}",result.as_ref().map(|(g,_)|g.stop));
        result.map_err(err)?;
    }
    println!("EXAM_RESULT exact={exact} total={}",cases.len());
    Ok(())
}
fn main(){if let Err(e)=run(){eprintln!("{e}");std::process::exit(1);}}
