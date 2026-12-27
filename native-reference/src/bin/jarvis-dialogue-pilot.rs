//! Bounded real Russian dialogue pilot: full-model AdamW, held-out metric,
//! and a resumable checkpoint. Uses the repository's original TSV lessons.
use std::{fs,io::{self},path::Path};
use jarvis_native_reference::{
    parameters::{DecoderLayout,DType},initializer::fill_decoder,tensor::Shape,storage::Tensor,
    language::ModelConfig,transformer::BlockConfig,training::{FullModelTrainer,AdamWConfig},
    corpus::{visit_dialogue_windows,TrainingWindow},generation::Turn,tokenizer::ByteBpe,
};
const STATE:usize=3*1024*1024*1024;
const SCRATCH:usize=4*1024*1024*1024;
const CONTEXT:usize=16;
fn bad(s:&str)->io::Error{io::Error::other(s)}
fn model_error(e:jarvis_native_reference::Error)->io::Error{bad(&format!("{e:?}"))}
fn read_windows(tok:&ByteBpe,path:&str)->io::Result<Vec<TrainingWindow>>{
    if fs::metadata(path)?.len()>1024*1024{return Err(bad("Pilot input budget"));}
    let content=fs::read_to_string(path)?;
    let mut windows=Vec::new();
    for line in content.lines(){
        if line.trim().is_empty(){continue;}
        let (u,a)=line.split_once('\t').ok_or_else(||bad("Expected question and answer"))?;
        let turns=[Turn{user:u,assistant:a}];
        visit_dialogue_windows(tok,"",&turns,4096,CONTEXT,|w|{windows.push(w);Ok(())}).map_err(model_error)?;
    }
    if windows.is_empty(){return Err(bad("Empty pilot corpus"));}
    Ok(windows)
}
fn evaluate(t:&FullModelTrainer,windows:&[TrainingWindow])->io::Result<(f64,f64,usize)>{
    let(mut loss,mut accuracy,mut tokens)=(0.,0.,0);
    for w in windows{
        let m=t.evaluate(&w.inputs,&w.targets,SCRATCH).map_err(model_error)?;
        tokens+=m.supervised_tokens;loss+=m.loss*m.supervised_tokens as f64;
        accuracy+=m.accuracy*m.supervised_tokens as f64;
    }
    Ok((loss/tokens as f64,accuracy/tokens as f64,tokens))
}
fn run()->io::Result<()>{
    let a:Vec<_>=std::env::args().collect();
    if a.len()!=6{return Err(bad("usage: jarvis-dialogue-pilot VOCAB TRAIN_TSV VALID_TSV STEPS OUTPUT"));}
    let steps:usize=a[4].parse().map_err(|_|bad("Invalid steps"))?;
    if !(1..=64).contains(&steps){return Err(bad("Pilot step limit 1..64"));}
    if fs::metadata(&a[1])?.len()>16*1024*1024{return Err(bad("Vocabulary budget"));}
    let tok=ByteBpe::from_artifact(&fs::read(&a[1])?).map_err(model_error)?;
    let layout=DecoderLayout::PILOT_135M_RU;
    if tok.vocab_size()!=layout.vocab as usize{return Err(bad("Tokenizer/model vocabulary mismatch"));}
    let train=read_windows(&tok,&a[2])?;let valid=read_windows(&tok,&a[3])?;
    let registry=layout.registry(DType::F32,u64::MAX).map_err(|e|bad(&format!("{e:?}")))?;
    let mut names=vec!["embedding".to_string()];
    for i in 0..layout.layers{
        for role in ["attention_norm","q","k","v","o","ffn_norm","gate","up","down"]{
            names.push(format!("layers.{i:04}.{role}"));
        }
    }
    names.extend(["final_norm".to_string(),"head".to_string()]);
    let mut weights=Vec::new();
    for name in names{
        let p=registry.get(&name).ok_or_else(||bad("Parameter not found"))?;
        let mut v=vec![0.;p.elements as usize];
        fill_decoder(&registry,&name,42,0,&mut v).map_err(|e|bad(&format!("{e:?}")))?;
        let dims=p.shape.iter().map(|&d|d as usize).collect::<Vec<_>>();
        weights.push(Tensor::from_f32(Shape::new(&dims).map_err(model_error)?,v,STATE).map_err(model_error)?);
    }
    let mut t=FullModelTrainer::new(ModelConfig{block:BlockConfig{heads:12,epsilon:1e-5},max_context:CONTEXT},weights,
        AdamWConfig{learning_rate:0.00005,beta1:0.9,beta2:0.999,epsilon:1e-8,weight_decay:0.,clip_norm:Some(1.)},STATE).map_err(model_error)?;
    println!("PILOT_START parameters={} vocab={} train_windows={} validation_windows={} steps={}",t.parameter_count(),tok.vocab_size(),train.len(),valid.len(),steps);
    let before=evaluate(&t,&valid)?;
    println!("VALIDATION_BEFORE loss={} accuracy={} tokens={}",before.0,before.1,before.2);
    let mut seen=0usize;
    for i in 0..steps{
        // Spread the first pilot across the available topics, deterministic.
        let w=&train[(i*train.len()/steps)%train.len()];
        let r=t.step(&w.inputs,&w.targets,SCRATCH).map_err(model_error)?;
        seen+=r.metrics.supervised_tokens;
        println!("TRAIN step={} loss={} accuracy={} targets={} grad_norm={}",r.step,r.metrics.loss,r.metrics.accuracy,r.metrics.supervised_tokens,r.gradient_norm);
    }
    let after=evaluate(&t,&valid)?;
    println!("VALIDATION_AFTER loss={} accuracy={} tokens={}",after.0,after.1,after.2);
    if t.steps()!=steps as u64||seen==0||!after.0.is_finite(){return Err(bad("Pilot failed"));}
    println!("PILOT_COMPLETE steps={} supervised_targets={}",t.steps(),seen);
    t.save_checkpoint(Path::new(&a[5]),STATE).map_err(|e|bad(&format!("Checkpoint save: {e:?}")))?;
    drop(t);
    let restored=FullModelTrainer::load_checkpoint(Path::new(&a[5]),STATE,STATE).map_err(|e|bad(&format!("Checkpoint restore: {e:?}")))?;
    if restored.steps()!=steps as u64||restored.parameter_count()!=135285504{return Err(bad("Checkpoint mismatch"));}
    println!("PASS resumed_checkpoint steps={} parameters={}",restored.steps(),restored.parameter_count());
    Ok(())
}
fn main(){if let Err(e)=run(){eprintln!("{e}");std::process::exit(1);}}
