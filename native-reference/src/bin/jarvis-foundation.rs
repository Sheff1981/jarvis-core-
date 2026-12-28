//! Continued causal language pretraining on plain text with checkpoint-bound resume.
use std::{fs,io::{self, Read, Seek, SeekFrom, BufReader},path::Path};
use jarvis_native_reference::{training::FullModelTrainer, corpus::{visit_dialogue_windows,TrainingWindow},
    generation::{Turn,TextConfig,Sampling,stream_dialogue,stream_text}, tokenizer::{ByteBpe,BOS,EOS},backend::CpuReference};
const STATE:usize=3*1024*1024*1024;
const SCRATCH:usize=4*1024*1024*1024;
const CONTEXT:usize=128;
const MAGIC:&[u8;8]=b"JRVTEXT1";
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


fn exam(trainer:&FullModelTrainer,tok:&ByteBpe,validation:&str,prefix:&str,limit:usize)->io::Result<()>{
    // Unseen prompts; generated tokens only, no retrieval or canned answers.
    let mut exact=0;
    let mut tested=0;
    for line in fs::read_to_string(validation)?.lines().filter(|s|!s.trim().is_empty()).take(limit){
        let (question,expected)=line.split_once('\t').ok_or_else(||bad("Exam TSV"))?;
        let mut answer=String::new();
        let prompt=jarvis_native_reference::generation::dialogue_prompt(tok,"",&[],question,CONTEXT).map_err(model_error)?;
        let available=CONTEXT.checked_sub(prompt.len()).filter(|&n|n>0).ok_or_else(||bad("Exam prompt fills context"))?;
        println!("{prefix}_CONTEXT prompt_tokens={} available_output={}",prompt.len(),available);
        let result=trainer.with_model(|m|stream_dialogue(m,&CpuReference,tok,"",&[],question,
            TextConfig{sampling:Sampling{temperature:0.,top_k:1,top_p:1.,seed:42},max_new_tokens:available.min(64),budget:SCRATCH,max_output_bytes:4096},
            &std::sync::atomic::AtomicBool::new(false),|s|{answer.push_str(s);Ok(())}));
        let pass=result.is_ok()&&answer.trim()==expected.trim();
        tested+=1;exact+=usize::from(pass);
        println!("{prefix} question={question:?} generated={answer:?} expected={expected:?} exact={pass} status={:?}",result.as_ref().map(|(g,_)|g.stop));
    }
    if tested!=limit{return Err(bad("Incomplete exam suite"));}
    println!("{prefix}_RESULT exact={exact} total={tested}");

    Ok(())
}

struct TextStream<R:Read+Seek>{reader:R,offset:u64,index:usize,next:u64,tokens:Vec<usize>}
impl<R:Read+Seek> TextStream<R>{
    fn open(mut reader:R,offset:u64,index:usize)->io::Result<Self>{
        let mut header=[0;8];reader.read_exact(&mut header)?;
        if &header!=MAGIC||offset<8{return Err(bad("Invalid text header/cursor"));}
        reader.seek(SeekFrom::Start(offset))?;
        Ok(Self{reader,offset,index,next:offset,tokens:Vec::new()})
    }
    fn cursor(&self)->(u64,usize){(self.offset,self.index)}
    fn next_window(&mut self,tok:&ByteBpe,context:usize)->io::Result<Option<TrainingWindow>>{
        if context==0{return Err(bad("Invalid context"));}
        if self.tokens.is_empty(){
            let mut size=[0;4];self.reader.read_exact(&mut size)?;
            let n=u32::from_le_bytes(size) as usize;
            if n==0{
                let mut tail=[0];if self.index!=0||self.reader.read(&mut tail)?!=0{return Err(bad("Invalid EOF"));}
                return Ok(None);
            }
            if n>1<<20{return Err(bad("Document exceeds limit"));}
            let mut raw=vec![0;n];self.reader.read_exact(&mut raw)?;
            let doc=std::str::from_utf8(&raw).map_err(|_|bad("UTF8"))?;
            self.tokens=tok.encode(doc,n).map_err(model_error)?;
            self.tokens.insert(0,BOS);self.tokens.push(EOS);
            self.next=self.reader.stream_position()?;
        }
        if self.index>=self.tokens.len()-1{return Err(bad("Invalid token cursor"));}
        let end=(self.index+context).min(self.tokens.len()-1);
        let window=TrainingWindow{inputs:self.tokens[self.index..end].to_vec(),targets:self.tokens[self.index+1..=end].iter().copied().map(Some).collect()};
        self.index=end;
        if end==self.tokens.len()-1{self.skip_document();}
        Ok(Some(window))
    }
    fn skip_document(&mut self){self.offset=self.next;self.index=0;self.tokens.clear();}
}
fn samples(t:&FullModelTrainer,tok:&ByteBpe,label:&str){
    for prompt in ["Вода в природе", "Русский язык", "Когда наступает весна"]{
        let mut answer=String::new();
        let result=t.with_model(|m|stream_text(m,&CpuReference,tok,prompt,
            TextConfig{sampling:Sampling{temperature:0.,top_k:1,top_p:1.,seed:42},max_new_tokens:32,budget:SCRATCH,max_output_bytes:4096},
            &std::sync::atomic::AtomicBool::new(false),|s|{answer.push_str(s);Ok(())}));
        println!("{label} prompt={prompt:?} continuation={answer:?} result={:?}",result.as_ref().map(|(g,_)|g.stop));
    }
}
fn run()->io::Result<()>{
    let a:Vec<_>=std::env::args().collect();
    if a.len()!=10{return Err(bad("usage: VOCAB TRAIN VALID CHECKPOINT CURSOR OUT STEPS REPLAY_TSV EXAM_TSV"));}
    let steps:usize=a[7].parse().map_err(|_|bad("Steps"))?;
    if steps==0||steps>240||steps%10!=0{return Err(bad("Steps must be 10..240 and multiple of ten"));}
    let tok=ByteBpe::from_artifact(&fs::read(&a[1])?).map_err(model_error)?;
    let mut t=FullModelTrainer::load_checkpoint(Path::new(&a[4]),STATE,STATE).map_err(model_error)?;
    if t.parameter_count()!=135285504||t.config().max_context!=CONTEXT||tok.vocab_size()!=32768{return Err(bad("Architecture mismatch"));}
    let start=t.steps();
    let raw=fs::read_to_string(&a[5])?;
    let fields:Vec<_>=raw.split_whitespace().map(str::parse::<u64>).collect::<Result<_,_>>().map_err(|_|bad("Cursor"))?;
    if fields.len()!=4||fields[0]!=start{return Err(bad("Cursor/checkpoint mismatch"));}
    let mut stream=TextStream::open(BufReader::new(fs::File::open(&a[2])?),fields[1],usize::try_from(fields[2]).map_err(|_|bad("Index"))?)?;
    let mut validation=TextStream::open(BufReader::new(fs::File::open(&a[3])?),8,0)?;
    let mut val=Vec::new();
    for _ in 0..24{
        let w=validation.next_window(&tok,CONTEXT)?.ok_or_else(||bad("Too few validation articles"))?;
        val.push(w);
        validation.skip_document();
    }
    let old=read_windows(&tok,&a[9])?;
    let replay=read_windows(&tok,&a[8])?;
    let before=evaluate(&t,&val)?;
    let old_before=evaluate(&t,&old)?;
    println!("FOUNDATION_BEFORE loss={} accuracy={} tokens={} perplexity={}",before.0,before.1,before.2,before.0.exp());
    println!("DIALOGUE_BEFORE {old_before:?}");
    exam(&t,&tok,&a[9],"EXAM_BEFORE",12)?;
    samples(&t,&tok,"TEXT_BEFORE");
    let lr=t.optimizer_config().learning_rate;
    t.set_learning_rate(lr*0.25).map_err(model_error)?;
    let(mut fresh,mut supervised,mut replay_tokens,mut replay_cursor,mut documents)=(0usize,0usize,0usize,fields[3],0usize);
    for i in 0..steps{
        let owned;
        let (w,source)=if i%10==9{
            let w=&replay[(replay_cursor%(replay.len() as u64)) as usize];
            replay_cursor+=1; (w,"dialogue_replay")
        }else{
            let previous=stream.cursor().0;
            owned=stream.next_window(&tok,CONTEXT)?.ok_or_else(||bad("Corpus exhausted; new shard required"))?;
            documents+=usize::from(stream.cursor().0!=previous);
            fresh+=1; (&owned,"text")
        };
        let r=t.step(&w.inputs,&w.targets,SCRATCH).map_err(model_error)?;
        if source=="text"{supervised+=r.metrics.supervised_tokens;}else{replay_tokens+=r.metrics.supervised_tokens;}
        println!("FOUNDATION_TRAIN step={} source={source} loss={} accuracy={} targets={} grad_norm={}",r.step,r.metrics.loss,r.metrics.accuracy,r.metrics.supervised_tokens,r.gradient_norm);
    }
    let after=evaluate(&t,&val)?;
    let old_after=evaluate(&t,&old)?;
    println!("FOUNDATION_AFTER loss={} accuracy={} tokens={} perplexity={}",after.0,after.1,after.2,after.0.exp());
    println!("DIALOGUE_AFTER {old_after:?}");
    exam(&t,&tok,&a[9],"EXAM",12)?;
    samples(&t,&tok,"TEXT_AFTER");
    if t.steps()!=start+steps as u64||![before.0,after.0,old_before.0,old_after.0].iter().all(|v|v.is_finite())||supervised==0{return Err(bad("Invalid training metrics"));}
    println!("FOUNDATION_COUNTS text_windows={fresh} text_targets={supervised} replay_targets={replay_tokens} completed_documents={documents}");
    // Resume preserves original learning rate and optimizer moments.
    t.set_learning_rate(lr).map_err(model_error)?;
    let out=Path::new(&a[6]);
    let checkpoint=out.join("trainer.jrvt");
    t.save_checkpoint(&checkpoint,STATE).map_err(model_error)?;
    let end=t.steps();drop(t);
    let restored=FullModelTrainer::load_checkpoint(&checkpoint,STATE,STATE).map_err(model_error)?;
    if restored.steps()!=end||restored.parameter_count()!=135285504{return Err(bad("Reload mismatch"));}
    let (offset,index)=stream.cursor();
    fs::write(out.join("foundation_cursor.txt"),format!("{end} {offset} {index} {replay_cursor}\n"))?;
    println!("FOUNDATION_RESTORED step={end}");
    Ok(())
}
fn main(){if let Err(e)=run(){eprintln!("{e}");std::process::exit(1);}}
#[cfg(test)]
mod tests{
    use super::*;
    use std::io::Cursor;
    fn frame()->Vec<u8>{
        let mut b=MAGIC.to_vec();
        for doc in ["Русский связный текст","Второй текст"]{
            b.extend((doc.len() as u32).to_le_bytes());b.extend(doc.as_bytes());
        }
        b.extend(0u32.to_le_bytes());b
    }
    #[test]fn causal_targets_cover_every_token_and_resume(){
        let tok=ByteBpe::new(&[]).unwrap();
        let data=frame();let mut stream=TextStream::open(Cursor::new(&data),8,0).unwrap();
        let w=stream.next_window(&tok,7).unwrap().unwrap();
        assert_eq!(w.inputs[0],BOS);assert_eq!(w.targets.len(),7);
        let (o,i)=stream.cursor();
        let mut resume=TextStream::open(Cursor::new(&data),o,i).unwrap();
        let mut targets=w.targets;
        loop{
            match (stream.next_window(&tok,7).unwrap(),resume.next_window(&tok,7).unwrap()){
                (Some(a),Some(b))=>{assert_eq!(a.inputs,b.inputs);assert_eq!(a.targets,b.targets);targets.extend(a.targets);assert_eq!(stream.cursor(),resume.cursor());}
                (None,None)=>break,_=>panic!("Resume mismatch")
            }
        }
        let mut expected=Vec::new();
        for doc in ["Русский связный текст","Второй текст"]{
            expected.extend(tok.encode(doc,100).unwrap().into_iter().map(Some));expected.push(Some(EOS));
        }
        assert_eq!(targets,expected);
    }
}

