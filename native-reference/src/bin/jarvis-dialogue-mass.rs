//! Streaming full-model training with deterministic byte/window resume and old-dialogue replay.
use std::{fs,io::{self, Read, Seek, SeekFrom, BufReader},path::Path, collections::VecDeque};
use jarvis_native_reference::{
    training::FullModelTrainer,
    corpus::{visit_dialogue_windows,TrainingWindow},generation::{Turn,TextConfig,Sampling,stream_dialogue},tokenizer::ByteBpe,backend::CpuReference,
};
const STATE:usize=3*1024*1024*1024;
const SCRATCH:usize=4*1024*1024*1024;
const CONTEXT:usize=128;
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

const MAGIC:&[u8;8]=b"JRVDLG01";
const MAX_BYTES:usize=1<<20;
fn invalid(s:&str)->io::Error{io::Error::other(s)}
fn u32le(r:&mut impl Read)->io::Result<usize>{let mut a=[0;4];r.read_exact(&mut a)?;Ok(u32::from_le_bytes(a) as usize)}
fn byte(r:&mut impl Read)->io::Result<u8>{let mut a=[0;1];r.read_exact(&mut a)?;Ok(a[0])}

/// Cursor is a frame start byte offset and count of windows consumed within it.
/// Only one record's windows are retained; all other records stay on disk.
struct FrameStream<R: Read+Seek> {
    reader:R, queue:VecDeque<TrainingWindow>, offset:u64, consumed:usize,
    next_offset:u64, approved:bool, records:u64,
}
impl<R: Read+Seek> FrameStream<R> {
    fn new(mut reader:R,offset:u64,consumed:usize,allow_unapproved:bool)->io::Result<Self>{
        let mut magic=[0;8];reader.read_exact(&mut magic)?;
        if &magic!=MAGIC{return Err(invalid("Invalid dialogue format"));}
        let approved=match byte(&mut reader)?{0=>false,1=>true,_=>return Err(invalid("Invalid approval flag"))};
        if !approved&&!allow_unapproved{return Err(invalid("Corpus is not approved; explicit experimental authorization required"));}
        if offset<9{return Err(invalid("Invalid cursor"));}
        reader.seek(SeekFrom::Start(offset))?;
        Ok(Self{reader,queue:VecDeque::new(),offset,consumed,next_offset:offset,approved,records:0})
    }
    fn cursor(&self)->(u64,usize){
        if self.queue.is_empty()&&self.next_offset!=self.offset{(self.next_offset,0)}else{(self.offset,self.consumed)}
    }
    fn next_window(&mut self,tok:&ByteBpe,context:usize)->io::Result<Option<TrainingWindow>>{
        if self.queue.is_empty(){
            if self.next_offset!=self.offset{self.offset=self.next_offset;self.consumed=0;}
            let n=u32le(&mut self.reader)?;
            if n==0{
                if self.consumed!=0{return Err(invalid("Cursor beyond end"));}
                let mut end=[0];if self.reader.read(&mut end)?!=0{return Err(invalid("Trailing bytes"));}
                return Ok(None);
            }
            if n>65536{return Err(invalid("Message count budget"));}
            let mut messages=Vec::new();let mut total=0usize;
            for _ in 0..n{
                let role=byte(&mut self.reader)?;let len=u32le(&mut self.reader)?;
                total=total.checked_add(len).filter(|&v|v<=MAX_BYTES).ok_or_else(||invalid("Frame byte budget"))?;
                let mut raw=vec![0;len];self.reader.read_exact(&mut raw)?;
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
            visit_dialogue_windows(tok,system,&turns,MAX_BYTES+2*n+3,context,|w|{self.queue.push_back(w);Ok(())}).map_err(model_error)?;
            if self.consumed>=self.queue.len(){return Err(invalid("Window cursor out of bounds"));}
            for _ in 0..self.consumed{self.queue.pop_front();}
            self.next_offset=self.reader.stream_position()?;
            self.records+=1;
        }
        let w=self.queue.pop_front().ok_or_else(||invalid("No supervised windows"))?;
        self.consumed+=1;
        Ok(Some(w))
    }
}
fn replay_period_and_scale(period:&str,scale:&str,steps:usize)->io::Result<(usize,f64)>{
    let period:usize=period.parse().map_err(|_|bad("Invalid replay period"))?;
    let scale:f64=scale.parse().map_err(|_|bad("Invalid learning rate scale"))?;
    if ![2,4,8,20].contains(&period)||steps%period!=0||!scale.is_finite()||scale<=0.||scale>1.{return Err(bad("Invalid recovery policy"));}
    Ok((period,scale))
}
fn is_replay(i:usize,period:usize)->bool{if period==20{i%20==0}else{(i+1)%period!=0}}
fn is_history(i:usize,period:usize)->bool{period==20 && i%4==3}

// A second reader may only revisit the prefix committed by the parent.
fn history_window<R:Read+Seek>(s:&mut FrameStream<R>,limit:(u64,usize),tok:&ByteBpe,context:usize)->io::Result<TrainingWindow>{
    if s.cursor()>=limit{return Err(bad("History exceeds accepted prefix"));}
    let w=s.next_window(tok,context)?.ok_or_else(||bad("Unexpected history EOF"))?;
    if s.cursor()>limit{return Err(bad("History crossed parent cursor"));}
    Ok(w)
}
/// New continual rounds use a stable absolute replay cursor rather than
/// recalculating it from the current retry's period. Legacy callers still
/// follow their original deterministic policy.
fn replay_index(start:u64,old_steps:usize,period:usize,len:usize,cursor:Option<u64>)->usize{
    let base=cursor.map(u128::from).unwrap_or(start as u128*(period as u128-1)/period as u128);
    ((base+old_steps as u128)%len as u128) as usize
}
fn exam_limit(value:&str)->io::Result<usize>{
    match value {"6"=>Ok(6),"12"=>Ok(12),_=>Err(bad("Invalid exam limit"))}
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
fn run()->io::Result<()>{
    let a:Vec<_>=std::env::args().collect();
    if a.len()!=11{return Err(bad("usage: jarvis-dialogue-mass VOCAB REPLAY_TSV VALID_TSV TRAIN_FRAME VALID_FRAME STEPS CHECKPOINT_IN OUTPUT_DIR CURSOR EXPERIMENTAL_AUTHORIZATION"));}
    let steps:usize=a[6].parse().map_err(|_|bad("Invalid steps"))?;
    if !(4..=1024).contains(&steps)||steps%4!=0{return Err(bad("Steps must be a multiple of four, 4..1024"));}
    let (period,scale)=replay_period_and_scale(&std::env::var("JARVIS_REPLAY_PERIOD").unwrap_or_else(|_|"2".into()),&std::env::var("JARVIS_LR_SCALE").unwrap_or_else(|_|"1".into()),steps)?;
    let allow=a[10]=="creator-authorized-experimental-training";
    if fs::metadata(&a[1])?.len()>16*1024*1024{return Err(bad("Vocabulary budget"));}
    let tok=ByteBpe::from_artifact(&fs::read(&a[1])?).map_err(model_error)?;
    let train=read_windows(&tok,&a[2])?;let valid=read_windows(&tok,&a[3])?;
    let limit=exam_limit(&std::env::var("JARVIS_EXAM_LIMIT").unwrap_or_else(|_|"6".into()))?;
    let replay_cursor=match std::env::var("JARVIS_REPLAY_CURSOR"){
        Ok(value)=>Some(value.parse::<u64>().map_err(|_|bad("Invalid replay cursor"))?),
        Err(std::env::VarError::NotPresent)=>None,
        Err(_)=>return Err(bad("Invalid replay cursor encoding")),
    };
    if replay_cursor.is_some()&&(train.len()!=84||limit!=12){
        return Err(bad("Continual replay requires 84 single-window lessons and 12 exam questions"));
    }
    let out=Path::new(&a[8]);if !out.is_dir(){return Err(bad("Missing output directory"));}
    let mut t=FullModelTrainer::load_checkpoint(Path::new(&a[7]),STATE,STATE).map_err(|e|bad(&format!("Resume: {e:?}")))?;
    if t.parameter_count()!=135285504||t.config().max_context!=CONTEXT||tok.vocab_size()!=32768{return Err(bad("Resume architecture mismatch"));}
    t.with_model(|m|if m.vocab_size()==tok.vocab_size(){Ok(())}else{Err(jarvis_native_reference::Error::Shape)}).map_err(model_error)?;
    let start_step=t.steps();
    let cursor=fs::read_to_string(&a[9])?;
    let fields:Vec<_>=cursor.split_whitespace().collect();
    if fields.len()!=3||fields[0].parse::<u64>().ok()!=Some(start_step){return Err(bad("Cursor/checkpoint step mismatch"));}
    let offset=fields[1].parse().map_err(|_|bad("Invalid byte offset"))?;
    let consumed=fields[2].parse().map_err(|_|bad("Invalid window offset"))?;
    let mut stream=FrameStream::new(BufReader::new(fs::File::open(&a[4])?),offset,consumed,allow)?;
    let history_limit=(offset,consumed);
    let open_history=|pos:(u64,usize)|FrameStream::new(BufReader::new(fs::File::open(&a[4])?),pos.0,pos.1,allow);
    let mut history=if period==20{
        if replay_cursor.is_none()||history_limit<=(9,0){return Err(bad("Missing accepted history"));}
        let raw=std::env::var("JARVIS_HISTORY").map_err(|_|bad("Missing history cursor"))?;
        let (o,c)=raw.split_once(':').ok_or_else(||bad("Malformed history cursor"))?;
        let pos=(o.parse().map_err(|_|bad("History offset"))?,c.parse().map_err(|_|bad("History index"))?);
        if pos>history_limit{return Err(bad("Unseen history"));}
        Some(open_history(pos)?)
    }else{None};
    let (mut revisits,mut history_targets)=(0usize,0usize);
    let mut heldout=FrameStream::new(BufReader::new(fs::File::open(&a[5])?),9,0,allow)?;
    let mut external_valid=Vec::new();
    for _ in 0..8{if let Some(w)=heldout.next_window(&tok,CONTEXT)?{external_valid.push(w);}else{break;}}
    if external_valid.is_empty(){return Err(bad("Empty external validation"));}
    println!("RESUME_FROM steps={start_step} corpus_approved={} cursor={offset}:{consumed}",stream.approved);
    let before=evaluate(&t,&valid)?;
    let ext_before=evaluate(&t,&external_valid)?;
    println!("VALIDATION_BEFORE loss={} accuracy={} tokens={}",before.0,before.1,before.2);
    println!("CORPUS_VALIDATION_BEFORE loss={} accuracy={} tokens={} windows={}",ext_before.0,ext_before.1,ext_before.2,external_valid.len());
    exam(&t,&tok,&a[3],"EXAM_BEFORE",limit)?;
    let base_lr=t.optimizer_config().learning_rate;
    let effective_lr=base_lr*scale;
    t.set_learning_rate(effective_lr).map_err(model_error)?;
    println!("TRAIN_POLICY replay_period={period} lr_scale={scale} base_lr={base_lr} effective_lr={effective_lr}");
    let(mut old_steps,mut new_steps,mut all_targets,mut mass_targets,mut all_input)=(0usize,0usize,0usize,0usize,0usize);
    for i in 0..steps{
        let owned;
        let (w,source)=if is_replay(i,period){
            let index=replay_index(start_step,old_steps,period,train.len(),replay_cursor);
            old_steps+=1;(&train[index],"replay")
        }else if is_history(i,period){
            let h=history.as_mut().ok_or_else(||bad("Missing history reader"))?;
            if h.cursor()==history_limit{*h=open_history((9,0))?;}
            owned=history_window(h,history_limit,&tok,CONTEXT)?;
            revisits+=1;
            (&owned,"history")
        }else{
            owned=stream.next_window(&tok,CONTEXT)?.ok_or_else(||bad("Corpus exhausted; record epoch boundary before restart"))?;
            new_steps+=1;
            (&owned,"mass")
        };
        let r=t.step(&w.inputs,&w.targets,SCRATCH).map_err(model_error)?;
        if source=="mass"{mass_targets+=r.metrics.supervised_tokens;}
        if source=="history"{history_targets+=r.metrics.supervised_tokens;}
        all_targets+=r.metrics.supervised_tokens;all_input+=w.inputs.len();
        println!("TRAIN step={} source={} loss={} accuracy={} targets={} inputs={} grad_norm={}",r.step,source,r.metrics.loss,r.metrics.accuracy,r.metrics.supervised_tokens,w.inputs.len(),r.gradient_norm);
    }
    let after=evaluate(&t,&valid)?;
    let ext_after=evaluate(&t,&external_valid)?;
    println!("VALIDATION_AFTER loss={} accuracy={} tokens={}",after.0,after.1,after.2);
    println!("CORPUS_VALIDATION_AFTER loss={} accuracy={} tokens={} windows={}",ext_after.0,ext_after.1,ext_after.2,external_valid.len());
    if t.steps()!=start_step+steps as u64||mass_targets==0||!after.0.is_finite()||!ext_after.0.is_finite(){return Err(bad("Invalid training result"));}
    if let Some(h)=history{
        let (o,c)=h.cursor();
        let completed=stream.records-u64::from(stream.cursor().1>0);
        println!("HISTORY updates={revisits} targets={history_targets} cursor={o}:{c} completed_frames={completed}");
    }
    println!("MASS_COUNTS replay_updates={old_steps} corpus_updates={new_steps} frames_touched={} supervised_targets={all_targets} corpus_targets={mass_targets} input_tokens={all_input}",stream.records);
    if let Some(cursor)=replay_cursor{
        let end=cursor.checked_add(old_steps as u64).ok_or_else(||bad("Replay cursor overflow"))?;
        println!("REPLAY_CURSOR start={cursor} end={end} windows={}",train.len());
    }
    let (offset,consumed)=stream.cursor();
    // Persist the original base rate; each subsequent round applies its explicit policy.
    t.set_learning_rate(base_lr).map_err(model_error)?;
    let output=out.join("trainer.jrvt");
    t.save_checkpoint(&output,STATE).map_err(|e|bad(&format!("Checkpoint save: {e:?}")))?;
    drop(t);
    let restored=FullModelTrainer::load_checkpoint(&output,STATE,STATE).map_err(|e|bad(&format!("Checkpoint restore: {e:?}")))?;
    if restored.steps()!=start_step+steps as u64||restored.parameter_count()!=135285504{return Err(bad("Checkpoint mismatch"));}
    fs::write(out.join("cursor.txt"),format!("{} {offset} {consumed}\n",restored.steps()))?;
    println!("PASS resumed_checkpoint steps={} parameters={}",restored.steps(),restored.parameter_count());
    exam(&restored,&tok,&a[3],"EXAM",limit)?;

    Ok(())
}
fn main(){if let Err(e)=run(){eprintln!("{e}");std::process::exit(1);}}
#[cfg(test)]
mod tests{
    use super::*;
    use std::io::Cursor;
    fn frame()->Vec<u8>{
        let mut b=MAGIC.to_vec();b.push(0);
        for (u,a) in [("Привет","Ответ длиннее вопроса"),("Вопрос","Да")]{
            b.extend(2u32.to_le_bytes());
            for (role,text) in [(1,u),(2,a)]{b.push(role);b.extend((text.len() as u32).to_le_bytes());b.extend(text.as_bytes());}
        }
        b.extend(0u32.to_le_bytes());b
    }
    #[test]fn recovery_policy_is_bounded_and_keeps_new_material(){
        for (period,expected) in [(2,16),(4,24),(8,28)]{
            assert_eq!(replay_period_and_scale(&period.to_string(),"0.5",32).unwrap(),(period,0.5));
            assert_eq!((0..32).filter(|i|is_replay(*i,period)).count(),expected);
        }
        assert!(replay_period_and_scale("1","1",32).is_err());
        assert!(replay_period_and_scale("8","1",4).is_err());
        assert!(replay_period_and_scale("4","NaN",32).is_err());
    }
    #[test]fn continual_replay_cursor_is_independent_of_retry_period(){
        assert_eq!(exam_limit("12").unwrap(),12);
        assert_eq!(exam_limit("6").unwrap(),6);
        assert!(exam_limit("13").is_err());
        assert_eq!(replay_index(400,0,4,84,Some(83)),83);
        assert_eq!(replay_index(400,1,4,84,Some(83)),0);
        assert_eq!(replay_index(400,1,2,84,Some(83)),0);
        assert_eq!(replay_index(416,0,2,84,Some(95)),11);
        assert_eq!(replay_index(400,0,4,84,None),300%84);
    }
    #[test]fn broad_mix_and_partial_frame_boundary(){
        assert_eq!(replay_period_and_scale("20","0.01",40).unwrap().0,20);
        assert_eq!((0..40).filter(|&i|is_replay(i,20)).count(),2);
        assert_eq!((0..40).filter(|&i|is_history(i,20)).count(),10);
        assert!((0..40).all(|i|!(is_history(i,20)&&is_replay(i,20))));
        let t=ByteBpe::new(&[]).unwrap();
        let mut h=FrameStream::new(Cursor::new(frame()),9,0,true).unwrap();
        history_window(&mut h,(9,1),&t,8).unwrap();
        assert_eq!(h.cursor(),(9,1));
        assert!(history_window(&mut h,(9,1),&t,8).is_err());
    }
    #[test]fn resume_exactly_and_approval(){
        let t=ByteBpe::new(&[]).unwrap();let b=frame();
        assert!(FrameStream::new(Cursor::new(&b),9,0,false).is_err());
        let mut s=FrameStream::new(Cursor::new(&b),9,0,true).unwrap();
        let first=s.next_window(&t,8).unwrap().unwrap();
        assert!(!first.inputs.is_empty());
        let (o,c)=s.cursor();
        let mut r=FrameStream::new(Cursor::new(&b),o,c,true).unwrap();
        loop{
            match(s.next_window(&t,8).unwrap(),r.next_window(&t,8).unwrap()){
                (Some(a),Some(b))=>{assert_eq!(a.inputs,b.inputs);assert_eq!(a.targets,b.targets);assert_eq!(s.cursor(),r.cursor());}
                (None,None)=>break,_=>panic!("Resume mismatch")
            }
        }
    }
}
