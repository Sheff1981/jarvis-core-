//! Reference autoregressive decoding with deterministic seeded sampling.
//! Full prefix is recomputed each step; cancellation is checked between steps.
use crate::{backend::Backend, language::LanguageModel, storage::Storage,
    tokenizer::{ByteBpe,BOS,EOS,SYSTEM,USER,ASSISTANT,TOOL,PAD}, Error};
use std::{mem::size_of, sync::atomic::{AtomicBool,Ordering}};

#[derive(Clone,Copy,Debug)]
pub struct Sampling {
    pub temperature:f32,
    pub top_k:usize, // 0 = all allowed tokens
    pub top_p:f64,   // (0, 1]
    pub seed:u64,
}

#[derive(Clone,Copy,Debug)]
pub struct GenerationConfig<'a>{
    pub sampling:Sampling,
    pub max_new_tokens:usize,
    pub eos:Option<usize>,
    pub forbidden:&'a [usize],
    pub budget:usize,
}

#[derive(Clone,Copy,Debug,PartialEq,Eq)]
pub enum StopReason{Eos,TokenLimit,ContextLimit,Cancelled}

#[derive(Debug)]
pub struct Generation {
    pub tokens:Vec<usize>,
    pub prompt_len:usize,
    pub stop:StopReason,
}
impl Generation{
    pub fn generated(&self)->&[usize]{&self.tokens[self.prompt_len..]}
}

struct Rng(u64);
impl Rng{
    // SplitMix64; deterministic, not cryptographic.
    fn unit(&mut self)->f64{
        self.0=self.0.wrapping_add(0x9e3779b97f4a7c15);
        let mut x=self.0;
        x=(x^(x>>30)).wrapping_mul(0xbf58476d1ce4e5b9);
        x=(x^(x>>27)).wrapping_mul(0x94d049bb133111eb);
        ((x^(x>>31))>>11) as f64*(1.0/9007199254740992.0)
    }
}
fn validate_sampling(s:Sampling)->Result<(),Error>{
    if !s.temperature.is_finite() || s.temperature<0.0 ||
        !s.top_p.is_finite() || s.top_p<=0.0 || s.top_p>1.0 {return Err(Error::Shape);}
    Ok(())
}

fn choose(scores:&[f32],s:Sampling,forbidden:&[usize],rng:&mut Rng,budget:usize)->Result<usize,Error>{
    validate_sampling(s)?;
    if scores.iter().any(|v|!v.is_finite()){return Err(Error::NonFinite);}
    let allowed=scores.iter().enumerate().filter(|(i,_)|!forbidden.contains(i));
    if s.temperature==0.0{
        let mut best:Option<(usize,f32)>=None;
        for (i,&v) in allowed {
            if best.map_or(true,|(_,b)|v>b){best=Some((i,v));}
        }
        return best.map(|(i,_)|i).ok_or(Error::Shape);
    }
    let count=allowed.clone().count();
    if count==0{return Err(Error::Shape);}
    if count.checked_mul(size_of::<(usize,f64)>()).ok_or(Error::Budget)?>budget{return Err(Error::Budget);}
    let mut ranked:Vec<(usize,f64)>=Vec::new();
    ranked.try_reserve_exact(count).map_err(|_|Error::Budget)?;
    ranked.extend(allowed.map(|(i,&v)|(i,v as f64)));
    ranked.sort_unstable_by(|a,b|b.1.total_cmp(&a.1).then_with(||a.0.cmp(&b.0)));
    if s.top_k>0{ranked.truncate(s.top_k);}
    let peak=ranked[0].1;
    let mut total=0.0;
    for (_,v) in &mut ranked{*v=((*v-peak)/s.temperature as f64).exp();total+=*v;}
    let cutoff=total*s.top_p;
    let mut mass=0.0;
    let mut keep=0;
    for &(_,w) in &ranked{
        mass+=w;keep+=1;
        if mass>=cutoff{break;}
    }
    let target=rng.unit()*mass;
    let mut cum=0.0;
    for &(id,w) in &ranked[..keep]{
        cum+=w;
        if target<cum{return Ok(id);}
    }
    Ok(ranked[keep-1].0)
}

/// Budget includes the returned token buffer, model activations and sampling scratch.
/// Caller-owned prompt, weights and forbidden slice are excluded.
pub fn generate(
    model:&LanguageModel<'_>,backend:&dyn Backend,prompt:&[usize],config:GenerationConfig<'_>,
    cancelled:&AtomicBool,
)->Result<Generation,Error>{
    validate_sampling(config.sampling)?;
    let vocab=model.vocab_size();
    if prompt.is_empty() || prompt.len()>model.max_context() || prompt.iter().any(|&i|i>=vocab)
        || config.forbidden.iter().any(|&i|i>=vocab)
        || config.eos.is_some_and(|id|id>=vocab || config.forbidden.contains(&id))
        || (0..vocab).all(|id|config.forbidden.contains(&id)){
        return Err(Error::Shape);
    }
    let capacity=prompt.len()+config.max_new_tokens.min(model.max_context()-prompt.len());
    let bytes=capacity.checked_mul(size_of::<usize>()).ok_or(Error::Budget)?;
    if bytes>config.budget{return Err(Error::Budget);}
    let mut tokens=Vec::new();
    tokens.try_reserve_exact(capacity).map_err(|_|Error::Budget)?;
    let work=config.budget.checked_sub(tokens.capacity().checked_mul(size_of::<usize>()).ok_or(Error::Budget)?).ok_or(Error::Budget)?;
    tokens.extend_from_slice(prompt);
    let mut rng=Rng(config.sampling.seed);
    let stop=loop{
        if cancelled.load(Ordering::Relaxed){break StopReason::Cancelled;}
        if tokens.len()-prompt.len()>=config.max_new_tokens{break StopReason::TokenLimit;}
        if tokens.len()>=model.max_context(){break StopReason::ContextLimit;}
        let logits=model.next_logits(backend,&tokens,work)?;
        if cancelled.load(Ordering::Relaxed){break StopReason::Cancelled;}
        let scores=match logits.storage(){Storage::F32(v)=>v,_=>return Err(Error::Shape)};
        if scores.len()!=vocab || logits.shape().dims()!=[1,vocab]{return Err(Error::Shape);}
        let left=work.checked_sub(logits.shape().bytes(4)?).ok_or(Error::Budget)?;
        let id=choose(scores,config.sampling,config.forbidden,&mut rng,left)?;
        tokens.push(id);
        if config.eos==Some(id){break StopReason::Eos;}
    };
    Ok(Generation{tokens,prompt_len:prompt.len(),stop})
}

#[derive(Clone,Copy,Debug)]
pub struct TextConfig{
    pub sampling:Sampling,
    pub max_new_tokens:usize,
    pub budget:usize,
    pub max_output_bytes:usize,
}

#[derive(Debug)]
pub struct GeneratedText{
    pub generation:Generation,
    pub bytes:Vec<u8>,
}
impl GeneratedText{
    /// Partial UTF-8 is possible if decoding stops mid-character.
    pub fn text(&self)->Result<&str,Error>{std::str::from_utf8(&self.bytes).map_err(|_|Error::Shape)}
}

/// Text path: add BOS, prohibit role markers in generated text, stop on EOS.
/// Returns raw bytes to preserve incomplete Unicode at a token/context limit.
pub fn generate_text(
    model:&LanguageModel<'_>,backend:&dyn Backend,tokenizer:&ByteBpe,prompt:&str,
    config:TextConfig,cancelled:&AtomicBool,
)->Result<GeneratedText,Error>{
    if model.vocab_size()!=tokenizer.vocab_size(){return Err(Error::Shape);}
    let mut ids=tokenizer.encode(prompt,model.max_context()-1)?;
    ids.try_reserve_exact(1).map_err(|_|Error::Budget)?;
    ids.insert(0,BOS);
    let prompt_bytes=ids.capacity().checked_mul(size_of::<usize>()).ok_or(Error::Budget)?;
    let budget=config.budget.checked_sub(prompt_bytes).ok_or(Error::Budget)?;
    let generation=generate(model,backend,&ids,GenerationConfig{
        sampling:config.sampling,max_new_tokens:config.max_new_tokens,
        eos:Some(EOS),forbidden:&[BOS,SYSTEM,USER,ASSISTANT,TOOL,PAD],budget,
    },cancelled)?;
    drop(ids);
    let output=generation.generated();
    let output=if output.last()==Some(&EOS){&output[..output.len()-1]}else{output};
    let remaining=config.budget.checked_sub(generation.tokens.capacity().checked_mul(size_of::<usize>()).ok_or(Error::Budget)?).ok_or(Error::Budget)?;
    let bytes=tokenizer.decode_bytes(output,config.max_output_bytes.min(remaining))?;
    Ok(GeneratedText{generation,bytes})
}

#[cfg(test)]
mod tests{
    use super::*;
    use crate::{backend::CpuReference,language::ModelConfig,storage::Tensor,tensor::Shape,transformer::{BlockConfig,BlockWeights}};
    fn t(d:&[usize],v:Vec<f32>)->Tensor{Tensor::from_f32(Shape::new(d).unwrap(),v,1<<20).unwrap()}
    fn greedy()->Sampling{Sampling{temperature:0.,top_k:0,top_p:1.,seed:42}}
    fn cfg()->GenerationConfig<'static>{GenerationConfig{sampling:greedy(),max_new_tokens:8,eos:Some(2),forbidden:&[],budget:4096}}
    fn layer<'a>(s:&'a Tensor,z:&'a Tensor)->BlockWeights<'a>{
        BlockWeights{attention_norm:s,q:z,k:z,v:z,o:z,ffn_norm:s,gate:z,up:z,down:z}
    }
    fn model_cfg(max_context:usize)->ModelConfig{
        ModelConfig{block:BlockConfig{heads:1,epsilon:1e-5},max_context}
    }
    #[test] fn greedy_sampling_ties_and_forbidden(){
        let mut rng=Rng(42);
        assert_eq!(choose(&[5.,5.,4.],greedy(),&[],&mut rng,0).unwrap(),0);
        assert_eq!(choose(&[5.,5.,4.],greedy(),&[0],&mut rng,0).unwrap(),1);
        assert!(matches!(choose(&[1.],greedy(),&[0],&mut rng,0),Err(Error::Shape)));
        assert!(matches!(choose(&[f32::NAN],greedy(),&[],&mut rng,0),Err(Error::NonFinite)));
    }
    #[test] fn seeded_top_k_and_top_p(){
        let s=Sampling{temperature:1.,top_k:2,top_p:1.,seed:7};
        let (mut a,mut b)=(Rng(s.seed),Rng(s.seed));
        let mut seen=[false;2];
        for _ in 0..64{
            let x=choose(&[0.,0.,-50.],s,&[],&mut a,1024).unwrap();
            assert_eq!(x,choose(&[0.,0.,-50.],s,&[],&mut b,1024).unwrap());
            assert!(x<2);seen[x]=true;
        }
        assert_eq!(seen,[true,true]);
        assert_eq!(choose(&[10.,0.,-1.],Sampling{top_p:0.1,..s},&[],&mut a,1024).unwrap(),0);
        assert_eq!(choose(&[f32::MAX,-f32::MAX],s,&[],&mut a,1024).unwrap(),0);
        assert!(matches!(choose(&[1.,2.],s,&[],&mut a,0),Err(Error::Budget)));
    }
    #[test] fn real_model_decode_eos_and_cancellation(){
        let e=t(&[3,2],vec![1.,0.,0.,1.,0.,0.]);let h=t(&[2,3],vec![0.,2.,0.,0.,0.,2.]);
        let s=t(&[2],vec![1.,1.]);let z=t(&[2,2],vec![0.;4]);let layers=[layer(&s,&z)];
        let m=LanguageModel::new(model_cfg(8),&e,&layers,&s,&h).unwrap();
        let cancel=AtomicBool::new(false);
        let g=generate(&m,&CpuReference,&[0],cfg(),&cancel).unwrap();
        assert_eq!(g.generated(),&[1,2]);assert_eq!(g.stop,StopReason::Eos);
        let g=generate(&m,&CpuReference,&[0],GenerationConfig{max_new_tokens:1,..cfg()},&cancel).unwrap();
        assert_eq!(g.generated(),&[1]);assert_eq!(g.stop,StopReason::TokenLimit);
        cancel.store(true,Ordering::Relaxed);
        let g=generate(&m,&CpuReference,&[0],cfg(),&cancel).unwrap();
        assert!(g.generated().is_empty());assert_eq!(g.stop,StopReason::Cancelled);
    }
    #[test] fn context_budget_and_config(){
        let e=t(&[3,2],vec![1.,0.,0.,1.,0.,0.]);let h=t(&[2,3],vec![0.,2.,0.,0.,0.,2.]);
        let s=t(&[2],vec![1.,1.]);let z=t(&[2,2],vec![0.;4]);let layers=[layer(&s,&z)];
        let m=LanguageModel::new(model_cfg(2),&e,&layers,&s,&h).unwrap();let c=AtomicBool::new(false);
        let g=generate(&m,&CpuReference,&[0],cfg(),&c).unwrap();
        assert_eq!(g.generated(),&[1]);assert_eq!(g.stop,StopReason::ContextLimit);
        assert!(matches!(generate(&m,&CpuReference,&[0],GenerationConfig{budget:0,..cfg()},&c),Err(Error::Budget)));
        assert!(matches!(generate(&m,&CpuReference,&[0],GenerationConfig{forbidden:&[2],..cfg()},&c),Err(Error::Shape)));
        assert!(matches!(generate(&m,&CpuReference,&[3],cfg(),&c),Err(Error::Shape)));
        assert!(matches!(generate(&m,&CpuReference,&[0],GenerationConfig{sampling:Sampling{top_p:0.,..greedy()},..cfg()},&c),Err(Error::Shape)));
    }
    #[test] fn text_end_to_end(){
        let tok=ByteBpe::new(&[]).unwrap();let n=tok.vocab_size();
        let mut e=vec![0.;n*2];e[BOS*2]=1.;e[b'A' as usize*2+1]=1.;
        let mut h=vec![0.;2*n];h[b'A' as usize]=2.;h[n+EOS]=2.;h[SYSTEM]=10.;
        let e=t(&[n,2],e);let h=t(&[2,n],h);
        let s=t(&[2],vec![1.,1.]);let z=t(&[2,2],vec![0.;4]);let layers=[layer(&s,&z)];
        let m=LanguageModel::new(model_cfg(8),&e,&layers,&s,&h).unwrap();
        let g=generate_text(&m,&CpuReference,&tok,"",TextConfig{sampling:greedy(),max_new_tokens:5,budget:65536,max_output_bytes:16},&AtomicBool::new(false)).unwrap();
        assert_eq!(g.generation.generated(),&[b'A' as usize,EOS]);
        assert_eq!(g.generation.stop,StopReason::Eos);
        assert_eq!(g.text().unwrap(),"A");
    }
}

/// Cached autoregressive decoding with the same sampling and stop contract.
pub fn generate_incremental(model:&LanguageModel<'_>,backend:&dyn Backend,prompt:&[usize],config:GenerationConfig<'_>,cancelled:&AtomicBool)->Result<Generation,Error>{
    generate_incremental_with(model,backend,prompt,config,cancelled,|_|Ok(()))
}
fn generate_incremental_with(
    model:&LanguageModel<'_>,backend:&dyn Backend,prompt:&[usize],config:GenerationConfig<'_>,
    cancelled:&AtomicBool,mut emit:impl FnMut(usize)->Result<(),Error>,
)->Result<Generation,Error>{
    validate_sampling(config.sampling)?;
    let vocab=model.vocab_size();
    if prompt.is_empty() || prompt.len()>model.max_context() || prompt.iter().any(|&i|i>=vocab)
        || config.forbidden.iter().any(|&i|i>=vocab)
        || config.eos.is_some_and(|id|id>=vocab || config.forbidden.contains(&id))
        || (0..vocab).all(|id|config.forbidden.contains(&id)){
        return Err(Error::Shape);
    }
    let capacity=prompt.len()+config.max_new_tokens.min(model.max_context()-prompt.len());
    let bytes=capacity.checked_mul(size_of::<usize>()).ok_or(Error::Budget)?;
    if bytes>config.budget{return Err(Error::Budget);}
    let mut tokens=Vec::new();
    tokens.try_reserve_exact(capacity).map_err(|_|Error::Budget)?;
    let work=config.budget.checked_sub(tokens.capacity().checked_mul(size_of::<usize>()).ok_or(Error::Budget)?).ok_or(Error::Budget)?;
    tokens.extend_from_slice(prompt);
    let mut rng=Rng(config.sampling.seed);
    let mut session=None;
    let stop=loop{
        if cancelled.load(Ordering::Relaxed){break StopReason::Cancelled;}
        if tokens.len()-prompt.len()>=config.max_new_tokens{break StopReason::TokenLimit;}
        if tokens.len()>=model.max_context(){break StopReason::ContextLimit;}
        if session.is_none(){session=Some(model.session(capacity,work)?);}
        let s=session.as_mut().ok_or(Error::Shape)?;
        let mut last=None;
        while s.len()<tokens.len(){
            if cancelled.load(Ordering::Relaxed){break;}
            drop(last.take());
            last=Some(s.step(backend,tokens[s.len()])?);
        }
        if cancelled.load(Ordering::Relaxed){break StopReason::Cancelled;}
        let logits=last.ok_or(Error::Shape)?;
        if cancelled.load(Ordering::Relaxed){break StopReason::Cancelled;}
        let scores=match logits.storage(){Storage::F32(v)=>v,_=>return Err(Error::Shape)};
        if scores.len()!=vocab || logits.shape().dims()!=[1,vocab]{return Err(Error::Shape);}
        let left=session.as_ref().ok_or(Error::Shape)?.scratch_budget().checked_sub(logits.shape().bytes(4)?).ok_or(Error::Budget)?;
        let id=choose(scores,config.sampling,config.forbidden,&mut rng,left)?;
        tokens.push(id);
        emit(id)?;
        if config.eos==Some(id){break StopReason::Eos;}
    };
    Ok(Generation{tokens,prompt_len:prompt.len(),stop})
}

#[cfg(test)]
mod incremental_tests{
    use super::*;
    use crate::{backend::CpuReference,language::ModelConfig,storage::Tensor,tensor::Shape,transformer::{BlockConfig,BlockWeights}};
    #[test]fn cached_matches_reference(){
        let t=|d:&[usize],v:Vec<f32>|Tensor::from_f32(Shape::new(d).unwrap(),v,4096).unwrap();
        let e=t(&[3,2],vec![1.,0.,0.,1.,0.,0.]);let h=t(&[2,3],vec![0.,2.,0.,0.,0.,2.]);
        let s=t(&[2],vec![1.,1.]);let z=t(&[2,2],vec![0.;4]);
        let layers=[BlockWeights{attention_norm:&s,q:&z,k:&z,v:&z,o:&z,ffn_norm:&s,gate:&z,up:&z,down:&z}];
        let m=LanguageModel::new(ModelConfig{block:BlockConfig{heads:1,epsilon:1e-5},max_context:8},&e,&layers,&s,&h).unwrap();
        let c=AtomicBool::new(false);
        for temperature in [0.,1.]{
            let cfg=GenerationConfig{sampling:Sampling{temperature,top_k:1,top_p:1.,seed:42},max_new_tokens:5,eos:Some(2),forbidden:&[],budget:4096};
            for prompt in [&[0][..],&[0,1][..]]{
                let a=generate(&m,&CpuReference,prompt,cfg,&c).unwrap();
                let b=generate_incremental(&m,&CpuReference,prompt,cfg,&c).unwrap();
                assert_eq!(a.tokens,b.tokens);assert_eq!(a.stop,b.stop);
            }
            assert!(generate_incremental(&m,&CpuReference,&[0],GenerationConfig{budget:0,..cfg},&c).is_err());
            c.store(true,Ordering::Relaxed);
            assert_eq!(generate_incremental(&m,&CpuReference,&[0],cfg,&c).unwrap().stop,StopReason::Cancelled);
            c.store(false,Ordering::Relaxed);
        }
    }
}

#[derive(Default)]
struct Utf8Stream { pending:[u8;4], len:usize }
impl Utf8Stream {
    fn push(&mut self,bytes:&[u8],emit:&mut impl FnMut(&str)->Result<(),Error>)->Result<(),Error>{
        for &byte in bytes {
            if self.len==4{return Err(Error::Shape);}
            self.pending[self.len]=byte;self.len+=1;
            match std::str::from_utf8(&self.pending[..self.len]){
                Ok(text)=>{emit(text)?;self.len=0;}
                Err(e) if e.error_len().is_none()=>{},
                Err(_)=>return Err(Error::Shape),
            }
        }
        Ok(())
    }
}
/// Emits complete UTF-8 scalars only. Invalid UTF-8 is an error.
/// At a token/context limit an incomplete final scalar is reported separately.
/// Already emitted text cannot be rolled back on error.
pub fn stream_text(model:&LanguageModel<'_>,backend:&dyn Backend,tokenizer:&ByteBpe,prompt:&str,
    config:TextConfig,cancelled:&AtomicBool,mut emit:impl FnMut(&str)->Result<(),Error>
)->Result<(Generation,usize),Error>{
    if model.vocab_size()!=tokenizer.vocab_size(){return Err(Error::Shape);}
    let mut ids=tokenizer.encode(prompt,model.max_context()-1)?;
    ids.try_reserve_exact(1).map_err(|_|Error::Budget)?;ids.insert(0,BOS);
    stream_ids(model,backend,tokenizer,&ids,config,cancelled,emit)
}
fn stream_ids(model:&LanguageModel<'_>,backend:&dyn Backend,tokenizer:&ByteBpe,ids:&[usize],
    config:TextConfig,cancelled:&AtomicBool,mut emit:impl FnMut(&str)->Result<(),Error>
)->Result<(Generation,usize),Error>{
    let prompt_bytes=ids.len().checked_mul(size_of::<usize>()).ok_or(Error::Budget)?;
    // Reserve the maximum per-token decode allocation separately from model scratch.
    let budget=config.budget.checked_sub(prompt_bytes).and_then(|b|b.checked_sub(config.max_output_bytes)).ok_or(Error::Budget)?;
    let mut utf8=Utf8Stream::default();let mut used=0usize;
    let generation=generate_incremental_with(model,backend,ids,GenerationConfig{
        sampling:config.sampling,max_new_tokens:config.max_new_tokens,eos:Some(EOS),
        forbidden:&[BOS,SYSTEM,USER,ASSISTANT,TOOL,PAD],budget,
    },cancelled,|id|{
        if id==EOS{return Ok(());}
        let bytes=tokenizer.decode_bytes(&[id],config.max_output_bytes-used)?;
        used=used.checked_add(bytes.len()).filter(|&n|n<=config.max_output_bytes).ok_or(Error::Budget)?;
        utf8.push(&bytes,&mut emit)
    })?;
    Ok((generation,utf8.len))
}
#[cfg(test)]
mod stream_tests{
    use super::*;
    #[test]fn split_unicode(){
        let mut s=Utf8Stream::default();let mut out=String::new();
        for b in "Привет 🌍".bytes(){s.push(&[b],&mut |x|{out.push_str(x);Ok(())}).unwrap();}
        assert_eq!(out,"Привет 🌍");assert_eq!(s.len,0);
    }
    #[test]fn incomplete_and_invalid(){
        let mut s=Utf8Stream::default();
        s.push(&[0xd0],&mut |_|panic!("partial scalar")).unwrap();assert_eq!(s.len,1);
        assert!(s.push(&[0x20],&mut |_|Ok(())).is_err());
    }
    #[test]fn callback_error(){
        assert!(matches!(Utf8Stream::default().push(b"A",&mut |_|Err(Error::Budget)),Err(Error::Budget)));
    }
}

#[derive(Clone,Copy,Debug)]
pub struct Turn<'a>{pub user:&'a str,pub assistant:&'a str}
/// Keep the system instruction and current user message; retain newest complete
/// historical turns that fit. Control tokens are inserted only by this template.
pub fn dialogue_prompt(tokenizer:&ByteBpe,system:&str,history:&[Turn<'_>],user:&str,limit:usize)->Result<Vec<usize>,Error>{
    if limit<6 || user.is_empty(){return Err(Error::Shape);}
    let sys=tokenizer.encode(system,limit-6)?;
    let left=limit.checked_sub(6+sys.len()).ok_or(Error::Budget)?;
    let current=tokenizer.encode(user,left)?;
    let mut remaining=left.checked_sub(current.len()).ok_or(Error::Budget)?;
    let mut selected=Vec::new();
    for turn in history.iter().rev(){
        if remaining<4{break;}
        let u=match tokenizer.encode(turn.user,remaining-4){Ok(x)=>x,Err(Error::Budget)=>break,Err(e)=>return Err(e)};
        let a=match tokenizer.encode(turn.assistant,remaining-4-u.len()){Ok(x)=>x,Err(Error::Budget)=>break,Err(e)=>return Err(e)};
        remaining-=4+u.len()+a.len();
        selected.push((u,a));
    }
    let mut ids=Vec::new();
    ids.try_reserve_exact(limit-remaining).map_err(|_|Error::Budget)?;
    ids.extend([BOS,SYSTEM]);ids.extend(sys);ids.push(EOS);
    for (u,a) in selected.into_iter().rev(){
        ids.push(USER);ids.extend(u);ids.push(EOS);
        ids.push(ASSISTANT);ids.extend(a);ids.push(EOS);
    }
    ids.push(USER);ids.extend(current);ids.extend([EOS,ASSISTANT]);
    Ok(ids)
}
/// Streaming conversation using caller-owned history. Reserve generation space
/// before selecting history; no persistent state is modified.
pub fn stream_dialogue(model:&LanguageModel<'_>,backend:&dyn Backend,tokenizer:&ByteBpe,
    system:&str,history:&[Turn<'_>],user:&str,config:TextConfig,cancelled:&AtomicBool,
    emit:impl FnMut(&str)->Result<(),Error>)->Result<(Generation,usize),Error>{
    if model.vocab_size()!=tokenizer.vocab_size(){return Err(Error::Shape);}
    let limit=model.max_context().checked_sub(config.max_new_tokens).ok_or(Error::Budget)?;
    if limit.checked_mul(size_of::<usize>()*3).ok_or(Error::Budget)?>config.budget{return Err(Error::Budget);}
    let ids=dialogue_prompt(tokenizer,system,history,user,limit)?;
    stream_ids(model,backend,tokenizer,&ids,config,cancelled,emit)
}
#[cfg(test)]
mod dialogue_tests{
    use super::*;
    #[test]fn roles_and_unicode(){
        let t=ByteBpe::new(&[]).unwrap();
        let ids=dialogue_prompt(&t,"S",&[],"Я",32).unwrap();
        assert_eq!(ids,vec![BOS,SYSTEM,83,EOS,USER,208,175,EOS,ASSISTANT]);
    }
    #[test]fn newest_complete_turn(){
        let t=ByteBpe::new(&[]).unwrap();
        let h=[Turn{user:"a",assistant:"b"},Turn{user:"c",assistant:"d"}];
        let ids=dialogue_prompt(&t,"s",&h,"u",14).unwrap();
        assert_eq!(ids,vec![BOS,SYSTEM,115,EOS,USER,99,EOS,ASSISTANT,100,EOS,USER,117,EOS,ASSISTANT]);
    }
    #[test]fn required_context(){
        let t=ByteBpe::new(&[]).unwrap();
        assert!(dialogue_prompt(&t,"system",&[],"user",7).is_err());
    }
}


 /// Owned, bounded dialogue history. Disk persistence is a separate layer.
pub struct DialogueSession {
    system:String,
    history:std::collections::VecDeque<(String,String)>,
    max_turns:usize,
    max_bytes:usize,
    used:usize,
}
impl DialogueSession {
    pub fn new(system:&str,max_turns:usize,max_bytes:usize)->Result<Self,Error>{
        if max_turns==0 || max_turns>4096 || system.len()>max_bytes{return Err(Error::Budget);}
        Ok(Self{system:system.to_owned(),history:Default::default(),max_turns,max_bytes,used:system.len()})
    }
    pub fn len(&self)->usize{self.history.len()}
    pub fn is_empty(&self)->bool{self.history.is_empty()}
    pub fn clear(&mut self){self.history.clear();self.used=self.system.len();}
    pub fn history(&self)->impl Iterator<Item=Turn<'_>>{
        self.history.iter().map(|(u,a)|Turn{user:u,assistant:a})
    }
    pub fn record(&mut self,user:&str,assistant:&str)->Result<(),Error>{
        if user.is_empty(){return Err(Error::Shape);}
        let n=user.len().checked_add(assistant.len()).ok_or(Error::Budget)?;
        if n>self.max_bytes-self.system.len(){return Err(Error::Budget);}
        self.history.try_reserve(1).map_err(|_|Error::Budget)?;
        let mut u=String::new();u.try_reserve_exact(user.len()).map_err(|_|Error::Budget)?;u.push_str(user);
        let mut a=String::new();a.try_reserve_exact(assistant.len()).map_err(|_|Error::Budget)?;a.push_str(assistant);
        while self.history.len()>=self.max_turns || n>self.max_bytes-self.used{
            let (u,a)=self.history.pop_front().ok_or(Error::Budget)?;
            self.used-=u.len()+a.len();
        }
        self.history.push_back((u,a));self.used+=n;Ok(())
    }
    /// Commit only complete, non-cancelled generation. Emitted text is provisional.
    pub fn respond(&mut self,model:&LanguageModel<'_>,backend:&dyn Backend,tokenizer:&ByteBpe,
        user:&str,config:TextConfig,cancelled:&AtomicBool,mut emit:impl FnMut(&str)->Result<(),Error>
    )->Result<(Generation,usize),Error>{
        let available=self.max_bytes-self.system.len();
        if user.is_empty(){return Err(Error::Shape);}
        if user.len()>available || config.max_output_bytes>available-user.len(){return Err(Error::Budget);}
        let mut answer=String::new();
        answer.try_reserve_exact(config.max_output_bytes).map_err(|_|Error::Budget)?;
        let mut turns=Vec::new();
        turns.try_reserve_exact(self.len()).map_err(|_|Error::Budget)?;
        turns.extend(self.history());
        let overhead=answer.capacity().checked_add(turns.capacity().checked_mul(size_of::<Turn<'_>>()).ok_or(Error::Budget)?).ok_or(Error::Budget)?;
        let config=TextConfig{budget:config.budget.checked_sub(overhead).ok_or(Error::Budget)?,..config};
        let result=stream_dialogue(model,backend,tokenizer,&self.system,&turns,user,config,cancelled,|s|{
            emit(s)?;answer.push_str(s);Ok(())
        })?;
        drop(turns);
        if result.1==0 && result.0.stop!=StopReason::Cancelled && !cancelled.load(Ordering::Relaxed){
            self.record(user,&answer)?;
        }
        Ok(result)
    }
}
#[cfg(test)]
mod session_history_tests{
    use super::*;
    #[test]fn bounded_unicode_history(){
        let mut s=DialogueSession::new("S",2,12).unwrap();
        s.record("a","b").unwrap();s.record("c","d").unwrap();s.record("Я","да").unwrap();
        assert_eq!(s.len(),2);assert_eq!(s.history().next().unwrap().user,"c");
        s.record("1234567890","x").unwrap();assert_eq!(s.len(),1);
        s.clear();assert!(s.is_empty());assert_eq!(s.used,1);
    }
    #[test]fn rejected_turn_preserves_history(){
        let mut s=DialogueSession::new("S",2,8).unwrap();
        s.record("a","b").unwrap();
        assert!(s.record("","x").is_err());assert!(s.record("12345678","").is_err());
        assert_eq!(s.history().next().unwrap().assistant,"b");assert_eq!(s.used,3);
    }
}


/// Versioned local dialogue snapshots. Payload limits are supplied by the caller.
impl DialogueSession {
    pub fn save(&self,path:&std::path::Path)->std::io::Result<()>{
        use std::io::Write;
        crate::checkpoint::atomic_save(path,|w|{
            w.write_all(b"JRVDL001")?;
            w.write_all(&(self.len() as u64).to_le_bytes())?;
            fn field(w:&mut impl Write,s:&str)->std::io::Result<()>{
                w.write_all(&(s.len() as u64).to_le_bytes())?;
                w.write_all(s.as_bytes())
            }
            field(w,&self.system)?;
            for (u,a) in &self.history{field(w,u)?;field(w,a)?;}
            Ok(())
        })
    }
    pub fn load(path:&std::path::Path,max_turns:usize,max_bytes:usize)->std::io::Result<Self>{
        Self::read_snapshot(&mut std::io::BufReader::new(std::fs::File::open(path)?),max_turns,max_bytes)
    }
    fn read_snapshot(r:&mut impl std::io::Read,max_turns:usize,max_bytes:usize)->std::io::Result<Self>{
        use std::io::{Error as Io,ErrorKind};
        fn invalid()->Io{Io::new(ErrorKind::InvalidData,"invalid dialogue snapshot")}
        fn number(r:&mut impl std::io::Read)->std::io::Result<usize>{
            let mut b=[0;8];r.read_exact(&mut b)?;
            usize::try_from(u64::from_le_bytes(b)).map_err(|_|invalid())
        }
        fn field(r:&mut impl std::io::Read,left:&mut usize)->std::io::Result<String>{
            let n=number(r)?;
            *left=left.checked_sub(n).ok_or_else(invalid)?;
            let mut b=Vec::new();b.try_reserve_exact(n).map_err(|_|invalid())?;
            b.resize(n,0);r.read_exact(&mut b)?;
            String::from_utf8(b).map_err(|_|invalid())
        }
        if max_turns==0 || max_turns>4096{return Err(invalid());}
        let mut magic=[0;8];r.read_exact(&mut magic)?;
        if &magic!=b"JRVDL001"{return Err(invalid());}
        let count=number(r)?;
        if count>max_turns{return Err(invalid());}
        let mut left=max_bytes;
        let system=field(r,&mut left)?;
        let mut s=Self{used:system.len(),system,history:Default::default(),max_turns,max_bytes};
        s.history.try_reserve_exact(count).map_err(|_|invalid())?;
        for _ in 0..count{
            let u=field(r,&mut left)?;let a=field(r,&mut left)?;
            if u.is_empty(){return Err(invalid());}
            s.history.push_back((u,a));
        }
        s.used=max_bytes-left;
        let mut tail=[0;1];if r.read(&mut tail)?!=0{return Err(invalid());}
        Ok(s)
    }
}
#[cfg(test)]
mod dialogue_snapshot_tests{
    use super::*;
    fn sample()->Vec<u8>{
        let mut b=b"JRVDL001".to_vec();b.extend(1u64.to_le_bytes());
        for s in ["Система","Привет","Ответ"]{b.extend((s.len() as u64).to_le_bytes());b.extend(s.as_bytes());}
        b
    }
    #[test]fn restore_unicode_and_limits(){
        let b=sample();let s=DialogueSession::read_snapshot(&mut &b[..],2,128).unwrap();
        assert_eq!(s.system,"Система");assert_eq!(s.history().next().unwrap().assistant,"Ответ");
        assert!(DialogueSession::read_snapshot(&mut &b[..],2,1).is_err());
    }
    #[test]fn reject_malformed(){
        let b=sample();
        for n in 0..b.len(){assert!(DialogueSession::read_snapshot(&mut &b[..n],2,128).is_err());}
        let mut extra=b.clone();extra.push(0);
        assert!(DialogueSession::read_snapshot(&mut &extra[..],2,128).is_err());
        let mut bad=b;bad[24]=255;
        assert!(DialogueSession::read_snapshot(&mut &bad[..],2,128).is_err());
    }
    #[test]fn disk_roundtrip(){
        let p=std::env::temp_dir().join(format!("jarvis-dialogue-{}-snapshot",std::process::id()));
        let mut s=DialogueSession::new("system",2,128).unwrap();
        s.record("Привет","Мир").unwrap();s.save(&p).unwrap();
        let t=DialogueSession::load(&p,2,128).unwrap();
        assert_eq!(t.history().next().unwrap().user,"Привет");
        s.clear();s.save(&p).unwrap();
        assert!(DialogueSession::load(&p,2,128).unwrap().is_empty());
        std::fs::remove_file(p).unwrap();
    }
}
