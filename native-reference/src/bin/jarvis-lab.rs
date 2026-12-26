#![forbid(unsafe_code)]
use std::{io::{self,Read,Write},net::{TcpListener,TcpStream},time::Duration};
use jarvis_native_reference::{parameters::{DecoderLayout,DType},checkpoint,inference::ResidentModel,backend::CpuReference,initializer::Init,generation::{Sampling,TextConfig},tokenizer::ByteBpe};
use std::sync::atomic::AtomicBool;
const PAGE:&str=r#"<!doctype html><html lang="ru"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>JARVIS LAB</title><style>body{background:#101820;color:#d9e8ef;font:16px system-ui;max-width:720px;margin:40px auto;padding:20px}h1{color:#65d5ff}pre{white-space:pre-wrap;overflow-wrap:anywhere;background:#192934;padding:20px;border-radius:12px}button{padding:12px;border:0;border-radius:8px;background:#65d5ff;color:#101820}</style><h1>JARVIS LAB</h1><p>Native Rust · System Diagnostics</p><h2>JARVIS — обученная модель</h2><p>Экспериментальный чат, без памяти диалога.</p><input id="chatprompt" maxlength="512" placeholder="Напиши Джарвису"><button id="chat">Отправить</button><pre id="chatlog"></pre><pre id="status">Проверка...</pre><button id="refresh">Обновить диагностику</button><p>Экспериментальная генерация: веса случайные, осмысленных ответов пока нет.</p><input id="prompt" maxlength="64" placeholder="Введите текст"><button id="send">Тест ядра</button><pre id="answer"></pre><button id="train">Тест обучения (12 шагов)</button><pre id="training"></pre><label>Эпохи <input id="epochs" type="number" min="1" max="100" value="30"></label><button id="trial">Русский диалог: эксперимент</button><pre id="trialresult"></pre><script>document.getElementById("chat").onclick=async()=>{const b=document.getElementById("chat"),p=document.getElementById("chatprompt"),a=document.getElementById("chatlog");const q=p.value;if(!q.trim())return;b.disabled=true;try{const hex=Array.from(new TextEncoder().encode(q),x=>x.toString(16).padStart(2,"0")).join("");const r=await fetch("/api/chat/"+hex,{cache:"no-store"});const answer=await r.text();a.textContent=(a.textContent+"\nВы: "+q+"\n"+(r.ok?"JARVIS: ":"FAIL: ")+answer+"\n").slice(-16000);p.value=""}catch(e){a.textContent=e.message}finally{b.disabled=false}};async function refresh(){try{const r=await fetch('/api/status',{cache:'no-store'});if(!r.ok)throw Error(r.status);document.getElementById('status').textContent=JSON.stringify(await r.json(),null,2)}catch(e){document.getElementById('status').textContent='FAIL: '+e.message}}document.getElementById('refresh').onclick=refresh;refresh();document.getElementById("send").onclick=async()=>{const a=document.getElementById("answer");try{const bytes=new TextEncoder().encode(document.getElementById("prompt").value);const hex=Array.from(bytes,b=>b.toString(16).padStart(2,"0")).join("");const r=await fetch("/api/generate/"+hex);a.textContent=await r.text()}catch(e){a.textContent=e.message}};document.getElementById("train").onclick=async()=>{const b=document.getElementById("train"),a=document.getElementById("training");b.disabled=true;a.textContent="Обучение...";try{a.textContent=await (await fetch("/api/training-test",{cache:"no-store"})).text()}catch(e){a.textContent=e.message}finally{b.disabled=false}};document.getElementById("trial").onclick=async()=>{const b=document.getElementById("trial"),a=document.getElementById("trialresult");b.disabled=true;a.textContent="Обучение...";try{a.textContent=await (await fetch("/api/dialogue-trial/"+encodeURIComponent(document.getElementById("epochs").value),{cache:"no-store"})).text()}catch(e){a.textContent=e.message}finally{b.disabled=false}}</script></html>"#;
fn experiment(hex:&str)->Result<String,String>{
    if hex.len()>128 || hex.len()%2!=0 || !hex.bytes().all(|b|b.is_ascii_hexdigit()){return Err("Invalid prompt".into());}
    let bytes=(0..hex.len()).step_by(2).map(|i|u8::from_str_radix(&hex[i..i+2],16)).collect::<Result<Vec<_>,_>>().map_err(|e|e.to_string())?;
    let prompt=String::from_utf8(bytes).map_err(|e|e.to_string())?;
    let tok=ByteBpe::new(&[]).map_err(|e|format!("{e:?}"))?;
    let layout=DecoderLayout{vocab:tok.vocab_size() as u64,hidden:16,heads:2,layers:1,ff:32};
    let reg=layout.registry(DType::F32,u64::MAX).map_err(|e|format!("{e:?}"))?;
    let mut data=Vec::new();
    checkpoint::save_initialized(&mut data,&reg,4096,42,|name|if name.ends_with("norm"){Init::One}else{Init::Normal{std:0.02}}).map_err(|e|e.to_string())?;
    let model=ResidentModel::load(&mut &data[..],layout,4096,8*1024*1024).map_err(|e|format!("{e:?}"))?;
    let t=model.generate_text(&CpuReference,&tok,&prompt,96,TextConfig{sampling:Sampling{temperature:0.,top_k:0,top_p:1.,seed:42},max_new_tokens:8,budget:8*1024*1024,max_output_bytes:64},&AtomicBool::new(false)).map_err(|e|format!("{e:?}"))?;
    Ok(format!("PASS: native inference\nUNTRAINED MODEL\nTokens: {:?}\nBytes: {:?}\nText (lossy): {:?}",t.generation.generated(),t.bytes,String::from_utf8_lossy(&t.bytes)))
}
fn training_experiment(path:Option<&std::path::Path>)->Result<String,jarvis_native_reference::Error>{
    use jarvis_native_reference::{training::{FullModelTrainer,AdamWConfig},language::ModelConfig,transformer::BlockConfig,storage::Tensor,tensor::Shape,initializer::{fill_decoder},Error};
    const B:usize=8*1024*1024;
    let layout=DecoderLayout{vocab:263,hidden:8,heads:2,layers:1,ff:16};
    let reg=layout.registry(DType::F32,B as u64).map_err(|_|Error::Shape)?;
    let names=["embedding","layers.0000.attention_norm","layers.0000.q","layers.0000.k","layers.0000.v","layers.0000.o","layers.0000.ffn_norm","layers.0000.gate","layers.0000.up","layers.0000.down","final_norm","head"];
    let mut weights=Vec::new();
    for name in names{
        let p=reg.get(name).ok_or(Error::Shape)?;
        let mut v=vec![0.;p.elements as usize];
        fill_decoder(&reg,name,42,0,&mut v).map_err(|_|Error::Shape)?;
        let dims=p.shape.iter().map(|&x|x as usize).collect::<Vec<_>>();
        weights.push(Tensor::from_f32(Shape::new(&dims)?,v,B)?);
    }
    let mut trainer=FullModelTrainer::new(ModelConfig{block:BlockConfig{heads:2,epsilon:1e-5},max_context:32},weights,AdamWConfig{learning_rate:0.01,beta1:0.9,beta2:0.999,epsilon:1e-8,weight_decay:0.,clip_norm:Some(1.)},B)?;
    let ids=[256,65,66,65];let targets=[Some(65),Some(66),Some(65),Some(257)];
    let before=trainer.evaluate(&ids,&targets,B)?.loss;
    for _ in 0..12{trainer.step(&ids,&targets,B)?;}
    let after=trainer.evaluate(&ids,&targets,B)?.loss;
    let mut persistence=String::from("Synthetic training only; weights not saved");
    if let Some(path)=path{
        if after>=before{return Err(Error::Shape);}
        trainer.save_checkpoint(path,B).map_err(|_|Error::Shape)?;
        let restored=FullModelTrainer::load_checkpoint(path,B,B).map_err(|_|Error::Shape)?;
        let loss=restored.evaluate(&ids,&targets,B)?.loss;
        if restored.steps()!=trainer.steps() || loss.to_bits()!=after.to_bits(){return Err(Error::Shape);}
        persistence=format!("PASS: checkpoint restored; steps={}, loss={:.6}",restored.steps(),loss);
    }
    Ok(format!("{}: native training\nParameters: {}\nSteps: {}\nLoss before: {:.6}\nLoss after: {:.6}\n{persistence}",if after<before{"PASS"}else{"FAIL"},trainer.parameter_count(),trainer.steps(),before,after))
}
fn resume_training(input:&std::path::Path,output:&std::path::Path)->io::Result<String>{
    use jarvis_native_reference::training::FullModelTrainer;
    const B:usize=8*1024*1024;
    let err=|e:jarvis_native_reference::Error|io::Error::other(format!("{e:?}"));
    let mut trainer=FullModelTrainer::load_checkpoint(input,B,B).map_err(|e|io::Error::other(format!("{e:?}")))?;
    let ids=[256,65,66,65];let targets=[Some(65),Some(66),Some(65),Some(257)];
    let start=trainer.steps();
    let before=trainer.evaluate(&ids,&targets,B).map_err(err)?.loss;
    for _ in 0..12{trainer.step(&ids,&targets,B).map_err(err)?;}
    let after=trainer.evaluate(&ids,&targets,B).map_err(err)?.loss;
    trainer.save_checkpoint(output,B).map_err(|e|io::Error::other(format!("{e:?}")))?;
    let restored=FullModelTrainer::load_checkpoint(output,B,B).map_err(|e|io::Error::other(format!("{e:?}")))?;
    if restored.steps()!=trainer.steps() || restored.evaluate(&ids,&targets,B).map_err(err)?.loss.to_bits()!=after.to_bits(){
        return Err(io::Error::other("Checkpoint verification failed"));
    }
    Ok(format!("PASS: resumed checkpoint; steps {} -> {}; loss {:.6} -> {:.6}",start,restored.steps(),before,after))
}
fn trained_generate(path:&std::path::Path,prompt:&str)->io::Result<String>{
    use jarvis_native_reference::{training::FullModelTrainer,generation::generate_text};
    const B:usize=8*1024*1024;
    let err=|e:jarvis_native_reference::Error|io::Error::other(format!("{e:?}"));
    if prompt.len()>64{return Err(io::Error::other("Prompt too long"));}
    let trainer=FullModelTrainer::load_checkpoint(path,B,B).map_err(|e|io::Error::other(format!("{e:?}")))?;
    let tok=ByteBpe::new(&[]).map_err(err)?;
    let result=trainer.with_model(|model|generate_text(model,&CpuReference,&tok,prompt,
        TextConfig{sampling:Sampling{temperature:0.,top_k:0,top_p:1.,seed:42},max_new_tokens:8,budget:B,max_output_bytes:64},
        &AtomicBool::new(false))).map_err(err)?;
    Ok(format!("PASS: checkpoint inference\nTraining steps: {}\nTokens: {:?}\nText (lossy): {:?}",trainer.steps(),result.generation.generated(),String::from_utf8_lossy(&result.bytes)))
}
// Byte-level tokenizer (no merges): validate UTF-8 incrementally and preserve
// next-token targets across bounded training windows.
fn stream_corpus(mut reader:impl Read,mut emit:impl FnMut(&[usize],&[Option<usize>])->io::Result<()>)->io::Result<u64>{
    let mut buf=[0u8;8192];
    let mut pending=Vec::with_capacity(4);
    let mut ids=vec![256usize];
    let mut total=0u64;
    let mut push=|id:usize|->io::Result<()>{
        ids.push(id);
        if ids.len()==17{
            let targets=ids[1..].iter().copied().map(Some).collect::<Vec<_>>();
            emit(&ids[..16],&targets)?;
            ids.clear();ids.push(id);
        }
        Ok(())
    };
    loop{
        let n=reader.read(&mut buf)?;
        if n==0{break;}
        total=total.checked_add(n as u64).ok_or_else(||io::Error::other("Corpus size overflow"))?;
        for &byte in &buf[..n]{
            pending.push(byte);
            match std::str::from_utf8(&pending){
                Ok(_)=>{for &v in &pending{push(v as usize)?;}pending.clear();}
                Err(e) if e.error_len().is_none() && pending.len()<4=>{},
                Err(_)=>return Err(io::Error::other("Invalid UTF-8 corpus")),
            }
        }
    }
    if total==0 || !pending.is_empty(){return Err(io::Error::other("Empty or incomplete UTF-8 corpus"));}
    push(257)?;
    drop(push);
    if ids.len()>1{
        let targets=ids[1..].iter().copied().map(Some).collect::<Vec<_>>();
        emit(&ids[..ids.len()-1],&targets)?;
    }
    Ok(total)
}
fn train_text(input:&std::path::Path,corpus:&std::path::Path,output:&std::path::Path)->io::Result<String>{
    use jarvis_native_reference::training::FullModelTrainer;
    const B:usize=8*1024*1024;
    let err=|e:jarvis_native_reference::Error|io::Error::other(format!("{e:?}"));
    let mut trainer=FullModelTrainer::load_checkpoint(input,B,B).map_err(|e|io::Error::other(format!("{e:?}")))?;
    let start=trainer.steps();
    let mut loss=0.0f64;
    let mut count=0u64;
    let bytes=stream_corpus(std::fs::File::open(corpus)?,|ids,targets|{
        loss+=trainer.step(ids,targets,B).map_err(err)?.metrics.loss as f64;
        count+=1;
        Ok(())
    })?;
    trainer.save_checkpoint(output,B).map_err(|e|io::Error::other(format!("{e:?}")))?;
    let restored=FullModelTrainer::load_checkpoint(output,B,B).map_err(|e|io::Error::other(format!("{e:?}")))?;
    if restored.steps()!=trainer.steps(){return Err(io::Error::other("Checkpoint step mismatch"));}
    Ok(format!("PASS: text training; bytes={}; steps {} -> {}; mean window loss={:.6}",bytes,start,restored.steps(),loss/count as f64))
}
// Explicit train/validation directories; deterministic order, no symlinks.
fn dataset_files(root:&std::path::Path)->io::Result<Vec<std::path::PathBuf>>{
    if !std::fs::symlink_metadata(root)?.file_type().is_dir(){return Err(io::Error::other("Expected directory"));}
    let mut files=Vec::new();
    for entry in std::fs::read_dir(root)?{
        let entry=entry?;
        if entry.file_type()?.is_file() && entry.path().extension().is_some_and(|x|x=="txt"){
            if files.len()>=10000{return Err(io::Error::other("Too many files"));}
            files.push(entry.path());
        }
    }
    files.sort();
    if files.is_empty(){return Err(io::Error::other("Empty dataset"));}
    Ok(files)
}
#[derive(Default,Debug)]
struct DatasetStats{files:u64,bytes:u64,windows:u64,targets:u64}
fn scan_dataset(files:&[std::path::PathBuf],mut emit:impl FnMut(&[usize],&[Option<usize>])->io::Result<()>)->io::Result<DatasetStats>{
    let mut s=DatasetStats::default();
    for path in files{
        let bytes=stream_corpus(std::fs::File::open(path)?,|ids,targets|{
            emit(ids,targets)?;
            s.windows=s.windows.checked_add(1).ok_or_else(||io::Error::other("Window overflow"))?;
            s.targets=s.targets.checked_add(targets.len() as u64).ok_or_else(||io::Error::other("Target overflow"))?;
            Ok(())
        })?;
        s.bytes=s.bytes.checked_add(bytes).ok_or_else(||io::Error::other("Byte overflow"))?;
        s.files+=1;
    }
    Ok(s)
}
fn train_dataset(input:&std::path::Path,root:&std::path::Path,output:&std::path::Path)->io::Result<String>{
    use jarvis_native_reference::training::FullModelTrainer;
    const B:usize=8*1024*1024;
    let err=|e:jarvis_native_reference::Error|io::Error::other(format!("{e:?}"));
    let train=dataset_files(&root.join("train"))?;
    let validation=dataset_files(&root.join("validation"))?;
    let ts=scan_dataset(&train,|_,_|Ok(()))?;
    let vs=scan_dataset(&validation,|_,_|Ok(()))?;
    let mut trainer=FullModelTrainer::load_checkpoint(input,B,B).map_err(|e|io::Error::other(format!("{e:?}")))?;
    let evaluate=|t:&FullModelTrainer|->io::Result<f64>{
        let mut sum=0.;
        let s=scan_dataset(&validation,|ids,targets|{
            sum+=t.evaluate(ids,targets,B).map_err(err)?.loss as f64*targets.len() as f64;
            Ok(())
        })?;
        Ok(sum/s.targets as f64)
    };
    let before=evaluate(&trainer)?;
    let start=trainer.steps();
    scan_dataset(&train,|ids,targets|{trainer.step(ids,targets,B).map_err(err)?;Ok(())})?;
    let after=evaluate(&trainer)?;
    trainer.save_checkpoint(output,B).map_err(|e|io::Error::other(format!("{e:?}")))?;
    let restored=FullModelTrainer::load_checkpoint(output,B,B).map_err(|e|io::Error::other(format!("{e:?}")))?;
    if restored.steps()!=trainer.steps(){return Err(io::Error::other("Checkpoint mismatch"));}
    Ok(format!("PASS: dataset training; train={ts:?}; validation={vs:?}; steps {start} -> {}; validation loss {before:.6} -> {after:.6}",restored.steps()))
}
// Epoch-level orchestration. Resume from any immutable epoch checkpoint.
fn train_epochs(input:&std::path::Path,root:&std::path::Path,output:&std::path::Path,epochs:usize,patience:usize)->io::Result<()>{
    use jarvis_native_reference::training::FullModelTrainer;
    const B:usize=8*1024*1024;
    if !(1..=1000).contains(&epochs) || !(1..=epochs).contains(&patience){return Err(io::Error::other("Invalid epochs or patience"));}
    let err=|e:jarvis_native_reference::Error|io::Error::other(format!("{e:?}"));
    let train=dataset_files(&root.join("train"))?;
    let validation=dataset_files(&root.join("validation"))?;
    scan_dataset(&train,|_,_|Ok(()))?;
    scan_dataset(&validation,|_,_|Ok(()))?;
    let mut trainer=FullModelTrainer::load_checkpoint(input,B,B).map_err(|e|io::Error::other(format!("{e:?}")))?;
    let evaluate=|t:&FullModelTrainer|->io::Result<f64>{
        let mut sum=0.;
        let s=scan_dataset(&validation,|ids,targets|{
            sum+=t.evaluate(ids,targets,B).map_err(err)?.loss as f64*targets.len() as f64;
            Ok(())
        })?;
        let loss=sum/s.targets as f64;
        if !loss.is_finite(){return Err(io::Error::other("Non-finite validation loss"));}
        Ok(loss)
    };
    let mut best=evaluate(&trainer)?;
    let mut best_path=input.to_path_buf();
    let mut stale=0;
    std::fs::create_dir(output)?;
    println!("Baseline: steps={} validation_loss={best:.6}",trainer.steps());
    for epoch in 1..=epochs{
        scan_dataset(&train,|ids,targets|{trainer.step(ids,targets,B).map_err(err)?;Ok(())})?;
        let loss=evaluate(&trainer)?;
        let path=output.join(format!("epoch-{epoch:04}.jrv"));
        trainer.save_checkpoint(&path,B).map_err(|e|io::Error::other(format!("{e:?}")))?;
        let restored=FullModelTrainer::load_checkpoint(&path,B,B).map_err(|e|io::Error::other(format!("{e:?}")))?;
        if restored.steps()!=trainer.steps() || evaluate(&restored)?.to_bits()!=loss.to_bits(){return Err(io::Error::other("Checkpoint mismatch"));}
        drop(restored);
        if loss<best{best=loss;best_path=path;stale=0;}else{stale+=1;}
        println!("Epoch {epoch}: steps={} validation_loss={loss:.6} best={best:.6} stale={stale}",trainer.steps());
        if stale>=patience{println!("Early stop: patience exhausted");break;}
    }
    println!("PASS: best checkpoint={} validation_loss={best:.6}",best_path.display());
    Ok(())
}
// One complete instruction per example; never truncate a UTF-8 turn.
fn instruction_example(question:&str,answer:&str,limit:usize)->Result<(Vec<usize>,Vec<Option<usize>>),jarvis_native_reference::Error>{
    use jarvis_native_reference::{Error,tokenizer::{BOS,EOS,USER,ASSISTANT}};
    if question.trim().is_empty() || answer.trim().is_empty(){return Err(Error::Shape);}
    let n=question.len().checked_add(answer.len()).and_then(|n|n.checked_add(4)).ok_or(Error::Budget)?;
    if n>limit{return Err(Error::Budget);}
    let mut ids=vec![BOS,USER];
    ids.extend(question.bytes().map(usize::from));
    ids.extend([EOS,ASSISTANT]);
    let start=ids.len();
    ids.extend(answer.bytes().map(usize::from));
    ids.push(EOS);
    let targets=ids.iter().enumerate().skip(1).map(|(i,&id)|if i>=start{Some(id)}else{None}).collect();
    ids.pop();
    Ok((ids,targets))
}
fn train_instructions(input:&std::path::Path,corpus:&std::path::Path,output:&std::path::Path,epochs:usize)->io::Result<String>{
    use jarvis_native_reference::{training::FullModelTrainer};
    const B:usize=8*1024*1024;
    if !(1..=1000).contains(&epochs){return Err(io::Error::other("Invalid epochs"));}
    let err=|e:jarvis_native_reference::Error|io::Error::other(format!("{e:?}"));
    let mut trainer=FullModelTrainer::load_checkpoint(input,B,B).map_err(|e|io::Error::other(format!("{e:?}")))?;
    let mut data=String::new();
    std::fs::File::open(corpus)?.take(1024*1024+1).read_to_string(&mut data)?;
    if data.len()>1024*1024{return Err(io::Error::other("Instruction corpus too large"));}
    let mut examples=Vec::new();
    let mut probe=None;
    for line in data.lines(){
        let (q,a)=line.split_once('\t').ok_or_else(||io::Error::other("Expected question TAB answer"))?;
        if a.contains('\t'){return Err(io::Error::other("Unexpected TAB"));}
        let ex=instruction_example(q,a,trainer.config().max_context).map_err(err)?;
        if probe.is_none(){probe=Some(q);}
        examples.push(ex);
    }
    let question=probe.ok_or_else(||io::Error::other("Empty instructions"))?;
    let evaluate=|t:&FullModelTrainer|->io::Result<f64>{
        let mut sum=0.;let mut count=0usize;
        for (ids,targets) in &examples{
            let n=targets.iter().filter(|x|x.is_some()).count();
            sum+=t.evaluate(ids,targets,B).map_err(err)?.loss as f64*n as f64;count+=n;
        }
        Ok(sum/count as f64)
    };
    let before=evaluate(&trainer)?;
    for _ in 0..epochs{for (ids,targets) in &examples{trainer.step(ids,targets,B).map_err(err)?;}}
    let after=evaluate(&trainer)?;
    trainer.save_checkpoint(output,B).map_err(|e|io::Error::other(format!("{e:?}")))?;
    let restored=FullModelTrainer::load_checkpoint(output,B,B).map_err(|e|io::Error::other(format!("{e:?}")))?;
    if restored.steps()!=trainer.steps() || evaluate(&restored)?.to_bits()!=after.to_bits(){return Err(io::Error::other("Checkpoint mismatch"));}
    // Probe the same role-conditioned prefix used in training.
    let (ids,targets)=&examples[0];
    let prefix=targets.iter().position(Option::is_some).ok_or_else(||io::Error::other("Missing target"))?+1;
    let generated=restored.with_model(|model|jarvis_native_reference::generation::generate_incremental(model,&CpuReference,&ids[..prefix],
        jarvis_native_reference::generation::GenerationConfig{sampling:Sampling{temperature:0.,top_k:0,top_p:1.,seed:42},max_new_tokens:8,eos:Some(257),forbidden:&[256,258,259,260,261,262],budget:B},&AtomicBool::new(false))).map_err(err)?;
    let bytes=generated.generated().iter().filter_map(|&id|u8::try_from(id).ok()).collect::<Vec<_>>();
    Ok(format!("PASS: instruction checkpoint; examples={} steps={} training loss {:.6} -> {:.6}; probe {:?}: {:?}",examples.len(),restored.steps(),before,after,question,String::from_utf8_lossy(&bytes)))
}
fn dialogue_corpus_check(train:&str,validation:&str,limit:usize)->io::Result<(usize,usize)>{
    let mut seen=std::collections::BTreeSet::new();
    let mut counts=[0usize;2];
    for (i,data) in [train,validation].into_iter().enumerate(){
        if data.len()>1024*1024{return Err(io::Error::other("Corpus exceeds 1 MiB"));}
        for line in data.lines(){
            let (q,a)=line.split_once('\t').ok_or_else(||io::Error::other("Expected TSV"))?;
            if q.chars().chain(a.chars()).any(char::is_control){return Err(io::Error::other("Invalid control character"));}
            let key=q.split_whitespace().collect::<Vec<_>>().join(" ").to_lowercase();
            if !seen.insert(key){return Err(io::Error::other("Duplicate question or split leakage"));}
            instruction_example(q,a,limit).map_err(|e|io::Error::other(format!("{e:?}")))?;
            counts[i]+=1;
        }
        if counts[i]==0{return Err(io::Error::other("Empty split"));}
    }
    Ok((counts[0],counts[1]))
}
fn read_dialogue_corpus(path:&std::path::Path)->io::Result<String>{
    let mut s=String::new();
    std::fs::File::open(path)?.take(1024*1024+1).read_to_string(&mut s)?;
    if s.len()>1024*1024{return Err(io::Error::other("Corpus exceeds 1 MiB"));}
    Ok(s)
}
fn bpe_instruction(tok:&ByteBpe,q:&str,a:&str,limit:usize)->Result<(Vec<usize>,Vec<Option<usize>>),jarvis_native_reference::Error>{
    use jarvis_native_reference::{Error,tokenizer::{BOS,EOS,USER,ASSISTANT}};
    if q.trim().is_empty() || a.trim().is_empty(){return Err(Error::Shape);}
    let mut ids=vec![BOS,USER];
    ids.extend(tok.encode(q,limit)?);
    ids.extend([EOS,ASSISTANT]);
    let start=ids.len();
    ids.extend(tok.encode(a,limit)?);
    ids.push(EOS);
    if ids.len()>limit{return Err(Error::Budget);}
    let targets=ids.iter().enumerate().skip(1).map(|(i,&id)|if i>=start{Some(id)}else{None}).collect();
    ids.pop();
    Ok((ids,targets))
}
fn dialogue_trainer(vocab:usize)->Result<jarvis_native_reference::training::FullModelTrainer,jarvis_native_reference::Error>{
    scaled_trainer(DecoderLayout{vocab:vocab as u64,hidden:64,heads:4,layers:4,ff:256},64*1024*1024)
}
fn scaled_trainer(layout:DecoderLayout,budget:usize)->Result<jarvis_native_reference::training::FullModelTrainer,jarvis_native_reference::Error>{
    use jarvis_native_reference::{training::{FullModelTrainer,AdamWConfig},language::ModelConfig,transformer::BlockConfig,storage::Tensor,tensor::Shape,initializer::{fill_decoder},Error};
    let b=budget;
    if layout.adamw_persistent_bytes().map_err(|_|Error::Budget)?>b as u64{return Err(Error::Budget);}
    let reg=layout.registry(DType::F32,b as u64).map_err(|_|Error::Shape)?;
    let mut names=vec!["embedding".to_string()];
    for i in 0..layout.layers {
        for role in ["attention_norm","q","k","v","o","ffn_norm","gate","up","down"] {
            names.push(format!("layers.{i:04}.{role}"));
        }
    }
    names.extend(["final_norm".to_string(),"head".to_string()]);
    let mut weights=Vec::new();
    for name in names{
        let p=reg.get(&name).ok_or(Error::Shape)?;
        let mut v=vec![0.;p.elements as usize];
        fill_decoder(&reg,&name,42,0,&mut v).map_err(|_|Error::Shape)?;
        let dims=p.shape.iter().map(|&x|x as usize).collect::<Vec<_>>();
        weights.push(Tensor::from_f32(Shape::new(&dims)?,v,b)?);
    }
    let trainer=FullModelTrainer::new(ModelConfig{block:BlockConfig{heads:layout.heads as usize,epsilon:1e-5},max_context:512},weights,AdamWConfig{learning_rate:0.001,beta1:0.9,beta2:0.999,epsilon:1e-8,weight_decay:0.,clip_norm:Some(1.)},b)?;
    Ok(trainer)
}
fn decode_dialogue_tokens(tok:&ByteBpe,ids:&[usize])->Result<Vec<u8>,jarvis_native_reference::Error>{
    use jarvis_native_reference::tokenizer::EOS;
    tok.decode_bytes(ids.strip_suffix(&[EOS]).unwrap_or(ids),8192)
}
#[cfg(test)]
mod dialogue_bpe_regression {
    use super::*;
    #[test]
    fn scaled_trainer_initialization(){
        use jarvis_native_reference::Error;
        let layout=DecoderLayout::PILOT_10M;
        assert!(matches!(scaled_trainer(layout,64*1024*1024),Err(Error::Budget)));
        let trainer=scaled_trainer(layout,256*1024*1024).unwrap();
        assert_eq!(trainer.parameter_count(),10_130_304);
        assert_eq!(trainer.steps(),0);
    }
    #[test]
    fn scaled_trainer_first_step(){
        let mut trainer=scaled_trainer(DecoderLayout::PILOT_10M,256*1024*1024).unwrap();
        let ids=[256,65,66,67];
        let targets=[Some(65),Some(66),Some(67),Some(257)];
        let budget=512*1024*1024;
        let before=trainer.evaluate(&ids,&targets,budget).unwrap();
        trainer.step(&ids,&targets,budget).unwrap();
        let after=trainer.evaluate(&ids,&targets,budget).unwrap();
        assert_eq!(trainer.steps(),1);
        assert!(before.loss.is_finite() && after.loss.is_finite());
        assert!(after.loss<before.loss,"{} -> {}",before.loss,after.loss);
        println!("JARVIS_10M parameters={} loss_before={} loss_after={}",trainer.parameter_count(),before.loss,after.loss);
    }
    #[test]
    fn scaled_trainer_russian_batch(){
        use jarvis_native_reference::{corpus::TrainingWindow,tokenizer::{BOS,EOS}};
        let tok=ByteBpe::new(&[]).unwrap();
        let layout=DecoderLayout{vocab:tok.vocab_size() as u64,..DecoderLayout::PILOT_10M};
        let mut trainer=scaled_trainer(layout,256*1024*1024).unwrap();
        let mut batch=Vec::new();
        for prose in ["Земля вращается.","Робот движется."]{
            let mut ids=vec![BOS];
            ids.extend(tok.encode(prose,64).unwrap());
            ids.push(EOS);
            batch.push(TrainingWindow{inputs:ids[..ids.len()-1].to_vec(),targets:ids[1..].iter().copied().map(Some).collect()});
        }
        let budget=768*1024*1024;
        let before=trainer.evaluate(&batch[0].inputs,&batch[0].targets,budget).unwrap();
        trainer.step_batch(&batch,budget).unwrap();
        let after=trainer.evaluate(&batch[0].inputs,&batch[0].targets,budget).unwrap();
        assert_eq!(trainer.steps(),1);
        assert!(after.loss.is_finite() && after.loss<before.loss);
        println!("JARVIS_10M_RUSSIAN parameters={} loss_before={} loss_after={}",trainer.parameter_count(),before.loss,after.loss);
    }
    #[test]
    fn scaled_trainer_checkpoint_resume(){
        use jarvis_native_reference::training::FullModelTrainer;
        let budget=768*1024*1024;
        let mut trainer=scaled_trainer(DecoderLayout::PILOT_10M,256*1024*1024).unwrap();
        let ids=[256,65,66,67];
        let targets=[Some(65),Some(66),Some(67),Some(257)];
        trainer.step(&ids,&targets,budget).unwrap();
        let checkpoint=trainer.checkpoint_bytes(budget).unwrap();
        let mut restored=FullModelTrainer::from_checkpoint(&checkpoint,budget).unwrap();
        assert_eq!(restored.parameter_count(),10_130_304);
        assert_eq!(restored.steps(),1);
        assert_eq!(restored.checkpoint_bytes(budget).unwrap(),checkpoint);
        drop(checkpoint);
        trainer.step(&ids,&targets,budget).unwrap();
        restored.step(&ids,&targets,budget).unwrap();
        assert_eq!(restored.steps(),2);
        assert_eq!(trainer.checkpoint_bytes(budget).unwrap(),restored.checkpoint_bytes(budget).unwrap());
        println!("JARVIS_10M_RESUME exact checkpoint parity at step 2");
    }
    #[test]
    fn terminal_eos_is_not_text(){
        use jarvis_native_reference::tokenizer::{EOS,USER};
        let tok=ByteBpe::new(&[]).unwrap();
        let mut ids=tok.encode("Привет",64).unwrap();
        assert_eq!(decode_dialogue_tokens(&tok,&ids).unwrap(),"Привет".as_bytes());
        ids.push(EOS);
        assert_eq!(decode_dialogue_tokens(&tok,&ids).unwrap(),"Привет".as_bytes());
        assert!(decode_dialogue_tokens(&tok,&[EOS,65]).is_err());
        assert!(decode_dialogue_tokens(&tok,&[USER,EOS]).is_err());
        assert!(decode_dialogue_tokens(&tok,&[EOS,EOS]).is_err());
    }
    #[test]
    fn dialogue_trial_runs_end_to_end(){
        let report=dialogue_trial(1).unwrap();
        assert!(report.contains("BPE vocabulary:"));
        assert!(report.contains("held-out exact match"));
    }
}
fn dialogue_trial(epochs:usize)->io::Result<String>{
    dialogue_generalization(epochs,None)
}
fn dialogue_generalization(epochs:usize,output:Option<&std::path::Path>)->io::Result<String>{
    train_cognitive(epochs,output,false)
}
fn train_cognitive(epochs:usize,output:Option<&std::path::Path>,unified:bool)->io::Result<String>{
    use jarvis_native_reference::generation::{generate_incremental,GenerationConfig};
    const B:usize=64*1024*1024;
    if !(1..=100).contains(&epochs){return Err(io::Error::other("Epochs must be 1..100"));}
    let err=|e:jarvis_native_reference::Error|io::Error::other(format!("{e:?}"));
    let train=include_str!("../../corpora/dialogue-ru-v2/train.tsv");
    let validation=include_str!("../../corpora/dialogue-ru-v2/validation.tsv");
    let test=include_str!("../../corpora/dialogue-ru-v2/test.tsv");
    let domains=[("knowledge",include_str!("../../corpora/knowledge-ru-v1/train.tsv"),include_str!("../../corpora/knowledge-ru-v1/test.tsv")),
("reasoning",include_str!("../../corpora/reasoning-ru-v1/train.tsv"),include_str!("../../corpora/reasoning-ru-v1/test.tsv")),
("math",include_str!("../../corpora/math-ru-v1/train.tsv"),include_str!("../../corpora/math-ru-v1/test.tsv")),
("logic",include_str!("../../corpora/logic-ru-v1/train.tsv"),include_str!("../../corpora/logic-ru-v1/test.tsv")),
("causal",include_str!("../../corpora/causal-ru-v1/train.tsv"),include_str!("../../corpora/causal-ru-v1/test.tsv")),
("planning",include_str!("../../corpora/planning-ru-v1/train.tsv"),include_str!("../../corpora/planning-ru-v1/test.tsv")),
("correction",include_str!("../../corpora/correction-ru-v1/train.tsv"),include_str!("../../corpora/correction-ru-v1/test.tsv"))];
    let mut train_all=train.trim_end().to_owned();
    let mut test_all=test.trim_end().to_owned();
    if unified {
        for (_,tr,te) in domains {
            train_all.push('\n');train_all.push_str(tr.trim_end());
            test_all.push('\n');test_all.push_str(te.trim_end());
        }
    }
    let train=train_all.as_str();let test=test_all.as_str();
    dialogue_corpus_check(train,validation,4096)?;
    dialogue_corpus_check(&format!("{}\n{}",train.trim_end(),validation.trim_end()),test,4096)?;
    use jarvis_native_reference::tokenizer::{train_bpe,BpeTrainConfig,ByteBpe};
    let docs=train.lines().flat_map(|line|{let (q,a)=line.split_once('\t').unwrap();[q,a]});
    let learned=train_bpe(docs,BpeTrainConfig{target_vocab:512,min_frequency:2,max_corpus_bytes:1024*1024,max_work:if unified{100_000_000}else{10_000_000}},&AtomicBool::new(false)).map_err(err)?;
    let artifact=learned.tokenizer().map_err(err)?.to_artifact(B).map_err(err)?;
    let tok=ByteBpe::from_artifact(&artifact).map_err(err)?;
    for data in [train,validation,test] {
        for line in data.lines(){
            let (q,a)=line.split_once('\t').unwrap();
            let (ids,targets)=bpe_instruction(&tok,q,a,512).map_err(err)?;
            let prefix=targets.iter().position(Option::is_some).unwrap()+1;
            if prefix+48>512 || ids.len()+1-prefix>48{return Err(io::Error::other(format!("Example exceeds generation budget: {q}")));}
        }
    }
    let mut t=dialogue_trainer(tok.vocab_size()).map_err(err)?;
    let evaluate=|t:&jarvis_native_reference::training::FullModelTrainer,data:&str|->io::Result<f64>{
        let mut sum=0.;let mut count=0;
        for line in data.lines(){
            let (q,a)=line.split_once('\t').ok_or_else(||io::Error::other("TSV"))?;
            let (ids,targets)=bpe_instruction(&tok,q,a,512).map_err(err)?;
            let n=targets.iter().flatten().count();
            sum+=t.evaluate(&ids,&targets,B).map_err(err)?.loss as f64*n as f64;count+=n;
        }
        Ok(sum/count as f64)
    };
    let before=evaluate(&t,train)?;let vb=evaluate(&t,validation)?;
    let mut best_loss=vb;
    let mut best_epoch=0;
    let mut best=t.checkpoint_bytes(B).map_err(|e|io::Error::other(format!("{e:?}")))?;
    let mut completed=0;
    let mut rng=42u64;
    let mut max_gradient=0.0f64;
    for epoch in 0..epochs{
        let mut rows=train.lines().collect::<Vec<_>>();
        for i in (1..rows.len()).rev(){
            rng ^= rng << 13; rng ^= rng >> 7; rng ^= rng << 17;
            rows.swap(i,(rng % (i as u64+1)) as usize);
        }
        for line in rows {
        let (q,a)=line.split_once('\t').unwrap();
        let (ids,targets)=bpe_instruction(&tok,q,a,512).map_err(err)?;
        let step=t.step(&ids,&targets,B).map_err(err)?;
        if !step.gradient_norm.is_finite(){return Err(io::Error::other("Nonfinite gradient"));}
        max_gradient=max_gradient.max(step.gradient_norm);
        }
        completed=epoch+1;
        let loss=evaluate(&t,validation)?;
        if unified {eprintln!("Epoch {completed}/{epochs}: steps={}, validation loss={loss:.6}",t.steps());}
        if loss<best_loss {
            best_loss=loss;
            best_epoch=completed;
            best=t.checkpoint_bytes(B).map_err(|e|io::Error::other(format!("{e:?}")))?;
        }
        if completed-best_epoch>=5 {break;}
    }
    t=jarvis_native_reference::training::FullModelTrainer::from_checkpoint(&best,B).map_err(|e|io::Error::other(format!("{e:?}")))?;
    let after=evaluate(&t,train)?;let va=evaluate(&t,validation)?;
    let mut report=format!("Architecture: 4 layers / 64 hidden / 4 heads / FFN 256\nParameters: {}\nMaximum gradient norm: {max_gradient:.6}\n",t.parameter_count());
    report.push_str(&format!("BPE vocabulary: {}\nBPE corpus bytes: {} -> {} tokens\nTraining steps: {}\nTrain loss: {before:.6} -> {after:.6}\nValidation loss: {vb:.6} -> {va:.6}\n",tok.vocab_size(),learned.input_bytes,learned.final_tokens,t.steps()));
    report.push_str(&format!("Completed epochs: {completed}; selected epoch: {best_epoch}\n"));
    for (label,data) in [("training",train),("validation",validation),("held-out",test)]{
        let mut correct=0;let mut total=0;let mut valid=0;
        let mut distinct=std::collections::BTreeSet::new();
        for line in data.lines(){
            let (q,a)=line.split_once('\t').unwrap();
            let (ids,targets)=bpe_instruction(&tok,q,a,512).map_err(err)?;
            let prefix=targets.iter().position(Option::is_some).unwrap()+1;
            let g=t.with_model(|model|generate_incremental(model,&CpuReference,&ids[..prefix],GenerationConfig{sampling:Sampling{temperature:0.,top_k:0,top_p:1.,seed:42},max_new_tokens:48,eos:Some(257),forbidden:&[256,258,259,260,261,262],budget:B},&AtomicBool::new(false))).map_err(err)?;
            let bytes=decode_dialogue_tokens(&tok,g.generated()).map_err(err)?;
            distinct.insert(bytes.clone());
            let utf8=std::str::from_utf8(&bytes);
            valid+=usize::from(utf8.is_ok());
            let ok=bytes==a.as_bytes() && g.generated().last()==Some(&257);
            correct+=usize::from(ok);total+=1;
            report.push_str(&format!("{label}: {q}\nExpected: {a}\nGenerated: {:?}\nUTF-8: {}\n{}\n",String::from_utf8_lossy(&bytes),if utf8.is_ok(){"PASS"}else{"FAIL"},if ok{"PASS"}else{"FAIL"}));
        }
        report.push_str(&format!("Distinct answers: {}\n",distinct.len()));
        report.push_str(&format!("{}: {label} exact match {correct}/{total}; valid UTF-8 {valid}/{total}\n",if correct==total{"PASS"}else{"FAIL"}));
    }
    if let Some(path)=output{
        save_dialogue_bundle(path,&artifact,&best)?;
        let (restored_tok,restored)=load_dialogue_bundle(path)?;
        if restored.steps()!=t.steps() || restored_tok.to_artifact(B).map_err(err)?!=artifact || evaluate(&restored,validation)?.to_bits()!=va.to_bits(){return Err(io::Error::other("Bundle verification failed"));}
        report.push_str("PASS: trained model and tokenizer restored\n");
    }
    Ok(report)
}
const DIALOGUE_BUDGET:usize=64*1024*1024;
fn save_dialogue_bundle(path:&std::path::Path,tokenizer:&[u8],weights:&[u8])->io::Result<()>{
    save_scaled_bundle(path,tokenizer,weights,DIALOGUE_BUDGET)
}
fn save_scaled_bundle(path:&std::path::Path,tokenizer:&[u8],weights:&[u8],budget:usize)->io::Result<()>{
    let size=16usize.checked_add(tokenizer.len()).and_then(|n|n.checked_add(weights.len())).ok_or_else(||io::Error::other("Bundle size"))?;
    if size>budget{return Err(io::Error::other("Bundle budget"));}
    let mut data=Vec::with_capacity(size);
    data.extend_from_slice(b"JRVDLG01");
    data.extend_from_slice(&(tokenizer.len() as u64).to_le_bytes());
    data.extend_from_slice(tokenizer);
    data.extend_from_slice(weights);
    let mut tmp=path.as_os_str().to_os_string();tmp.push(".tmp");
    let tmp=std::path::PathBuf::from(tmp);
    let mut file=std::fs::OpenOptions::new().write(true).create_new(true).open(&tmp)?;
    let result=(||{
        file.write_all(&data)?;file.sync_all()?;drop(file);
        match std::fs::hard_link(&tmp,path){
            Ok(())=>Ok(()),
            Err(e) if matches!(e.kind(),io::ErrorKind::PermissionDenied|io::ErrorKind::Unsupported)=>{
                // Android may forbid hard links. Exclusive creation preserves existing bundles.
                let mut dest=std::fs::OpenOptions::new().write(true).create_new(true).open(path)?;
                let written=dest.write_all(&data).and_then(|_|dest.sync_all());
                drop(dest);
                if written.is_err(){let _=std::fs::remove_file(path);}
                written
            }
            Err(e)=>Err(e)
        }
    })();
    let cleanup=std::fs::remove_file(&tmp);
    result?;
    cleanup
}
fn load_dialogue_bundle(path:&std::path::Path)->io::Result<(ByteBpe,jarvis_native_reference::training::FullModelTrainer)>{
    load_scaled_bundle(path,DIALOGUE_BUDGET)
}
fn load_scaled_bundle(path:&std::path::Path,budget:usize)->io::Result<(ByteBpe,jarvis_native_reference::training::FullModelTrainer)>{
    let mut data=Vec::new();
    std::fs::File::open(path)?.take(budget as u64+1).read_to_end(&mut data)?;
    if data.len()>budget || data.len()<16 || &data[..8]!=b"JRVDLG01"{return Err(io::Error::other("Invalid dialogue bundle"));}
    let n=usize::try_from(u64::from_le_bytes(data[8..16].try_into().unwrap())).map_err(io::Error::other)?;
    let end=16usize.checked_add(n).filter(|&n|n<data.len()).ok_or_else(||io::Error::other("Invalid tokenizer length"))?;
    let tok=ByteBpe::from_artifact(&data[16..end]).map_err(|e|io::Error::other(format!("{e:?}")))?;
    let t=jarvis_native_reference::training::FullModelTrainer::from_checkpoint(&data[end..],budget).map_err(|e|io::Error::other(format!("{e:?}")))?;
    if t.steps()==0{return Err(io::Error::other("No trained steps"));}
    Ok((tok,t))
}

fn dialogue_resume(input:&std::path::Path,corpus:&std::path::Path,output:&std::path::Path,epochs:usize)->io::Result<String>{
    if !(1..=100).contains(&epochs){return Err(io::Error::other("Epochs must be 1..100"));}
    let err=|e:jarvis_native_reference::Error|io::Error::other(format!("{e:?}"));
    let (tok,mut t)=load_dialogue_bundle(input)?;
    let old=include_str!("../../corpora/dialogue-ru-v2/train.tsv");
    let validation=include_str!("../../corpora/dialogue-ru-v2/validation.tsv");
    let test=include_str!("../../corpora/dialogue-ru-v2/test.tsv");
    let new=read_dialogue_corpus(corpus)?;
    let new=new.lines().map(|line|line.split_once('\t').map(|(q,a)|format!("{}\t{}",q.split_whitespace().collect::<Vec<_>>().join(" "),a.trim())).ok_or_else(||io::Error::other("Expected TSV"))).collect::<io::Result<Vec<_>>>()?.join("\n");
    let combined=format!("{}\n{}",old.trim_end(),new);
    dialogue_corpus_check(&combined,&format!("{}\n{}",validation.trim_end(),test.trim_end()),4096)?;
    let encode=|data:&str|->io::Result<Vec<(Vec<usize>,Vec<Option<usize>>)>>{
        data.lines().map(|line|{let (q,a)=line.split_once('\t').ok_or_else(||io::Error::other("Expected TSV"))?;bpe_instruction(&tok,q,a,128).map_err(err)}).collect()
    };
    let rows=encode(&combined)?;
    let prior=encode(old)?;
    let valid=encode(validation)?;
    let fresh=encode(&new)?;
    let loss=|t:&jarvis_native_reference::training::FullModelTrainer,rows:&[(Vec<usize>,Vec<Option<usize>>)]|->io::Result<f64>{
        let mut sum=0.;let mut count=0;
        for (ids,targets) in rows{let n=targets.iter().flatten().count();sum+=t.evaluate(ids,targets,DIALOGUE_BUDGET).map_err(err)?.loss as f64*n as f64;count+=n;}
        if count==0{return Err(io::Error::other("Empty dataset"));}
        Ok(sum/count as f64)
    };
    let start=t.steps();
    let baseline=loss(&t,&valid)?;
    let prior_loss=loss(&t,&prior)?;
    let fresh_loss=loss(&t,&fresh)?;
    let mut best_loss=fresh_loss;
    let mut best=None;
    let mut selected=0;
    let mut rng=start.wrapping_add(42).max(1);
    for epoch in 1..=epochs{
        let mut order=(0..rows.len()).collect::<Vec<_>>();
        for i in (1..order.len()).rev(){rng^=rng<<13;rng^=rng>>7;rng^=rng<<17;order.swap(i,(rng%(i as u64+1)) as usize);}
        for i in order{let (ids,targets)=&rows[i];t.step(ids,targets,DIALOGUE_BUDGET).map_err(err)?;}
        let v=loss(&t,&valid)?;
        let p=loss(&t,&prior)?;
        let f=loss(&t,&fresh)?;
        if v<=baseline+0.1 && p<=prior_loss+0.1 && f<best_loss{
            best_loss=f;selected=epoch;
            best=Some(t.checkpoint_bytes(DIALOGUE_BUDGET).map_err(|e|io::Error::other(format!("{e:?}")))?);
        }
        if epoch-selected>=5{break;}
    }
    let best=best.ok_or_else(||io::Error::other("FAIL: no checkpoint met retention and improvement gates; original unchanged"))?;
    let restored=jarvis_native_reference::training::FullModelTrainer::from_checkpoint(&best,DIALOGUE_BUDGET).map_err(|e|io::Error::other(format!("{e:?}")))?;
    let artifact=tok.to_artifact(DIALOGUE_BUDGET).map_err(err)?;
    save_dialogue_bundle(output,&artifact,&best)?;
    let (_,verified)=load_dialogue_bundle(output)?;
    if verified.steps()!=restored.steps(){return Err(io::Error::other("Checkpoint verification failed"));}
    Ok(format!("PASS: continued training; steps {start} -> {}; selected epoch {selected}\nOld training loss: {prior_loss:.6} -> {:.6}\nValidation loss: {baseline:.6} -> {:.6}\nNew training loss: {fresh_loss:.6} -> {best_loss:.6}",verified.steps(),loss(&verified,&prior)?,loss(&verified,&valid)?))
}


fn knowledge_validate(path:&std::path::Path)->io::Result<(String,bool)>{
    benchmark_validate(path,"Knowledge",include_str!("../../corpora/knowledge-ru-v1/train.tsv"),include_str!("../../corpora/knowledge-ru-v1/test.tsv"))
}
fn benchmark_validate(path:&std::path::Path,label:&str,train:&str,test:&str)->io::Result<(String,bool)>{
    dialogue_corpus_check(train,test,4096)?;
    let (tok,t)=load_dialogue_bundle(path)?;
    benchmark_loaded(&tok,&t,label,test)
}
fn benchmark_loaded(tok:&ByteBpe,t:&jarvis_native_reference::training::FullModelTrainer,label:&str,test:&str)->io::Result<(String,bool)>{
    use jarvis_native_reference::{generation::{generate_incremental,GenerationConfig},tokenizer::EOS};
    let err=|e:jarvis_native_reference::Error|io::Error::other(format!("{e:?}"));
    let mut report=format!("{label} benchmark v1; checkpoint steps: {}\n",t.steps());
    let mut correct=0;let mut total=0;let mut valid=0;let mut ended=0;
    let mut intermediate=0;let mut final_step=0;
    for line in test.lines(){
        let (q,a)=line.split_once('\t').ok_or_else(||io::Error::other("Expected TSV"))?;
        let (ids,targets)=bpe_instruction(tok,q,a,512).map_err(err)?;
        let prefix=targets.iter().position(Option::is_some).ok_or_else(||io::Error::other("Missing target"))?+1;
        let g=t.with_model(|model|generate_incremental(model,&CpuReference,&ids[..prefix],GenerationConfig{sampling:Sampling{temperature:0.,top_k:0,top_p:1.,seed:42},max_new_tokens:48,eos:Some(EOS),forbidden:&[256,258,259,260,261,262],budget:DIALOGUE_BUDGET},&AtomicBool::new(false))).map_err(err)?;
        let bytes=decode_dialogue_tokens(tok,g.generated()).map_err(err)?;
        let eos=g.generated().last()==Some(&EOS);
        let utf8=std::str::from_utf8(&bytes).is_ok();
        let ok=eos && bytes==a.as_bytes();
        correct+=usize::from(ok);total+=1;valid+=usize::from(utf8);ended+=usize::from(eos);
        report.push_str(&format!("Question: {q}\nExpected: {a}\nGenerated: {:?}\n{}\n",String::from_utf8_lossy(&bytes),if ok{"PASS"}else{"FAIL"}));
        if label=="Math"{
            let (first,last)=math_step_matches(a,&bytes);
            intermediate+=usize::from(first);final_step+=usize::from(last && eos);
            report.push_str(&format!("Intermediate: {}; Final step: {}\n",if first{"PASS"}else{"FAIL"},if last && eos{"PASS"}else{"FAIL"}));
        }
    }
    if label=="Math"{report.push_str(&format!("Intermediate exact: {intermediate}/{total}; Final step exact with EOS: {final_step}/{total}\n"));}
    let passed=correct==total;
    report.push_str(&format!("{}: exact {correct}/{total}; UTF-8 {valid}/{total}; EOS {ended}/{total}\n",if passed{"PASS"}else{"FAIL"}));
    Ok((report,passed))
}
fn cognitive_validate(path:&std::path::Path)->io::Result<bool>{
    let (tok,t)=load_dialogue_bundle(path)?;
    let domains=[("Dialogue",include_str!("../../corpora/dialogue-ru-v2/train.tsv"),include_str!("../../corpora/dialogue-ru-v2/test.tsv")),
("Knowledge",include_str!("../../corpora/knowledge-ru-v1/train.tsv"),include_str!("../../corpora/knowledge-ru-v1/test.tsv")),
("Reasoning",include_str!("../../corpora/reasoning-ru-v1/train.tsv"),include_str!("../../corpora/reasoning-ru-v1/test.tsv")),
("Math",include_str!("../../corpora/math-ru-v1/train.tsv"),include_str!("../../corpora/math-ru-v1/test.tsv")),
("Logic",include_str!("../../corpora/logic-ru-v1/train.tsv"),include_str!("../../corpora/logic-ru-v1/test.tsv")),
("Causal",include_str!("../../corpora/causal-ru-v1/train.tsv"),include_str!("../../corpora/causal-ru-v1/test.tsv")),
("Planning",include_str!("../../corpora/planning-ru-v1/train.tsv"),include_str!("../../corpora/planning-ru-v1/test.tsv")),
("Correction",include_str!("../../corpora/correction-ru-v1/train.tsv"),include_str!("../../corpora/correction-ru-v1/test.tsv"))];
    let mut passed=0;
    for (label,train,test) in domains{
        dialogue_corpus_check(train,test,4096)?;
        let (report,ok)=benchmark_loaded(&tok,&t,label,test)?;
        println!("{report}");
        passed+=usize::from(ok);
    }
    println!("Cognitive gate: {passed}/8 disciplines passed (all answers exact with EOS)");
    Ok(passed==8)
}
#[cfg(test)]
#[test]
fn knowledge_split_is_disjoint(){
    assert_eq!(dialogue_corpus_check(include_str!("../../corpora/knowledge-ru-v1/train.tsv"),include_str!("../../corpora/knowledge-ru-v1/test.tsv"),4096).unwrap(),(22,8));
}

// Greedy decoding constrained only by UTF-8 validity, never by expected answers.
fn utf8_candidate(prefix:&[u8],piece:&[u8],last:bool)->bool{
    let mut bytes=Vec::with_capacity(prefix.len()+piece.len());
    bytes.extend_from_slice(prefix);bytes.extend_from_slice(piece);
    match std::str::from_utf8(&bytes){
        Ok(_)=>true,
        Err(e)=>!last && e.error_len().is_none(),
    }
}
#[test]
fn utf8_candidate_regression(){
    assert!(!utf8_candidate(&[],&[0x80],false));
    assert!(utf8_candidate(&[],&[0xd0],false));
    assert!(!utf8_candidate(&[],&[0xd0],true));
    assert!(utf8_candidate(&[0xd0],&[0x90],true));
    assert!(!utf8_candidate(&[0xd0],b"A",false));
    assert!(!utf8_candidate(&[],&[0xed,0xa0,0x80],false));
}
fn dialogue_answer(tok:&ByteBpe,t:&jarvis_native_reference::training::FullModelTrainer,q:&str)->io::Result<String>{
    use jarvis_native_reference::{storage::Storage,tokenizer::{BOS,USER,EOS,ASSISTANT,is_special},Error};
    let err=|e:Error|io::Error::other(format!("{e:?}"));
    if q.trim().is_empty() || q.len()>1024{return Err(io::Error::other("Invalid question"));}
    let mut ids=vec![BOS,USER];
    ids.extend(tok.encode(q,t.config().max_context.saturating_sub(52)).map_err(err)?);
    ids.extend([EOS,ASSISTANT]);
    let bytes=t.with_model(|model|{
        if model.vocab_size()!=tok.vocab_size(){return Err(Error::Shape);}
        let mut output=Vec::new();
        let capacity=ids.len()+48;
        let mut session=model.session(capacity,DIALOGUE_BUDGET)?;
        for step in 0..48{
            let mut logits=None;
            while session.len()<ids.len(){
                drop(logits.take());
                logits=Some(session.step(&CpuReference,ids[session.len()])?);
            }
            let logits=logits.ok_or(Error::Shape)?;
            let scores=match logits.storage(){Storage::F32(v)=>v,_=>return Err(Error::Shape)};
            let mut best:Option<(usize,f32,Vec<u8>)>=None;
            for (id,&score) in scores.iter().enumerate(){
                if !score.is_finite(){return Err(Error::NonFinite);}
                if best.as_ref().is_some_and(|(_,b,_)|score<=*b){continue;}
                let piece=if id==EOS{
                    if std::str::from_utf8(&output).is_err(){continue;}
                    Vec::new()
                }else{
                    if is_special(id){continue;}
                    let p=tok.decode_bytes(&[id],4096)?;
                    if output.len()+p.len()>8192 || !utf8_candidate(&output,&p,step==47){continue;}
                    p
                };
                best=Some((id,score,piece));
            }
            let (id,_,piece)=best.ok_or(Error::Shape)?;
            if id==EOS{break;}
            output.extend_from_slice(&piece);ids.push(id);
        }
        Ok(output)
    }).map_err(err)?;
    String::from_utf8(bytes).map_err(io::Error::other)
}
fn prose_continue(tok:&ByteBpe,t:&jarvis_native_reference::training::FullModelTrainer,q:&str,top_k:usize,temperature:f64,mut seed:u64)->io::Result<String>{
    use jarvis_native_reference::{storage::Storage,tokenizer::{BOS,EOS,is_special},Error};
    let err=|e:Error|io::Error::other(format!("{e:?}"));
    if q.trim().is_empty() || q.len()>1024{return Err(io::Error::other("Invalid question"));}
    if top_k==0 || !temperature.is_finite() || temperature<=0.0{return Err(io::Error::other("Invalid sampling configuration"));}
    let mut ids=vec![BOS];
    ids.extend(tok.encode(q,t.config().max_context.saturating_sub(52)).map_err(err)?);
    let bytes=t.with_model(|model|{
        if model.vocab_size()!=tok.vocab_size(){return Err(Error::Shape);}
        let mut output=Vec::new();
        let capacity=ids.len()+48;
        let mut session=model.session(capacity,DIALOGUE_BUDGET)?;
        for step in 0..48{
            let mut logits=None;
            while session.len()<ids.len(){
                drop(logits.take());
                logits=Some(session.step(&CpuReference,ids[session.len()])?);
            }
            let logits=logits.ok_or(Error::Shape)?;
            let scores=match logits.storage(){Storage::F32(v)=>v,_=>return Err(Error::Shape)};
            let mut candidates:Vec<(usize,f32,Vec<u8>)>=Vec::new();
            for (id,&score) in scores.iter().enumerate(){
                if !score.is_finite(){return Err(Error::NonFinite);}
                let piece=if id==EOS{
                    if std::str::from_utf8(&output).is_err(){continue;}
                    Vec::new()
                }else{
                    if is_special(id){continue;}
                    let p=tok.decode_bytes(&[id],4096)?;
                    if output.len()+p.len()>8192 || !utf8_candidate(&output,&p,step==47){continue;}
                    // Reserve enough remaining token slots to complete any UTF-8 scalar.
                    if step>=45 && std::str::from_utf8(&[output.as_slice(),p.as_slice()].concat()).is_err(){continue;}
                    p
                };
                candidates.push((id,score,piece));
            }
            candidates.sort_by(|a,b|b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
            candidates.truncate(top_k);
            if candidates.is_empty(){
                // A sampled incomplete byte sequence may have no legal continuation.
                // Preserve the last complete UTF-8 prefix, never fabricate text.
                if let Err(e)=std::str::from_utf8(&output){output.truncate(e.valid_up_to());}
                break;
            }
            let max=candidates.first().ok_or(Error::Shape)?.1 as f64;
            let weights=candidates.iter().map(|c|((c.1 as f64-max)/temperature).exp()).collect::<Vec<_>>();
            seed=seed.wrapping_mul(6364136223846793005).wrapping_add(1);
            let mut draw=((seed>>11) as f64 / 9007199254740992.0)*weights.iter().sum::<f64>();
            let mut chosen=candidates.len()-1;
            for (i,w) in weights.iter().enumerate(){if draw<*w{chosen=i;break;}draw-=*w;}
            let (id,_,piece)=candidates.swap_remove(chosen);
            if id==EOS{break;}
            output.extend_from_slice(&piece);ids.push(id);
        }
        Ok(output)
    }).map_err(err)?;
    String::from_utf8(bytes).map_err(io::Error::other)
}
fn trial_epochs(line:&str)->Option<usize>{
    let n=line.strip_prefix("GET /api/dialogue-trial/")?.strip_suffix(" HTTP/1.1")?.parse::<usize>().ok()?;
    (1..=100).contains(&n).then_some(n)
}
fn route(line:&str)->(&'static str,&'static str,String){
    if let Some(hex)=line.strip_prefix("GET /api/generate/").and_then(|s|s.strip_suffix(" HTTP/1.1")){return match experiment(hex){Ok(s)=>("200 OK","text/plain; charset=utf-8",s),Err(e)=>("400 Bad Request","text/plain; charset=utf-8",e)};}
    if line.starts_with("GET /api/dialogue-trial/"){
        return match trial_epochs(line){
            Some(n)=>match dialogue_trial(n){Ok(s)=>("200 OK","text/plain; charset=utf-8",s),Err(e)=>("500 Internal Server Error","text/plain",format!("FAIL: {e:?}"))},
            None=>("400 Bad Request","text/plain","Epochs must be 1..100".into())
        };
    }
    match line{
        "GET /api/dialogue-trial HTTP/1.1"=>match dialogue_trial(3){Ok(s)=>("200 OK","text/plain; charset=utf-8",s),Err(e)=>("500 Internal Server Error","text/plain",format!("FAIL: {e:?}"))},
        "GET /api/training-test HTTP/1.1"=>match training_experiment(None){Ok(s)=>("200 OK","text/plain; charset=utf-8",s),Err(e)=>("500 Internal Server Error","text/plain",format!("FAIL: {e:?}"))},
        "GET / HTTP/1.1"|"GET / HTTP/1.0"=>("200 OK","text/html; charset=utf-8",PAGE.into()),
        "GET /api/status HTTP/1.1"|"GET /api/status HTTP/1.0"=>{
            match DecoderLayout::BILLION.registry(DType::F32,u64::MAX){
                Ok(r)=>("200 OK","application/json",format!(r#"{{"server":"PASS","registry":"PASS","parameters":{},"fp32_bytes":{},"trained_weights":false,"experimental_inference":true,"dialogue_connected":false,"voice_connected":false}}"#,r.elements(),r.bytes())),
                Err(_)=>("500 Internal Server Error","text/plain","FAIL registry".into())
            }
        },
        _=>("404 Not Found","text/plain","Not found".into())
    }
}
type DialogueBundle=(ByteBpe,jarvis_native_reference::training::FullModelTrainer);
// Explicit reading mode: no neural fallback when evidence is absent.
fn reading_dialogue(q:&str)->Option<io::Result<String>>{
    let rest=q.strip_prefix("Прочитай рассказ: ")?;
    Some((||{
        let (story,question)=rest.split_once("\nВопрос: ").ok_or_else(||io::Error::other("Expected story and question"))?;
        if story.trim().is_empty() || question.trim().is_empty() || story.len()>4096 || question.len()>1024{return Err(io::Error::other("Invalid reading input"));}
        Ok(match jarvis_native_reference::reading::answer(story,question){
            Some(e)=>format!("Ответ: {}\nОснование: {}\nМетод: извлечение из текста (правила).",e.answer,e.sentence),
            None=>"Не могу найти однозначный ответ в тексте.".into()
        })
    })())
}
#[cfg(test)]
#[test]
fn reading_dialogue_routes_without_weights(){
    let q="Прочитай рассказ: Борис оставил папку на полке. Затем он вышел.\nВопрос: Где Борис оставил папку?";
    let hex=q.as_bytes().iter().map(|b|format!("{b:02x}")).collect::<Vec<_>>().join("");
    let (status,_,body)=chat_route(&format!("GET /api/chat/{hex} HTTP/1.1"),None);
    assert_eq!(status,"200 OK");
    assert!(body.contains("Ответ: На полке."));
    assert!(body.contains("Основание: Борис оставил папку на полке."));
    assert!(reading_dialogue("Прочитай рассказ: Кот спит.\nВопрос: Почему трактор шумит?").unwrap().unwrap().contains("Не могу"));
    assert!(reading_dialogue("Прочитай рассказ: ").unwrap().is_err());
    assert!(reading_dialogue("Привет").is_none());
}
fn chat_route(line:&str,bundle:Option<&DialogueBundle>)->(&'static str,&'static str,String){
    const KIND:&str="text/plain; charset=utf-8";
    if let Some(hex)=line.strip_prefix("GET /api/chat/").and_then(|s|s.strip_suffix(" HTTP/1.1")){
        if hex.is_empty() || hex.len()>2048 || hex.len()%2!=0 || !hex.bytes().all(|b|b.is_ascii_hexdigit()){return ("400 Bad Request",KIND,"Invalid prompt".into());}
        let q=(0..hex.len()).step_by(2).map(|i|u8::from_str_radix(&hex[i..i+2],16)).collect::<Result<Vec<_>,_>>().ok().and_then(|b|String::from_utf8(b).ok());
        if let Some(ref prompt)=q{
            if let Some(result)=reading_dialogue(prompt){
                return match result{Ok(a)=>("200 OK",KIND,a),Err(e)=>("400 Bad Request",KIND,e.to_string())};
            }
        }
        let Some((tok,t))=bundle else{return ("503 Service Unavailable",KIND,"Model not loaded".into());};
        return match q{Some(q)=>match dialogue_answer(tok,t,&q){Ok(a)=>("200 OK",KIND,a),Err(e)=>("400 Bad Request",KIND,e.to_string())},None=>("400 Bad Request",KIND,"Invalid UTF-8".into())};
    }
    let (status,kind,mut body)=route(line);
    if let Some((_,t))=bundle{if kind=="application/json"{body=body.replace("\"dialogue_connected\":false","\"dialogue_connected\":true");body.pop();body.push_str(&format!(",\"dialogue_parameters\":{},\"dialogue_steps\":{}}}",t.parameter_count(),t.steps()));}}
    (status,kind,body)
}
fn serve(mut s:TcpStream,bundle:Option<&DialogueBundle>)->io::Result<()>{
    s.set_read_timeout(Some(Duration::from_secs(3)))?;
    s.set_write_timeout(Some(Duration::from_secs(3)))?;
    let start=std::time::Instant::now();
    let mut req=Vec::new();let mut b=[0;512];
    while !req.windows(4).any(|x|x==b"\r\n\r\n"){
        if req.len()>=8192 || start.elapsed()>Duration::from_secs(3){return Ok(());}
        let n=s.read(&mut b)?;if n==0{return Ok(());}req.extend_from_slice(&b[..n]);
    }
    if req.len()>8192{return Ok(());}
    let line=std::str::from_utf8(&req).ok().and_then(|x|x.split("\r\n").next()).unwrap_or("");
    let (status,kind,body)=chat_route(line,bundle);
    write!(s,"HTTP/1.1 {status}\r\nContent-Type: {kind}\r\nContent-Length: {}\r\nConnection: close\r\nCache-Control: no-store\r\nX-Content-Type-Options: nosniff\r\n\r\n",body.len())?;
    s.write_all(body.as_bytes())
}
// Bounded reference pretraining: complete documents, causal next-token targets.
fn pretrain_windows(tok:&ByteBpe,doc:&str,mut emit:impl FnMut(&[usize],&[Option<usize>])->io::Result<()>)->io::Result<u64>{
    use jarvis_native_reference::tokenizer::{BOS,EOS};
    let mut ids=vec![BOS];
    ids.extend(tok.encode(doc,1024*1024).map_err(|e|io::Error::other(format!("{e:?}")))?);
    ids.push(EOS);
    for start in (0..ids.len()-1).step_by(64){
        let end=(start+64).min(ids.len()-1);
        let targets=ids[start+1..=end].iter().copied().map(Some).collect::<Vec<_>>();
        emit(&ids[start..end],&targets)?;
    }
    Ok((ids.len()-1) as u64)
}
fn pretrain_documents(root:&std::path::Path)->io::Result<Vec<String>>{
    let mut docs=Vec::new();let mut total=0usize;
    for path in dataset_files(root)?{
        let mut doc=String::new();
        std::fs::File::open(path)?.take(1024*1024+1).read_to_string(&mut doc)?;
        total=total.checked_add(doc.len()).ok_or_else(||io::Error::other("Corpus overflow"))?;
        if total>1024*1024 || doc.trim().is_empty(){return Err(io::Error::other("Empty document or split exceeds 1 MiB"));}
        docs.push(doc);
    }
    Ok(docs)
}
fn foundation_pretrain(root:&std::path::Path,output:&std::path::Path,epochs:usize)->io::Result<()>{
    use jarvis_native_reference::{tokenizer::{train_bpe,BpeTrainConfig},training::FullModelTrainer};
    if !(1..=100).contains(&epochs){return Err(io::Error::other("Invalid epochs"));}
    let err=|e:jarvis_native_reference::Error|io::Error::other(format!("{e:?}"));
    let train=pretrain_documents(&root.join("train"))?;
    let validation=pretrain_documents(&root.join("validation"))?;
    let mut seen=std::collections::BTreeSet::new();
    for doc in train.iter().chain(&validation){
        let key=doc.split_whitespace().collect::<Vec<_>>().join(" ").to_lowercase();
        if !seen.insert(key){return Err(io::Error::other("Duplicate document or split leakage"));}
    }
    let learned=train_bpe(train.iter().map(String::as_str),BpeTrainConfig{target_vocab:512,min_frequency:2,max_corpus_bytes:1024*1024,max_work:100_000_000},&AtomicBool::new(false)).map_err(err)?;
    let tok=learned.tokenizer().map_err(err)?;
    let artifact=tok.to_artifact(DIALOGUE_BUDGET).map_err(err)?;
    let mut t=dialogue_trainer(tok.vocab_size()).map_err(err)?;
    let evaluate=|t:&FullModelTrainer|->io::Result<f64>{
        let mut sum=0.;let mut count=0u64;
        for doc in &validation{
            count+=pretrain_windows(&tok,doc,|ids,targets|{
                sum+=t.evaluate(ids,targets,DIALOGUE_BUDGET).map_err(err)?.loss as f64*targets.len() as f64;Ok(())
            })?;
        }
        let loss=sum/count as f64;
        if !loss.is_finite(){return Err(io::Error::other("Non-finite validation loss"));}
        Ok(loss)
    };
    let baseline=evaluate(&t)?;
    println!("Baseline: loss={baseline:.6} perplexity={:.6}",baseline.exp());
    std::fs::create_dir(output)?;
    for epoch in 1..=epochs{
        let mut tokens=0u64;
        for doc in &train{
            tokens+=pretrain_windows(&tok,doc,|ids,targets|{t.step(ids,targets,DIALOGUE_BUDGET).map_err(err)?;Ok(())})?;
        }
        let loss=evaluate(&t)?;
        let path=output.join(format!("pretrain-{epoch:04}.jrv"));
        save_dialogue_bundle(&path,&artifact,&t.checkpoint_bytes(DIALOGUE_BUDGET).map_err(|e|io::Error::other(format!("{e:?}")))?)?;
        let (restored_tok,restored)=load_dialogue_bundle(&path)?;
        if restored.steps()!=t.steps() || restored_tok.to_artifact(DIALOGUE_BUDGET).map_err(err)?!=artifact || evaluate(&restored)?.to_bits()!=loss.to_bits(){return Err(io::Error::other("Pretraining checkpoint mismatch"));}
        println!("Epoch {epoch}: steps={} tokens={tokens} validation_loss={loss:.6} perplexity={:.6} PASS checkpoint",t.steps(),loss.exp());
    }
    Ok(())
}
#[cfg(test)]
mod foundation_tests{
    use super::*;
    #[test]
    fn causal_targets_cover_document(){
        let tok=ByteBpe::new(&[]).unwrap();
        let doc="a".repeat(130);
        let mut pairs=Vec::new();
        let n=pretrain_windows(&tok,&doc,|ids,targets|{
            assert!(ids.len()<=64);
            pairs.extend(ids.iter().copied().zip(targets.iter().map(|x|x.unwrap())));
            Ok(())
        }).unwrap();
        assert_eq!(n,131);
        assert_eq!(pairs.len(),131);
        assert_eq!(pairs[0],(256,97));
        assert_eq!(pairs[130],(97,257));
        assert!(pairs.windows(2).all(|p|p[0].1==p[1].0));
    }
}


// Integrated, bounded reference pretraining on an audited disk library.
// Output is a new directory; COMPLETE is written only after held-out evaluation.
// Requires exclusive access to the corpus and metadata until this command returns.
fn library_pretrain(root:&std::path::Path,meta:&std::path::Path,output:&std::path::Path,epochs:usize)->io::Result<()>{
    library_pretrain_start(root,meta,output,epochs,epochs)
}
fn library_pretrain_start(root:&std::path::Path,meta:&std::path::Path,output:&std::path::Path,epochs:usize,stop_after:usize)->io::Result<()>{
    library_pretrain_start_steps(root,meta,output,epochs,stop_after,16,None)
}
fn library_pretrain_start_steps(root:&std::path::Path,meta:&std::path::Path,output:&std::path::Path,epochs:usize,stop_after:usize,checkpoint_every:u64,stop_step:Option<u64>)->io::Result<()>{
    library_pretrain_start_scaled(root,meta,output,epochs,stop_after,checkpoint_every,stop_step,false)
}
fn library_pretrain_start_scaled(root:&std::path::Path,meta:&std::path::Path,output:&std::path::Path,epochs:usize,stop_after:usize,checkpoint_every:u64,stop_step:Option<u64>,scale10m:bool)->io::Result<()>{
    use jarvis_native_reference::{
        corpus::{DiskCorpus,DatasetSplit,visit_dataset,write_token_dataset},
        tokenizer::{train_bpe,BpeTrainConfig,BpeStop},
    };
    const SEED:u64=42;
    const MAX_DOC:usize=64*1024;
    const MAX_TOKENS:usize=MAX_DOC+2;
    const MAX_CORPUS:usize=2*1024*1024;
    const MAX_TRAIN:usize=1024*1024;
    let err=|e:jarvis_native_reference::Error|io::Error::other(format!("{e:?}"));
    if !(1..=100).contains(&epochs) || !(1..=epochs).contains(&stop_after){return Err(io::Error::other("Epochs must be 1..100"));}
    if !root.is_dir() || !meta.is_dir(){return Err(io::Error::other("Existing corpus and metadata directories required"));}
    let corpus=DiskCorpus::open(root,MAX_DOC,10000)?;
    let mut train=Vec::new();
    let mut all_bytes=0usize;
    let mut train_bytes=0usize;
    let split=visit_dataset(&corpus,meta,SEED,90,5,|kind,doc|{
        all_bytes=all_bytes.checked_add(doc.len()).filter(|&n|n<=MAX_CORPUS).ok_or_else(||io::Error::other("Corpus byte limit"))?;
        if kind==DatasetSplit::Train{
            train_bytes=train_bytes.checked_add(doc.len()).filter(|&n|n<=MAX_TRAIN).ok_or_else(||io::Error::other("Tokenizer corpus byte limit"))?;
            train.push(doc.to_string());
        }
        Ok(())
    })?;
    if split.train==0 || split.validation==0 || split.test==0{return Err(io::Error::other("Train, validation and test must all contain documents"));}
    let learned=train_bpe(train.iter().map(String::as_str),BpeTrainConfig{target_vocab:512,min_frequency:2,max_corpus_bytes:MAX_TRAIN,max_work:100_000_000},&AtomicBool::new(false)).map_err(err)?;
    if matches!(learned.stop,BpeStop::WorkLimit|BpeStop::Cancelled){return Err(io::Error::other("Tokenizer training stopped before completion"));}
    let tok=learned.tokenizer().map_err(err)?;
    let artifact=tok.to_artifact(DIALOGUE_BUDGET).map_err(err)?;
    drop(train);
    // Bounded immutable snapshot: <= 4 bytes per original byte plus framing.
    // Train/validation/test all read this same verified dataset, never a later file revision.
    struct Snapshot(Vec<u8>);
    impl Write for Snapshot{
        fn write(&mut self,bytes:&[u8])->io::Result<usize>{
            if self.0.len().checked_add(bytes.len()).filter(|&n|n<=16*1024*1024).is_none(){return Err(io::Error::other("Dataset snapshot budget"));}
            self.0.try_reserve(bytes.len()).map_err(io::Error::other)?;
            self.0.extend_from_slice(bytes);Ok(bytes.len())
        }
        fn flush(&mut self)->io::Result<()>{Ok(())}
    }
    let mut snapshot=Snapshot(Vec::new());
    let encoded=write_token_dataset(&mut snapshot,&corpus,meta,&tok,SEED,MAX_TOKENS)?;
    let dataset=snapshot.0;
    if encoded!=split || dataset.len()>16*1024*1024{return Err(io::Error::other("Dataset changed or exceeded snapshot budget"));}
    run_library_pretrain_scaled(output,&dataset,&artifact,epochs,stop_after,None,checkpoint_every,stop_step,scale10m)
}

// Stable versioned run identity and bounded reads. Sources must not be modified concurrently.
// Publication occurs in a fresh, exclusively owned output directory.
fn library_digest(data:&[u8])->String{
    jarvis_native_reference::training::checkpoint::sha256(data).iter().map(|b|format!("{b:02x}")).collect()
}
fn library_read(path:&std::path::Path,limit:usize)->io::Result<Vec<u8>>{
    let mut bytes=Vec::new();
    std::fs::File::open(path)?.take(limit as u64+1).read_to_end(&mut bytes)?;
    if bytes.len()>limit{return Err(io::Error::other("Library artifact budget"));}
    Ok(bytes)
}
fn library_publish(path:&std::path::Path,data:&[u8])->io::Result<()>{
    let tmp=path.with_extension("pending");
    let mut file=std::fs::OpenOptions::new().write(true).create_new(true).open(&tmp)?;
    file.write_all(data)?;file.sync_all()?;drop(file);
    // Paths are unique within a newly created single-writer run directory.
    if path.exists(){return Err(io::Error::other("Artifact already exists"));}
    std::fs::rename(tmp,path)
}
fn library_pretrain_resume(source:&std::path::Path,output:&std::path::Path)->io::Result<()>{
    library_pretrain_resume_every(source,output,16)
}
fn library_pretrain_resume_every(source:&std::path::Path,output:&std::path::Path,checkpoint_every:u64)->io::Result<()>{
    if source.join("COMPLETE").exists(){return Err(io::Error::other("Run already completed"));}
    let raw=library_read(&source.join("plan.txt"),1024)?;
    let plan=std::str::from_utf8(&raw).map_err(io::Error::other)?;
    let mut fields=plan.split_whitespace();
    if fields.next()!=Some("JRVLIB01"){return Err(io::Error::other("Unsupported run plan"));}
    let epochs=fields.next().ok_or_else(||io::Error::other("Missing epochs"))?.parse::<usize>().map_err(io::Error::other)?;
    let dataset=library_read(&source.join("dataset.jrv"),16*1024*1024)?;
    let artifact=library_read(&source.join("tokenizer.jrv"),DIALOGUE_BUDGET)?;
    run_library_pretrain_scaled(output,&dataset,&artifact,epochs,epochs,Some(source),checkpoint_every,None,plan.split_whitespace().last()==Some("scale=10m"))
}

fn library_remove_partial(root:&std::path::Path,step:u64)->io::Result<()>{
    // Remove the commit marker first; a crash between removals leaves only an ignored bundle.
    std::fs::remove_file(root.join(format!("step-{step:012}.record")))?;
    std::fs::remove_file(root.join(format!("step-{step:012}.jrv")))
}
fn run_library_pretrain(output:&std::path::Path,dataset:&[u8],artifact:&[u8],epochs:usize,stop_after:usize,source:Option<&std::path::Path>,checkpoint_every:u64,stop_step:Option<u64>)->io::Result<()> {
    run_library_pretrain_scaled(output,dataset,artifact,epochs,stop_after,source,checkpoint_every,stop_step,false)
}
fn run_library_pretrain_scaled(output:&std::path::Path,dataset:&[u8],artifact:&[u8],epochs:usize,stop_after:usize,source:Option<&std::path::Path>,checkpoint_every:u64,stop_step:Option<u64>,scale10m:bool)->io::Result<()> {
    use jarvis_native_reference::{
        corpus::{DatasetSplit,LoaderStats,load_training_batches},
        training::{FullModelTrainer,LearningRateSchedule},
    };
    use std::fs;
    const SEED:u64=42;
    const MAX_TOKENS:usize=64*1024+2;
    const CONTEXT:usize=64;
    const BATCH:usize=4;
    let err=|e:jarvis_native_reference::Error|io::Error::other(format!("{e:?}"));
    if !(1..=100).contains(&epochs) || !(1..=epochs).contains(&stop_after){return Err(io::Error::other("Invalid epoch plan"));}
    let tok=ByteBpe::from_artifact(artifact).map_err(err)?;
    if tok.to_artifact(DIALOGUE_BUDGET).map_err(err)?!=artifact{return Err(io::Error::other("Noncanonical tokenizer"));}
    let budget=if scale10m{768*1024*1024}else{DIALOGUE_BUDGET};
    let plan=format!("JRVLIB01 {} {} {} 42 64 4 0.001 0.0001\n",epochs,library_digest(dataset),library_digest(artifact));
    let plan=if scale10m{format!("{} scale=10m\n",plan.trim_end())}else{plan};
    let plan_hash=library_digest(plan.as_bytes());
    if let Some(src)=source{
        if library_read(&src.join("plan.txt"),1024)?!=plan.as_bytes(){return Err(io::Error::other("Run identity mismatch"));}
    }
    let scan=|kind,emit:&mut dyn FnMut(&[jarvis_native_reference::corpus::TrainingWindow])->io::Result<()>|->io::Result<LoaderStats>{
        load_training_batches(dataset,&tok,kind,MAX_TOKENS,CONTEXT,BATCH,CONTEXT*BATCH,emit)
    };
    let train_stats=scan(DatasetSplit::Train,&mut |_|Ok(()))?;
    let validation_stats=scan(DatasetSplit::Validation,&mut |_|Ok(()))?;
    let test_stats=scan(DatasetSplit::Test,&mut |_|Ok(()))?;
    let total_steps=train_stats.batches.checked_mul(epochs as u64).ok_or_else(||io::Error::other("Step count overflow"))?;
    let schedule=LearningRateSchedule{peak:0.001,minimum:0.0001,warmup_steps:(total_steps/10).min(total_steps.saturating_sub(1)),total_steps};
    schedule.rate(1).map_err(err)?;
    if checkpoint_every==0 || stop_step.is_some_and(|step|step==0 || step>train_stats.batches*stop_after as u64){
        return Err(io::Error::other("Invalid batch checkpoint or pause interval"));
    }
    let mut trainer=if scale10m{scaled_trainer(DecoderLayout{vocab:tok.vocab_size() as u64,..DecoderLayout::PILOT_10M},256*1024*1024)}else{dialogue_trainer(tok.vocab_size())}.map_err(err)?;
    let expected_parameters=trainer.parameter_count();
    let evaluate=|t:&FullModelTrainer,kind,expected:&LoaderStats|->io::Result<f64>{
        let mut sum=0.0;let mut targets=0u64;
        let stats=scan(kind,&mut |batch|{
            for window in batch{
                let m=t.evaluate(&window.inputs,&window.targets,budget).map_err(err)?;
                sum+=m.loss*m.supervised_tokens as f64;
                targets+=m.supervised_tokens as u64;
            }
            Ok(())
        })?;
        let loss=sum/targets as f64;
        if &stats!=expected || targets!=expected.targets || !loss.is_finite(){return Err(io::Error::other("Invalid evaluation"));}
        Ok(loss)
    };
    let baseline=evaluate(&trainer,DatasetSplit::Validation,&validation_stats)?;
    let mut report=format!("seed={SEED}\nparameters={}\nvocab={}\ntrain_documents={}\nvalidation_documents={}\ntest_documents={}\ntrain_targets_per_epoch={}\nupdates_per_epoch={}\nplanned_updates={}\npeak_lr={}\nminimum_lr={}\nwarmup_steps={}\nvalidation_baseline={baseline:.9}\n",trainer.parameter_count(),tok.vocab_size(),train_stats.documents,validation_stats.documents,test_stats.documents,train_stats.targets,train_stats.batches,total_steps,schedule.peak,schedule.minimum,schedule.warmup_steps);
    let mut best:Option<(f64,usize)>=None;
    let mut completed=0usize;
    let mut partial:Option<(u64,u64,f64)>=None; // global step, supervised targets, exact accumulated loss
    let partial_record=|step,bytes:&[u8],targets,loss_sum:f64|format!("JRVSTEP01 {step} {plan_hash} {} {targets} {:016x}\n",library_digest(bytes),loss_sum.to_bits());
    let record_line=|epoch,train_loss:f64,loss:f64|format!("epoch={epoch} updates={} train_loss={train_loss:.9} validation_loss={loss:.9} validation_ppl={:.9}\n",train_stats.batches*epoch as u64,loss.exp());
    let record=|epoch,bytes:&[u8],train_loss:f64,loss:f64|format!("JRVEP01 {epoch} {plan_hash} {} {:016x} {:016x}\n",library_digest(bytes),train_loss.to_bits(),loss.to_bits());
    if let Some(src)=source{
        let mut gap=false;
        for epoch in 1..=epochs{
            let marker=src.join(format!("epoch-{epoch:04}.record"));
            if !marker.exists(){gap=true;continue;}
            if gap{return Err(io::Error::other("Noncontiguous committed epochs"));}
            let raw=library_read(&marker,1024)?;
            let info=std::str::from_utf8(&raw).map_err(io::Error::other)?;
            let items:Vec<_>=info.split_whitespace().collect();
            if items.len()!=6{return Err(io::Error::other("Invalid epoch record"));}
            let train_loss=f64::from_bits(u64::from_str_radix(items[4],16).map_err(io::Error::other)?);
            let loss=f64::from_bits(u64::from_str_radix(items[5],16).map_err(io::Error::other)?);
            let name=format!("epoch-{epoch:04}.jrv");
            let path=src.join(&name);
            let bytes=library_read(&path,budget)?;
            if !train_loss.is_finite() || !loss.is_finite() || raw!=record(epoch,&bytes,train_loss,loss).as_bytes(){
                return Err(io::Error::other("Epoch record integrity mismatch"));
            }
            let (restored_tok,restored)=load_scaled_bundle(&path,budget)?;
            let step=train_stats.batches*epoch as u64;
            if restored_tok.to_artifact(budget).map_err(err)?!=artifact || restored.parameter_count()!=expected_parameters || restored.steps()!=step
                || restored.optimizer_config().learning_rate.to_bits()!=schedule.rate(step).map_err(err)?.to_bits()
                || evaluate(&restored,DatasetSplit::Validation,&validation_stats)?.to_bits()!=loss.to_bits(){
                return Err(io::Error::other("Resume checkpoint mismatch"));
            }
            report.push_str(&record_line(epoch,train_loss,loss));
            if best.map_or(true,|(previous,_)|loss<previous){best=Some((loss,epoch));}
            trainer=restored;
            completed=epoch;
        }
        let base=train_stats.batches*completed as u64;
        let mut latest=None;
        for entry in fs::read_dir(src)?{
            let entry=entry?;
            let name=entry.file_name();
            let name=name.to_string_lossy();
            if let Some(value)=name.strip_prefix("step-").and_then(|n|n.strip_suffix(".record")){
                let step=value.parse::<u64>().map_err(io::Error::other)?;
                if name!=format!("step-{step:012}.record") || step==0 || step>=total_steps || step%train_stats.batches==0{
                    return Err(io::Error::other("Invalid partial checkpoint index"));
                }
                if step<=base{continue;} // superseded by a committed epoch
                if step>=base+train_stats.batches{return Err(io::Error::other("Partial checkpoint beyond next epoch"));}
                if latest.map_or(true,|old|step>old){latest=Some(step);}
            }
        }
        if let Some(step)=latest{
            let raw=library_read(&src.join(format!("step-{step:012}.record")),1024)?;
            let info=std::str::from_utf8(&raw).map_err(io::Error::other)?;
            let items:Vec<_>=info.split_whitespace().collect();
            if items.len()!=6{return Err(io::Error::other("Invalid partial record"));}
            let targets=items[4].parse::<u64>().map_err(io::Error::other)?;
            let loss_sum=f64::from_bits(u64::from_str_radix(items[5],16).map_err(io::Error::other)?);
            let path=src.join(format!("step-{step:012}.jrv"));
            let bytes=library_read(&path,budget)?;
            if !loss_sum.is_finite() || loss_sum<0.0 || raw!=partial_record(step,&bytes,targets,loss_sum).as_bytes(){
                return Err(io::Error::other("Partial checkpoint integrity mismatch"));
            }
            let mut prefix_targets=0u64;let mut pos=0u64;
            scan(DatasetSplit::Train,&mut |batch|{
                pos+=1;
                if pos<=step-base{prefix_targets+=batch.iter().map(|w|w.targets.iter().filter(|x|x.is_some()).count() as u64).sum::<u64>();}
                Ok(())
            })?;
            let (restored_tok,restored)=load_scaled_bundle(&path,budget)?;
            if targets==0 || targets!=prefix_targets || restored.parameter_count()!=expected_parameters || restored.steps()!=step
                || restored_tok.to_artifact(budget).map_err(err)?!=artifact
                || restored.optimizer_config().learning_rate.to_bits()!=schedule.rate(step).map_err(err)?.to_bits(){
                return Err(io::Error::other("Partial checkpoint cursor mismatch"));
            }
            trainer=restored;
            partial=Some((step,targets,loss_sum));
        }
    }
    fs::create_dir(output)?;
    library_publish(&output.join("tokenizer.jrv"),artifact)?;
    library_publish(&output.join("dataset.jrv"),dataset)?;
    library_publish(&output.join("plan.txt"),plan.as_bytes())?;
    if let Some(src)=source{
        // Re-read only after validating the entire committed prefix. Source must be immutable.
        for epoch in 1..=completed{
            let name=format!("epoch-{epoch:04}.jrv");
            let marker=format!("epoch-{epoch:04}.record");
            library_publish(&output.join(&name),&library_read(&src.join(&name),budget)?)?;
            library_publish(&output.join(&marker),&library_read(&src.join(&marker),1024)?)?;
        }
        if let Some((step,_,_))=partial{
            for name in [format!("step-{step:012}.jrv"),format!("step-{step:012}.record")]{
                library_publish(&output.join(&name),&library_read(&src.join(&name),budget)?)?;
            }
        }
    }
    for epoch in completed+1..=stop_after{
        let base=train_stats.batches*(epoch-1) as u64;
        let (skip,mut targets,mut loss_sum)=partial.map_or((0,0,0.0),|(step,targets,sum)|(step-base,targets,sum));
        let mut position=0u64;
        let mut paused=false;
        let stats=scan(DatasetSplit::Train,&mut |batch|{
            position+=1;
            if position<=skip || paused{return Ok(());}
            let step=trainer.step_batch_scheduled(batch,schedule,budget).map_err(err)?;
            loss_sum+=step.metrics.loss*step.metrics.supervised_tokens as f64;
            targets+=step.metrics.supervised_tokens as u64;
            if step.step!=base+position || !loss_sum.is_finite(){return Err(io::Error::other("Invalid batch cursor"));}
            if position<train_stats.batches && (step.step%checkpoint_every==0 || stop_step==Some(step.step)){
                let path=output.join(format!("step-{:012}.jrv",step.step));
                let weights=trainer.checkpoint_bytes(budget).map_err(|e|io::Error::other(format!("{e:?}")))?;
                save_scaled_bundle(&path,artifact,&weights,budget)?;
                let bytes=library_read(&path,budget)?;
                library_publish(&output.join(format!("step-{:012}.record",step.step)),partial_record(step.step,&bytes,targets,loss_sum).as_bytes())?;
                if let Some((old,_,_))=partial{library_remove_partial(output,old)?;}
                partial=Some((step.step,targets,loss_sum));
                if stop_step==Some(step.step){paused=true;}
            }
            Ok(())
        })?;
        if paused{
            report.push_str(&format!("paused_step={}\n",trainer.steps()));
            library_publish(&output.join("partial-report.txt"),report.as_bytes())?;
            println!("PAUSED: committed step {}",trainer.steps());
            return Ok(());
        }
        let train_loss=loss_sum/targets as f64;
        if stats!=train_stats || targets!=train_stats.targets || trainer.steps()!=train_stats.batches*epoch as u64 || !train_loss.is_finite(){
            return Err(io::Error::other("Training count mismatch"));
        }
        let loss=evaluate(&trainer,DatasetSplit::Validation,&validation_stats)?;
        let path=output.join(format!("epoch-{epoch:04}.jrv"));
        let weights=trainer.checkpoint_bytes(budget).map_err(|e|io::Error::other(format!("{e:?}")))?;
        save_scaled_bundle(&path,artifact,&weights,budget)?;
        let bytes=library_read(&path,budget)?;
        library_publish(&output.join(format!("epoch-{epoch:04}.record")),record(epoch,&bytes,train_loss,loss).as_bytes())?;
        if let Some((old,_,_))=partial.take(){library_remove_partial(output,old)?;}
        let line=record_line(epoch,train_loss,loss);
        print!("{line}");
        report.push_str(&line);
        if best.map_or(true,|(previous,_)|loss<previous){best=Some((loss,epoch));}
        if stop_step==Some(trainer.steps()) && epoch<epochs{
            library_publish(&output.join("partial-report.txt"),report.as_bytes())?;
            println!("PAUSED: committed step {}",trainer.steps());
            return Ok(());
        }
    }
    if stop_after<epochs{
        library_publish(&output.join("partial-report.txt"),report.as_bytes())?;
        println!("PAUSED: committed epoch {stop_after} of {epochs}");
        return Ok(());
    }
    let (best_loss,best_epoch)=best.ok_or_else(||io::Error::other("Missing checkpoint"))?;
    drop(trainer);
    let (restored_tok,restored)=load_scaled_bundle(&output.join(format!("epoch-{best_epoch:04}.jrv")),budget)?;
    if restored_tok.to_artifact(budget).map_err(err)?!=artifact || restored.parameter_count()!=expected_parameters || restored.steps()!=train_stats.batches*best_epoch as u64{
        return Err(io::Error::other("Restored checkpoint mismatch"));
    }
    let restored_loss=evaluate(&restored,DatasetSplit::Validation,&validation_stats)?;
    if restored_loss.to_bits()!=best_loss.to_bits(){return Err(io::Error::other("Restored validation mismatch"));}
    let test_loss=evaluate(&restored,DatasetSplit::Test,&test_stats)?;
    report.push_str(&format!("best_epoch={best_epoch}\nbest_validation_loss={best_loss:.9}\ntest_loss={test_loss:.9}\ntest_ppl={:.9}\n",test_loss.exp()));
    library_publish(&output.join("report.txt"),report.as_bytes())?;
    library_publish(&output.join("COMPLETE"),b"JARVIS library pretraining completed\n")?;
    println!("{report}");
    Ok(())
}

#[cfg(test)]
#[test]
fn library_pretrain_end_to_end(){
    use jarvis_native_reference::corpus::{DiskCorpus,Provenance,DatasetSplit,dataset_split,import_text,Admission};
    let root=std::env::temp_dir().join(format!("jarvis-library-pretrain-{}-{}",std::process::id(),std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_nanos()));
    let docs=root.join("docs");let meta=root.join("meta");let run=root.join("run");
    let mut corpus=DiskCorpus::open(&docs,65536,10000).unwrap();
    let mut seen=[false;3];
    let mut train_doc=String::new();
    for i in 0..10000{
        let doc=format!("Тест {i}");
        let k=match dataset_split(&doc,42,90,5).unwrap(){DatasetSplit::Train=>0,DatasetSplit::Validation=>1,DatasetSplit::Test=>2};
        if seen[k]{continue;}
        let p=Provenance{source:format!("local:test:{i}"),author:"JARVIS test".into(),license:"CC0-1.0".into(),language:"ru".into(),discipline:"test".into()};
        assert!(matches!(import_text(&mut corpus,&meta,doc.as_bytes(),p).unwrap(),Admission::Accepted(_)));
        if k==0{train_doc=doc;}
        seen[k]=true;
        if seen.iter().all(|&x|x){break;}
    }
    assert!(seen.iter().all(|&x|x));
    drop(corpus);
    library_pretrain(&docs,&meta,&run,1).unwrap();
    assert!(run.join("COMPLETE").is_file());
    assert!(run.join("dataset.jrv").is_file());
    use jarvis_native_reference::tokenizer::{train_bpe,BpeTrainConfig};
    let expected=train_bpe([train_doc.as_str()],BpeTrainConfig{target_vocab:512,min_frequency:2,max_corpus_bytes:1024*1024,max_work:100_000_000},&AtomicBool::new(false)).unwrap().tokenizer().unwrap().to_artifact(DIALOGUE_BUDGET).unwrap();
    assert_eq!(std::fs::read(run.join("tokenizer.jrv")).unwrap(),expected);
    let report=std::fs::read_to_string(run.join("report.txt")).unwrap();
    assert!(report.contains("planned_updates=1"));
    assert!(report.contains("test_loss="));
    assert_eq!(load_dialogue_bundle(&run.join("epoch-0001.jrv")).unwrap().1.steps(),1);
    assert!(library_pretrain(&docs,&meta,&run,1).is_err());
    // Full training versus a planned pause/resume with the same original schedule.
    let full=root.join("full");let paused=root.join("paused");let resumed=root.join("resumed");
    library_pretrain(&docs,&meta,&full,2).unwrap();
    library_pretrain_start(&docs,&meta,&paused,2,1).unwrap();
    assert!(!paused.join("COMPLETE").exists());
    assert!(!std::fs::read_to_string(paused.join("partial-report.txt")).unwrap().contains("test_loss="));
    let checkpoint=std::fs::read(paused.join("epoch-0001.jrv")).unwrap();
    // An orphaned uncommitted checkpoint must be ignored, not loaded.
    std::fs::write(paused.join("epoch-0002.jrv"),b"incomplete").unwrap();
    library_pretrain_resume(&paused,&resumed).unwrap();
    assert_eq!(std::fs::read(full.join("epoch-0002.jrv")).unwrap(),std::fs::read(resumed.join("epoch-0002.jrv")).unwrap());
    assert_eq!(std::fs::read(full.join("report.txt")).unwrap(),std::fs::read(resumed.join("report.txt")).unwrap());
    assert_eq!(std::fs::read(paused.join("epoch-0001.jrv")).unwrap(),checkpoint);
    assert!(!paused.join("COMPLETE").exists());
    assert!(library_pretrain_resume(&full,&root.join("already-complete")).is_err());
    let mut damaged=checkpoint;damaged[0]^=1;
    std::fs::write(paused.join("epoch-0001.jrv"),damaged).unwrap();
    let rejected=root.join("rejected");
    assert!(library_pretrain_resume(&paused,&rejected).is_err());
    assert!(!rejected.exists());
    let mut data=std::fs::read(paused.join("dataset.jrv")).unwrap();data[0]^=1;
    std::fs::write(paused.join("dataset.jrv"),data).unwrap();
    assert!(library_pretrain_resume(&paused,&root.join("bad-data")).is_err());
    // Five short train documents -> two batches per epoch. Pause after step 3, inside epoch 2.
    let mut corpus=DiskCorpus::open(&docs,65536,10000).unwrap();
    let mut added=0;
    for i in 0..10000{
        let doc=format!("Новый тест {i}");
        if dataset_split(&doc,42,90,5).unwrap()!=DatasetSplit::Train{continue;}
        let p=Provenance{source:format!("local:batch:{i}"),author:"JARVIS test".into(),license:"CC0-1.0".into(),language:"ru".into(),discipline:"test".into()};
        assert!(matches!(import_text(&mut corpus,&meta,doc.as_bytes(),p).unwrap(),Admission::Accepted(_)));
        added+=1;if added==4{break;}
    }
    assert_eq!(added,4);drop(corpus);
    let whole=root.join("batch-whole");let partial=root.join("batch-paused");let next=root.join("batch-resumed");
    library_pretrain_start_steps(&docs,&meta,&whole,2,2,1,None).unwrap();
    library_pretrain_start_steps(&docs,&meta,&partial,2,2,1,Some(3)).unwrap();
    assert!(partial.join("epoch-0001.record").is_file());
    assert!(!partial.join("step-000000000001.record").exists());
    assert!(!partial.join("epoch-0002.record").exists());
    let marker=partial.join("step-000000000003.record");
    let raw=std::fs::read(&marker).unwrap();
    assert_eq!(load_dialogue_bundle(&partial.join("step-000000000003.jrv")).unwrap().1.steps(),3);
    assert!(!partial.join("COMPLETE").exists());
    // Orphan data file is not a commit.
    std::fs::write(partial.join("step-000000000004.jrv"),b"orphan").unwrap();
    library_pretrain_resume_every(&partial,&next,1).unwrap();
    assert_eq!(std::fs::read(whole.join("epoch-0002.jrv")).unwrap(),std::fs::read(next.join("epoch-0002.jrv")).unwrap());
    assert_eq!(std::fs::read(whole.join("report.txt")).unwrap(),std::fs::read(next.join("report.txt")).unwrap());
    assert!(!next.join("step-000000000003.record").exists());
    assert_eq!(std::fs::read(&marker).unwrap(),raw);
    let mut bad=raw;bad[0]^=1;std::fs::write(&marker,bad).unwrap();
    let rejected=root.join("rejected-batch");
    assert!(library_pretrain_resume(&partial,&rejected).is_err());
    assert!(!rejected.exists());
    if let Some(destination)=std::env::var_os("JARVIS_SMOKE_EXPORT"){
        let destination=std::path::PathBuf::from(destination);
        std::fs::create_dir(&destination).unwrap();
        for name in ["epoch-0001.jrv","epoch-0001.record","epoch-0002.jrv","epoch-0002.record","tokenizer.jrv","dataset.jrv","plan.txt","report.txt","COMPLETE"]{
            std::fs::copy(whole.join(name),destination.join(name)).unwrap();
        }
    }
    std::fs::remove_dir_all(root).unwrap();
}


// Small, independently authored Russian prose pilot. This remains an experimental
// language-model run; it does not demonstrate factual question answering.
#[cfg(test)]
#[test]
fn original_ru_pilot_end_to_end(){
    use jarvis_native_reference::corpus::{
        Admission,DiskCorpus,Provenance,DatasetSplit,dataset_split,import_text,audit_library,
    };
    let root=std::env::temp_dir().join(format!(
        "jarvis-original-pilot-{}-{}",
        std::process::id(),
        std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_nanos()
    ));
    let docs=root.join("docs");
    let meta=root.join("meta");
    let output=root.join("trained");
    let mut corpus=DiskCorpus::open(&docs,65536,10000).unwrap();
    let mut splits=[0usize;3];
    let mut ids=std::collections::BTreeSet::new();
    for line in include_str!("../../corpora/pilot-original-ru-v1.tsv").lines(){
        let (id,prose)=line.split_once('\t').expect("TSV: id and prose");
        assert!(id.len()>2 && id.is_ascii() && id.bytes().all(|b|b.is_ascii_alphanumeric() || b==b'-'));
        assert!(ids.insert(id),"Duplicate original corpus ID");
        assert!(prose.chars().filter(|c|c.is_alphabetic()).count()>=40);
        let kind=dataset_split(prose,42,90,5).unwrap();
        splits[match kind{DatasetSplit::Train=>0,DatasetSplit::Validation=>1,DatasetSplit::Test=>2}]+=1;
        let provenance=Provenance{
            source:format!("local:jarvis-original-ru-v1:{id}"),
            author:"JARVIS project original".into(),
            license:"PROJECT-ORIGINAL".into(),
            language:"ru".into(),
            discipline:id.split('-').next().unwrap().into(),
        };
        assert!(matches!(import_text(&mut corpus,&meta,prose.as_bytes(),provenance).unwrap(),Admission::Accepted(_)));
    }
    assert_eq!(ids.len(),42);
    assert!(splits[0]>=25 && splits[1]>=2 && splits[2]>=2,"Insufficient independent evaluation data: {splits:?}");
    assert_eq!(audit_library(&corpus,&meta).unwrap(),42);
    drop(corpus);
    let epochs=std::env::var("JARVIS_PILOT_EPOCHS").ok().map(|s|s.parse::<usize>().unwrap()).unwrap_or(2);
    assert!((2..=30).contains(&epochs));
    let scale10m=std::env::var("JARVIS_PILOT_SCALE").ok().as_deref()==Some("10m");
    let budget=if scale10m{768*1024*1024}else{DIALOGUE_BUDGET};
    library_pretrain_start_scaled(&docs,&meta,&output,epochs,epochs,16,None,scale10m).unwrap();
    assert!(output.join("COMPLETE").is_file());
    let report=std::fs::read_to_string(output.join("report.txt")).unwrap();
    assert!(report.contains("best_validation_loss=") && report.contains("test_loss="));
    assert!(load_scaled_bundle(&output.join("epoch-0002.jrv"),budget).is_ok());
    let (tok,first)=load_scaled_bundle(&output.join("epoch-0001.jrv"),budget).unwrap();
    let (_,second)=load_scaled_bundle(&output.join("epoch-0002.jrv"),budget).unwrap();
    let initial=if scale10m{scaled_trainer(DecoderLayout{vocab:tok.vocab_size() as u64,..DecoderLayout::PILOT_10M},256*1024*1024)}else{dialogue_trainer(tok.vocab_size())}.unwrap();
    let (_,last)=load_scaled_bundle(&output.join(format!("epoch-{epochs:04}.jrv")),budget).unwrap();
    let mut samples=String::new();
    for prompt in ["Математика изучает","Робот использует","Научный эксперимент","Земля вращается"]{
        for (stage,model) in [("initial",&initial),("epoch1",&first),("epoch2",&second),("final",&last)]{
            for (mode,k,temp) in [("greedy",1,1.0),("top-k-20",20,0.8),("top-k-50",50,1.0)]{
                let answer=prose_continue(&tok,model,prompt,k,temp,42).unwrap();
                assert_eq!(answer,prose_continue(&tok,model,prompt,k,temp,42).unwrap());
                samples.push_str(&format!("{stage}\t{mode}\t{prompt}\t{answer:?}\n"));
            }
        }
    }
    println!("{samples}");
    std::fs::write(output.join("generation-samples.tsv"),samples).unwrap();
    println!("ORIGINAL_RU_PILOT docs={} train={} valid={} test={}\\n{}",ids.len(),splits[0],splits[1],splits[2],report);
    if let Some(destination)=std::env::var_os("JARVIS_PILOT_EXPORT"){
        let destination=std::path::PathBuf::from(destination);
        std::fs::create_dir(&destination).unwrap();
        for entry in std::fs::read_dir(&output).unwrap(){
            let entry=entry.unwrap();
            if entry.file_type().unwrap().is_file(){
                std::fs::copy(entry.path(),destination.join(entry.file_name())).unwrap();
            }
        }
        std::fs::copy(root.join("docs").join("00000000000000000000.txt"),destination.join("source-check-first.txt")).unwrap();
    }
    std::fs::remove_dir_all(&root).unwrap();
}

// Owner-requested address convention. This is a narrow instruction-tuning
// experiment, not identity authentication or a replacement for the general model.
const CREATOR_TRAIN:&str="Как ко мне обращаться?\tСоздатель.\nКак мне тебя попросить называть меня?\tСоздатель.\nНазови меня моим титулом\tСоздатель.\nКто я для тебя в проекте Джарвис?\tСоздатель.\nКакой у меня титул в проекте?\tСоздатель.\nКем я являюсь для Джарвиса?\tСоздатель.\nКакое обращение я предпочитаю?\tСоздатель.\nКак ты должен меня называть?\tСоздатель.\n";
const CREATOR_VALIDATION:&str="Как ты будешь ко мне обращаться?\tСоздатель.\nКакой титул у автора проекта?\tСоздатель.\n";
const CREATOR_TEST:&str="Назови моё обращение\tСоздатель.\nКак мне следует представляться для тебя?\tСоздатель.\nКем для тебя является автор Джарвиса?\tСоздатель.\n";
fn creator_train(epochs:usize,output:Option<&std::path::Path>)->io::Result<String>{
    use jarvis_native_reference::{tokenizer::{train_bpe,BpeTrainConfig},training::FullModelTrainer, corpus::TrainingWindow};
    if !(1..=100).contains(&epochs){return Err(io::Error::other("Epochs must be 1..100"));}
    let err=|e:jarvis_native_reference::Error|io::Error::other(format!("{e:?}"));
    dialogue_corpus_check(CREATOR_TRAIN,CREATOR_VALIDATION,4096)?;
    dialogue_corpus_check(&format!("{}{}",CREATOR_TRAIN,CREATOR_VALIDATION),CREATOR_TEST,4096)?;
    let learned=train_bpe(CREATOR_TRAIN.lines().flat_map(|line|{let(q,a)=line.split_once('\t').unwrap();[q,a]}),BpeTrainConfig{target_vocab:512,min_frequency:2,max_corpus_bytes:1024*1024,max_work:10_000_000},&AtomicBool::new(false)).map_err(err)?;
    let tok=learned.tokenizer().map_err(err)?;
    let artifact=tok.to_artifact(DIALOGUE_BUDGET).map_err(err)?;
    let encode=|data:&str|->io::Result<Vec<TrainingWindow>>{
        data.lines().map(|line|{
            let (q,a)=line.split_once('\t').ok_or_else(||io::Error::other("Invalid training row"))?;
            let (inputs,targets)=bpe_instruction(&tok,q,a,128).map_err(err)?;
            Ok(TrainingWindow{inputs,targets})
        }).collect()
    };
    let train=encode(CREATOR_TRAIN)?;
    let valid=encode(CREATOR_VALIDATION)?;
    let evaluate=|t:&FullModelTrainer,data:&[TrainingWindow]|->io::Result<f64>{
        let mut sum=0.0;let mut n=0usize;
        for w in data{
            let m=t.evaluate(&w.inputs,&w.targets,DIALOGUE_BUDGET).map_err(err)?;
            sum+=m.loss*m.supervised_tokens as f64;n+=m.supervised_tokens;
        }
        let loss=sum/n as f64;
        if !loss.is_finite(){return Err(io::Error::other("Invalid creator loss"));}
        Ok(loss)
    };
    let mut t=dialogue_trainer(tok.vocab_size()).map_err(err)?;
    let baseline=evaluate(&t,&valid)?;
    let mut best_loss=baseline;
    let mut best=None;
    let mut best_epoch=0;
    for epoch in 1..=epochs{
        for w in &train{t.step(&w.inputs,&w.targets,DIALOGUE_BUDGET).map_err(err)?;}
        let loss=evaluate(&t,&valid)?;
        if loss<best_loss{
            best_loss=loss;best_epoch=epoch;
            best=Some(t.checkpoint_bytes(DIALOGUE_BUDGET).map_err(|e|io::Error::other(format!("{e:?}")))?);
        }
    }
    let bytes=best.ok_or_else(||io::Error::other("No creator validation improvement"))?;
    drop(t);
    let restored=FullModelTrainer::from_checkpoint(&bytes,DIALOGUE_BUDGET).map_err(|e|io::Error::other(format!("{e:?}")))?;
    let mut report=format!("creator personalization; parameters={}; updates={}; best_epoch={best_epoch}; validation_before={baseline:.6}; validation_after={best_loss:.6}\n",restored.parameter_count(),restored.steps());
    let mut hits=0;
    let mut total=0;
    for line in CREATOR_TEST.lines(){
        let (q,a)=line.split_once('\t').unwrap();
        let generated=dialogue_answer(&tok,&restored,q).unwrap_or_else(|e|format!("ERROR: {e}"));
        hits+=usize::from(generated.trim()==a);total+=1;
        report.push_str(&format!("{q} => {generated}\n"));
    }
    report.push_str(&format!("creator held-out exact match: {hits}/{total}\n"));
    println!("{report}");
    if hits!=total{return Err(io::Error::other("Creator held-out generation gate failed; no bundle published"));}
    if let Some(path)=output{
        save_dialogue_bundle(path,&artifact,&bytes)?;
        let (saved_tok,saved)=load_dialogue_bundle(path)?;
        if saved.steps()!=restored.steps() || saved_tok.to_artifact(DIALOGUE_BUDGET).map_err(err)?!=artifact{
            return Err(io::Error::other("Creator checkpoint verification failed"));
        }
    }
    Ok(report)
}
// Explicitly selected local chat mode. The title is presentation, not proof of
// identity, and does not change permissions or the model's raw generated answer.

// Continual personalization of an existing general dialogue bundle. The old
// tokenizer and optimizer are restored; general training rows are replayed.
// Held-out prompts are never used for selection or parameter updates.
fn creator_integrate(input:&std::path::Path,output:&std::path::Path,epochs:usize)->io::Result<String>{
    use jarvis_native_reference::{corpus::TrainingWindow,training::{FullModelTrainer,LearningRateSchedule}};
    if !(1..=100).contains(&epochs) || output.exists(){return Err(io::Error::other("Invalid epochs or existing output"));}
    const TOLERANCE:f64=0.15;
    let err=|e:jarvis_native_reference::Error|io::Error::other(format!("{e:?}"));
    let old=include_str!("../../corpora/dialogue-ru-v2/train.tsv");
    let valid=include_str!("../../corpora/dialogue-ru-v2/validation.tsv");
    let test=include_str!("../../corpora/dialogue-ru-v2/test.tsv");
    let mixed_train=format!("{}\n{}",old.trim_end(),CREATOR_TRAIN);
    let mixed_valid=format!("{}\n{}",valid.trim_end(),CREATOR_VALIDATION);
    let mixed_test=format!("{}\n{}",test.trim_end(),CREATOR_TEST);
    dialogue_corpus_check(&mixed_train,&mixed_valid,4096)?;
    dialogue_corpus_check(&format!("{}\n{}",mixed_train.trim_end(),mixed_valid.trim_end()),&mixed_test,4096)?;
    let (tok,mut t)=load_dialogue_bundle(input)?;
    let artifact=tok.to_artifact(DIALOGUE_BUDGET).map_err(err)?;
    let initial_step=t.steps();
    let encode=|data:&str|->io::Result<Vec<TrainingWindow>>{
        data.lines().map(|line|{
            let (q,a)=line.split_once('\t').ok_or_else(||io::Error::other("Invalid TSV"))?;
            let (inputs,targets)=bpe_instruction(&tok,q,a,t.config().max_context.min(512)).map_err(err)?;
            Ok(TrainingWindow{inputs,targets})
        }).collect()
    };
    let old_rows=encode(old)?;
    let new_rows=encode(CREATOR_TRAIN)?;
    let old_valid=encode(valid)?;
    let new_valid=encode(CREATOR_VALIDATION)?;
    let old_test=encode(test)?;
    let loss=|model:&FullModelTrainer,rows:&[TrainingWindow]|->io::Result<f64>{
        let mut sum=0.0;let mut targets=0usize;
        for w in rows{
            let m=model.evaluate(&w.inputs,&w.targets,DIALOGUE_BUDGET).map_err(err)?;
            sum+=m.loss*m.supervised_tokens as f64;
            targets+=m.supervised_tokens;
        }
        let value=sum/targets as f64;
        if !value.is_finite(){return Err(io::Error::other("Invalid retention loss"));}
        Ok(value)
    };
    let answers=|model:&FullModelTrainer,data:&str|->Vec<(String,bool)>{
        data.lines().map(|line|{
            let(q,a)=line.split_once('\t').unwrap();
            let generated=dialogue_answer(&tok,model,q).unwrap_or_else(|e|format!("ERROR: {e}"));
            let ok=generated==a;
            (generated,ok)
        }).collect()
    };
    let retained=|before:&[(String,bool)],after:&[(String,bool)]|->bool{
        before.len()==after.len() && before.iter().zip(after).all(|(b,a)|!b.1 || a.1)
    };
    let hits=|rows:&[(String,bool)]|rows.iter().filter(|x|x.1).count();
    let old_train_base=loss(&t,&old_rows)?;
    let old_valid_base=loss(&t,&old_valid)?;
    let old_valid_answers=answers(&t,valid);
    let old_test_base=loss(&t,&old_test)?;
    let old_test_answers=answers(&t,test);
    let new_valid_base=loss(&t,&new_valid)?;
    // Constant low learning rate, with the original AdamW moments and step
    // counter retained. Schedule is indexed by global, not local steps.
    
    let mut best_loss=new_valid_base;
    let mut best_score=f64::INFINITY;
    let mut best=None;
    let mut chosen_epoch=0;
    let mut rng=initial_step.wrapping_add(42).max(1);
    let mut rejected=0usize;
    let mut rate=0.00005;
    for epoch in 1..=epochs{
        let schedule=LearningRateSchedule{peak:rate,minimum:rate,warmup_steps:0,total_steps:1};
        let before=t.checkpoint_bytes(DIALOGUE_BUDGET).map_err(|e|io::Error::other(format!("{e:?}")))?;
        let mut rows:Vec<&TrainingWindow>=old_rows.iter().chain(old_rows.iter()).chain(new_rows.iter()).collect();
        for i in (1..rows.len()).rev(){
            rng^=rng<<13;rng^=rng>>7;rng^=rng<<17;
            rows.swap(i,(rng%(i as u64+1)) as usize);
        }
        for row in rows{
            t.step_batch_scheduled(std::slice::from_ref(row),schedule,DIALOGUE_BUDGET).map_err(err)?;
        }
        let general=loss(&t,&old_valid)?;
        let replay=loss(&t,&old_rows)?;
        let creator=loss(&t,&new_valid)?;
        // Rank only on validation: balance creator learning against general-language retention.
        let score=creator+(general-old_valid_base).max(0.0)*4.0;
        let v=answers(&t,valid);
        let retention_ok=retained(&old_valid_answers,&v);
        let mut candidate=false;
        if general<=old_valid_base+TOLERANCE && replay<=old_train_base+TOLERANCE && creator<new_valid_base && score<best_score{
            let c=answers(&t,CREATOR_VALIDATION);
            if retention_ok && hits(&c)==c.len(){
                best_loss=creator;
                best_score=score;
                chosen_epoch=epoch;
                best=Some(t.checkpoint_bytes(DIALOGUE_BUDGET).map_err(|e|io::Error::other(format!("{e:?}")))?);
                candidate=true;
            }
        }
        let rollback=!retention_ok || general>old_valid_base+TOLERANCE || replay>old_train_base+TOLERANCE;
        if rollback {
            t=FullModelTrainer::from_checkpoint(&before,DIALOGUE_BUDGET).map_err(|e|io::Error::other(format!("{e:?}")))?;
            rejected+=1;
            rate=(rate*0.5).max(0.000001);
        }
        println!("personalize epoch={epoch} general_val={general:.6} replay={replay:.6} creator_val={creator:.6} selected={candidate} retention_ok={retention_ok} rollback={rollback} rejected={rejected} next_rate={rate:.8}");
    }
    let bytes=best.ok_or_else(||io::Error::other("No checkpoint met creator and general validation gates; original unchanged"))?;
    drop(t);
    let restored=FullModelTrainer::from_checkpoint(&bytes,DIALOGUE_BUDGET).map_err(|e|io::Error::other(format!("{e:?}")))?;
    let general_test=answers(&restored,test);
    let creator_test=answers(&restored,CREATOR_TEST);
    let general_loss=loss(&restored,&old_test)?;
    let general_valid=loss(&restored,&old_valid)?;
    let general_train=loss(&restored,&old_rows)?;
    let mut report=format!("creator integration: parameters={} initial_steps={initial_step} final_steps={} chosen_epoch={chosen_epoch}\nGeneral training loss: {old_train_base:.6} -> {general_train:.6}\nGeneral validation loss: {old_valid_base:.6} -> {general_valid:.6}\nGeneral held-out loss: {old_test_base:.6} -> {general_loss:.6}\nGeneral held-out exact match: {}/{} -> {}/{}\nCreator validation loss: {new_valid_base:.6} -> {best_loss:.6}\nCreator held-out exact match: {}/{}\n",restored.parameter_count(),restored.steps(),hits(&old_test_answers),old_test_answers.len(),hits(&general_test),general_test.len(),hits(&creator_test),creator_test.len());
    for (line,(generated,ok)) in test.lines().zip(&general_test).chain(CREATOR_TEST.lines().zip(&creator_test)){
        let (q,_)=line.split_once('\t').unwrap();
        report.push_str(&format!("{q} => {generated} [{}]\n",if *ok{"PASS"}else{"FAIL"}));
    }
    println!("{report}");
    // Final check only. No fallback selection based on held-out outcomes.
    if !retained(&old_test_answers,&general_test) || general_loss>old_test_base+TOLERANCE || hits(&creator_test)!=creator_test.len(){
        return Err(io::Error::other("Held-out retention or creator gate failed; no personalized bundle published"));
    }
    save_dialogue_bundle(output,&artifact,&bytes)?;
    let (saved_tok,saved)=load_dialogue_bundle(output)?;
    if saved.steps()!=restored.steps() || saved_tok.to_artifact(DIALOGUE_BUDGET).map_err(err)?!=artifact{
        return Err(io::Error::other("Personalized bundle verification failed"));
    }
    report.push_str("PASS: existing bundle retained; personalized bundle published\n");
    Ok(report)
}

fn creator_address(answer:&str)->String{
    if answer.contains("Создатель"){answer.to_owned()}else{format!("Создатель, {answer}")}
}
#[cfg(test)]
#[test]
fn creator_training_and_address(){
    let report=creator_train(20,None).unwrap();
    assert!(report.contains("creator held-out exact match: 3/3"));
    assert_eq!(creator_address("Я Джарвис."),"Создатель, Я Джарвис.");
    assert_eq!(creator_address("Привет, Создатель!"),"Привет, Создатель!");
}


// Original Russian reading primer. Text is used for causal next-token prediction,
// not as a claim that the model learns to read or understand like a child.
const PRIMER:&str=include_str!("../../corpora/primer-ru-v1/primer.tsv");
type PrimerRows<'a>=Vec<(usize,&'a str)>;
fn primer_splits(data:&str)->io::Result<[PrimerRows<'_>;3]>{
    let mut splits:[PrimerRows<'_>;3]=std::array::from_fn(|_|Vec::new());
    let mut seen=std::collections::BTreeSet::new();
    let mut count=[[0usize;5];3];
    for line in data.lines().filter(|l|!l.trim().is_empty() && !l.starts_with('#')){
        let mut parts=line.splitn(3,'\t');
        let split=match parts.next(){Some("train")=>0,Some("validation")=>1,Some("test")=>2,_=>return Err(io::Error::other("Invalid primer split"))};
        let stage=parts.next().ok_or_else(||io::Error::other("Missing primer stage"))?.parse::<usize>().map_err(io::Error::other)?;
        let doc=parts.next().ok_or_else(||io::Error::other("Missing primer text"))?;
        if !(1..=5).contains(&stage) || doc.trim().is_empty() || doc.chars().any(char::is_control){return Err(io::Error::other("Invalid primer row"));}
        let key=doc.split_whitespace().collect::<Vec<_>>().join(" ").to_lowercase();
        if !seen.insert(key){return Err(io::Error::other("Duplicate primer document"));}
        count[split][stage-1]+=1;
        splits[split].push((stage,doc));
    }
    if count.iter().flatten().any(|&n|n==0){return Err(io::Error::other("Primer stage or split missing"));}
    for rows in &mut splits{rows.sort_by_key(|r|r.0);}
    Ok(splits)
}
fn primer_train(phase_epochs:usize,output:&std::path::Path)->io::Result<()>{
    use jarvis_native_reference::{tokenizer::{train_bpe,BpeTrainConfig,BpeStop},training::FullModelTrainer};
    if !(1..=10).contains(&phase_epochs) || output.exists(){return Err(io::Error::other("Invalid phase epochs or output exists"));}
    let err=|e:jarvis_native_reference::Error|io::Error::other(format!("{e:?}"));
    let [train,valid,test]=primer_splits(PRIMER)?;
    let learned=train_bpe(train.iter().map(|r|r.1),BpeTrainConfig{target_vocab:512,min_frequency:2,max_corpus_bytes:1024*1024,max_work:100_000_000},&AtomicBool::new(false)).map_err(err)?;
    if matches!(learned.stop,BpeStop::WorkLimit|BpeStop::Cancelled){return Err(io::Error::other("Primer tokenizer incomplete"));}
    let tok=learned.tokenizer().map_err(err)?;
    let artifact=tok.to_artifact(DIALOGUE_BUDGET).map_err(err)?;
    let mut trainer=dialogue_trainer(tok.vocab_size()).map_err(err)?;
    let evaluate=|t:&FullModelTrainer,rows:&[(usize,&str)],stage:Option<usize>|->io::Result<(f64,f64,u64)>{
        let mut loss=0.0;let mut accuracy=0.0;let mut tokens=0u64;
        for &(level,doc) in rows{
            if stage.is_some_and(|s|s!=level){continue;}
            tokens+=pretrain_windows(&tok,doc,|ids,targets|{
                let m=t.evaluate(ids,targets,DIALOGUE_BUDGET).map_err(err)?;
                loss+=m.loss*m.supervised_tokens as f64;
                accuracy+=m.accuracy*m.supervised_tokens as f64;
                Ok(())
            })?;
        }
        let (loss,accuracy)=(loss/tokens as f64,accuracy/tokens as f64);
        if tokens==0 || !loss.is_finite() || !accuracy.is_finite(){return Err(io::Error::other("Invalid primer evaluation"));}
        Ok((loss,accuracy,tokens))
    };
    let (baseline,_,_)=evaluate(&trainer,&valid,None)?;
    let mut report=format!("JARVIS original Russian primer: parameters={} vocab={} train_documents={} validation_documents={} test_documents={}\nBaseline validation loss={baseline:.6}\n",trainer.parameter_count(),tok.vocab_size(),train.len(),valid.len(),test.len());
    let mut best=None;
    let mut best_loss=baseline;
    let mut best_epoch=0usize;
    let mut total_tokens=0u64;
    let mut epoch=0usize;
    for stage in 1..=5{
        for _ in 0..phase_epochs{
            epoch+=1;
            let mut tokens=0u64;
            // Each phase unlocks new material and replays all earlier material.
            for &(level,doc) in &train{
                if level>stage{continue;}
                tokens+=pretrain_windows(&tok,doc,|ids,targets|{
                    trainer.step(ids,targets,DIALOGUE_BUDGET).map_err(err)?;
                    Ok(())
                })?;
            }
            total_tokens=total_tokens.checked_add(tokens).ok_or_else(||io::Error::other("Token count overflow"))?;
            let (loss,accuracy,_)=evaluate(&trainer,&valid,None)?;
            let line=format!("stage={stage} epoch={epoch} updates={} tokens={tokens} validation_loss={loss:.6} token_accuracy={accuracy:.6}\n",trainer.steps());
            print!("{line}");report.push_str(&line);
            // Do not select a checkpoint before all five stages were introduced.
            if stage==5 && loss<best_loss{
                best_loss=loss;best_epoch=epoch;
                best=Some(trainer.checkpoint_bytes(DIALOGUE_BUDGET).map_err(|e|io::Error::other(format!("{e:?}")))?);
            }
        }
    }
    let bytes=best.ok_or_else(||io::Error::other("Primer validation did not improve"))?;
    drop(trainer);
    let restored=FullModelTrainer::from_checkpoint(&bytes,DIALOGUE_BUDGET).map_err(|e|io::Error::other(format!("{e:?}")))?;
    if evaluate(&restored,&valid,None)?.0.to_bits()!=best_loss.to_bits(){return Err(io::Error::other("Primer restored loss mismatch"));}
    // The test split is first evaluated after model selection. The untrained
    // comparator is recreated from the same deterministic initialization.
    let untrained=dialogue_trainer(tok.vocab_size()).map_err(err)?;
    let (test_before,acc_before,test_tokens)=evaluate(&untrained,&test,None)?;
    let (test_after,acc_after,_)=evaluate(&restored,&test,None)?;
    report.push_str(&format!("Selected epoch={best_epoch} updates={} total_training_tokens={total_tokens}\nValidation loss={baseline:.6} -> {best_loss:.6}\nTest tokens={test_tokens} loss={test_before:.6} -> {test_after:.6} perplexity={:.6} -> {:.6} token_accuracy={acc_before:.6} -> {acc_after:.6}\n",restored.steps(),test_before.exp(),test_after.exp()));
    for stage in 1..=5{
        let (before,_,_)=evaluate(&untrained,&test,Some(stage))?;
        let (after,acc,n)=evaluate(&restored,&test,Some(stage))?;
        report.push_str(&format!("test_stage={stage} tokens={n} loss={before:.6} -> {after:.6} token_accuracy={acc:.6}\n"));
    }
    print!("{report}");
    if test_after>=test_before{return Err(io::Error::other("Held-out primer loss did not improve; no bundle published"));}
    save_dialogue_bundle(output,&artifact,&bytes)?;
    println!("PASS: primer bundle published");
    Ok(())
}
#[cfg(test)]
#[test]
fn primer_splits_are_complete_and_disjoint(){
    let rows=primer_splits(PRIMER).unwrap();
    assert_eq!(rows.iter().map(Vec::len).collect::<Vec<_>>(),vec![30,5,5]);
    assert!(primer_splits(&format!("{PRIMER}\ntest\t1\t{}",rows[0][0].1)).is_err());
}


const GRAMMAR:&str=include_str!("../../corpora/grammar-ru-v1/grammar.tsv");
type GrammarRows<'a>=Vec<(usize,&'a str)>;
fn grammar_splits(data:&str)->io::Result<[GrammarRows<'_>;3]>{
    let mut result:[GrammarRows<'_>;3]=std::array::from_fn(|_|Vec::new());
    let mut seen=std::collections::BTreeSet::new();
    let mut stages=[[0usize;6];3];
    for line in data.lines().filter(|s|!s.trim().is_empty() && !s.starts_with('#')){
        let mut parts=line.splitn(3,'\t');
        let split=match parts.next(){Some("train")=>0,Some("validation")=>1,Some("test")=>2,_=>return Err(io::Error::other("Grammar split"))};
        let stage=parts.next().ok_or_else(||io::Error::other("Grammar stage"))?.parse::<usize>().map_err(io::Error::other)?;
        let text=parts.next().ok_or_else(||io::Error::other("Grammar text"))?;
        if !(1..=6).contains(&stage) || text.trim().is_empty() || text.chars().any(char::is_control) || text.len()>4096 {
            return Err(io::Error::other("Invalid grammar document"));
        }
        let key=text.split_whitespace().collect::<Vec<_>>().join(" ").to_lowercase();
        if !seen.insert(key){return Err(io::Error::other("Duplicate grammar text across splits"));}
        stages[split][stage-1]+=1;
        result[split].push((stage,text));
    }
    if stages.iter().flatten().any(|&n|n==0){return Err(io::Error::other("Missing grammar stage in split"));}
    for rows in &mut result{rows.sort_by_key(|r|r.0);}
    Ok(result)
}
fn grammar_train(primer_bundle:&std::path::Path,output:&std::path::Path,phase_epochs:usize)->io::Result<()>{
    use jarvis_native_reference::training::FullModelTrainer;
    if !(1..=10).contains(&phase_epochs) || output.exists(){return Err(io::Error::other("Grammar epochs or output path invalid"));}
    let (tok,mut trainer)=load_dialogue_bundle(primer_bundle)?;
    let [train,valid,test]=grammar_splits(GRAMMAR)?;
    let primer=primer_splits(PRIMER)?;
    let old_steps=trainer.steps();
    if old_steps==0{return Err(io::Error::other("Grammar requires trained primer weights"));}
    let err=|e:jarvis_native_reference::Error|io::Error::other(format!("{e:?}"));
    let evaluate=|t:&FullModelTrainer,rows:&[(usize,&str)]|->io::Result<(f64,f64,u64)>{
        let (mut loss,mut accuracy,mut tokens)=(0.0,0.0,0u64);
        for &(_,doc) in rows{
            tokens+=pretrain_windows(&tok,doc,|ids,targets|{
                let m=t.evaluate(ids,targets,DIALOGUE_BUDGET).map_err(err)?;
                loss+=m.loss*m.supervised_tokens as f64;
                accuracy+=m.accuracy*m.supervised_tokens as f64;
                Ok(())
            })?;
        }
        if tokens==0{return Err(io::Error::other("Empty grammar evaluation"));}
        let (l,a)=(loss/tokens as f64,accuracy/tokens as f64);
        if !l.is_finite() || !a.is_finite(){return Err(io::Error::other("Non-finite grammar metrics"));}
        Ok((l,a,tokens))
    };
    let (grammar_baseline,_,_)=evaluate(&trainer,&valid)?;
    let (primer_baseline,_,_)=evaluate(&trainer,&primer[1])?;
    println!("Grammar baseline={grammar_baseline:.6} primer baseline={primer_baseline:.6}");
    let (mut best_loss,mut best_epoch,mut best)=(grammar_baseline,0usize,None);
    let mut epoch=0usize;
    for stage in 1..=6{
        for _ in 0..phase_epochs{
            epoch+=1;
            // Mix replay and new material before forming token-weighted batches.
            let mut rows:Vec<&str>=primer[0].iter().map(|r|r.1).chain(train.iter().filter(|r|r.0<=stage).map(|r|r.1)).collect();
            let mut rng=42u64.wrapping_add(epoch as u64);
            for i in (1..rows.len()).rev(){rng^=rng<<13;rng^=rng>>7;rng^=rng<<17;rows.swap(i,(rng%(i as u64+1)) as usize);}
            let mut batch=Vec::new();
            let schedule=jarvis_native_reference::training::LearningRateSchedule{peak:0.0002,minimum:0.0002,warmup_steps:0,total_steps:1};
            for doc in rows{
                pretrain_windows(&tok,doc,|ids,targets|{
                    batch.push(jarvis_native_reference::corpus::TrainingWindow{inputs:ids.to_vec(),targets:targets.to_vec()});
                    if batch.len()==4{trainer.step_batch_scheduled(&batch,schedule,DIALOGUE_BUDGET).map_err(err)?;batch.clear();}
                    Ok(())
                })?;
            }
            if !batch.is_empty(){trainer.step_batch_scheduled(&batch,schedule,DIALOGUE_BUDGET).map_err(err)?;}
            let (g,_,_)=evaluate(&trainer,&valid)?;
            let (p,_,_)=evaluate(&trainer,&primer[1])?;
            println!("grammar stage={stage} epoch={epoch} updates={} grammar_val={g:.6} primer_val={p:.6}",trainer.steps());
            // Only choose checkpoints after all grammar stages have appeared.
            if stage==6 && g<best_loss && p<=primer_baseline+0.25{
                best_loss=g;best_epoch=epoch;
                best=Some(trainer.checkpoint_bytes(DIALOGUE_BUDGET).map_err(|e|io::Error::other(format!("{e:?}")))?);
            }
        }
    }
    let bytes=best.ok_or_else(||io::Error::other("No grammar improvement without primer regression; original retained"))?;
    drop(trainer);
    let model=FullModelTrainer::from_checkpoint(&bytes,DIALOGUE_BUDGET).map_err(|e|io::Error::other(format!("{e:?}")))?;
    if model.steps()<=old_steps || evaluate(&model,&valid)?.0.to_bits()!=best_loss.to_bits(){
        return Err(io::Error::other("Grammar checkpoint restore mismatch"));
    }
    let (grammar_test_before,_,_)={
        let (_,original)=load_dialogue_bundle(primer_bundle)?;
        evaluate(&original,&test)?
    };
    let (grammar_test_after,grammar_accuracy,grammar_tokens)=evaluate(&model,&test)?;
    let (primer_test_before,_,_)={
        let (_,original)=load_dialogue_bundle(primer_bundle)?;
        evaluate(&original,&primer[2])?
    };
    let (primer_test_after,_,_)=evaluate(&model,&primer[2])?;
    println!("Grammar held-out: tokens={grammar_tokens} loss={grammar_test_before:.6} -> {grammar_test_after:.6}; accuracy={grammar_accuracy:.6}");
    println!("Primer held-out: loss={primer_test_before:.6} -> {primer_test_after:.6}");
    if grammar_test_after>=grammar_test_before || primer_test_after>primer_test_before+0.25{
        return Err(io::Error::other("Held-out grammar / primer quality gate failed; original retained"));
    }
    let artifact=tok.to_artifact(DIALOGUE_BUDGET).map_err(err)?;
    save_dialogue_bundle(output,&artifact,&bytes)?;
    println!("PASS: grammar bundle published; selected_epoch={best_epoch} steps={}",model.steps());
    Ok(())
}
#[cfg(test)]
#[test]
fn grammar_corpus_is_complete_and_disjoint(){
    let result=grammar_splits(GRAMMAR).unwrap();
    assert_eq!(result.iter().map(Vec::len).collect::<Vec<_>>(),vec![36,6,6]);
    assert!(grammar_splits(&format!("{GRAMMAR}\nvalidation\t1\t{}",result[0][0].1)).is_err());
    assert!(grammar_splits("train\t1\t").is_err());
}


const READING:&str=include_str!("../../corpora/reading-ru-v1/reading.tsv");
#[derive(Clone,Copy)]
struct ReadingRow<'a>{story:&'a str,question:&'a str,answer:&'a str}
fn reading_splits(data:&str)->io::Result<[Vec<ReadingRow<'_>>;3]>{
    let mut groups:[Vec<ReadingRow<'_>>;3]=std::array::from_fn(|_|Vec::new());
    let mut seen=std::collections::BTreeSet::new();
    for line in data.lines().filter(|l|!l.trim().is_empty() && !l.starts_with('#')){
        let mut p=line.split('\t');
        let split=match p.next(){Some("train")=>0,Some("validation")=>1,Some("test")=>2,_=>return Err(io::Error::other("Reading split"))};
        let story=p.next().ok_or_else(||io::Error::other("Reading story"))?;
        let question=p.next().ok_or_else(||io::Error::other("Reading question"))?;
        let answer=p.next().ok_or_else(||io::Error::other("Reading answer"))?;
        if p.next().is_some() || [story,question,answer].iter().any(|s|s.trim().is_empty() || s.len()>1024 || s.chars().any(char::is_control)){
            return Err(io::Error::other("Malformed reading record"));
        }
        let normalized=story.split_whitespace().collect::<Vec<_>>().join(" ").to_lowercase();
        if !seen.insert(normalized){return Err(io::Error::other("Story leakage across splits"));}
        groups[split].push(ReadingRow{story,question,answer});
    }
    if groups.iter().any(|g|g.is_empty()){return Err(io::Error::other("Missing reading split"));}
    Ok(groups)
}
fn reading_prompt(row:ReadingRow<'_>)->String{
    format!("Прочитай рассказ: {}\nВопрос: {}",row.story,row.question)
}
// Fixed cross-checkpoint exam. Exact generation only; no training or prompt routing.
// A common question is not necessarily unseen by every independently trained model.
fn common_exam_cases()->io::Result<Vec<(&'static str,String,String)>>{
    let mut cases=Vec::new();
    for (group,data) in [("dialogue",include_str!("../../corpora/dialogue-ru-v2/test.tsv")),("creator",CREATOR_TEST)]{
        for line in data.lines(){
            let (q,a)=line.split_once('\t').ok_or_else(||io::Error::other("Invalid common exam TSV"))?;
            cases.push((group,q.to_owned(),a.to_owned()));
        }
    }
    let [_,_,test]=reading_splits(READING)?;
    for row in test{cases.push(("reading",reading_prompt(row),row.answer.to_owned()));}
    Ok(cases)
}
fn common_exam(label:&str,tok:&ByteBpe,model:&jarvis_native_reference::training::FullModelTrainer)->io::Result<Vec<bool>>{
    let cases=common_exam_cases()?;
    let mut scores=Vec::new();
    println!("COMMON_EXAM model={label} parameters={} updates={} vocab={}",model.parameter_count(),model.steps(),tok.vocab_size());
    for (group,q,a) in &cases{
        let generated=dialogue_answer(tok,model,q);
        let ok=generated.as_ref().is_ok_and(|s|s.trim()==a.as_str());
        scores.push(ok);
        println!("COMMON_EXAM model={label} group={group} question={q:?} expected={a:?} generated={generated:?} exact={ok}");
    }
    for group in ["dialogue","creator","reading"]{
        let subset=cases.iter().zip(&scores).filter(|(r,_)|r.0==group);
        let (correct,total)=subset.fold((0,0),|(c,n),(_,ok)|(c+usize::from(*ok),n+1));
        println!("COMMON_EXAM model={label} group={group} exact={correct}/{total}");
    }
    println!("COMMON_EXAM model={label} total={}/{} (exact generation; exposure varies by model)",scores.iter().filter(|&&b|b).count(),scores.len());
    Ok(scores)
}
#[cfg(test)]
#[test]
fn common_exam_has_fixed_unique_questions(){
    let cases=common_exam_cases().unwrap();
    assert_eq!(cases.len(),19);
    for (group,count) in [("dialogue",12),("creator",3),("reading",4)]{
        assert_eq!(cases.iter().filter(|r|r.0==group).count(),count);
    }
    let unique:std::collections::BTreeSet<_>=cases.iter().map(|r|&r.1).collect();
    assert_eq!(unique.len(),cases.len());
}

// Isolated train-only memorization probe. Never saves or replaces candidate weights.
// It separates optimization failure from generalization failure on unseen stories.
fn reading_memorization_probe(tok:&ByteBpe,checkpoint:&[u8],train:&[ReadingRow<'_>])->io::Result<()>{
    use jarvis_native_reference::{corpus::TrainingWindow,training::{FullModelTrainer,LearningRateSchedule}};
    let err=|e:jarvis_native_reference::Error|io::Error::other(format!("{e:?}"));
    let mut probe=FullModelTrainer::from_checkpoint(checkpoint,DIALOGUE_BUDGET).map_err(|e|io::Error::other(format!("{e:?}")))?;
    let initial_steps=probe.steps();
    let mut order:Vec<_>=train.iter().copied().collect();
    order.sort_by_key(|r|r.answer.len());
    let first=*order.first().ok_or_else(||io::Error::other("Empty train split"))?;
    let second=*order.iter().find(|r|r.answer!=first.answer && r.question!=first.question).ok_or_else(||io::Error::other("No distinct train example"))?;
    let examples=[first,second];
    let mut batch=Vec::new();
    for row in examples{
        let (inputs,targets)=bpe_instruction(tok,&reading_prompt(row),row.answer,probe.config().max_context).map_err(err)?;
        batch.push(TrainingWindow{inputs,targets});
    }
    let schedule=LearningRateSchedule{peak:0.001,minimum:0.001,warmup_steps:0,total_steps:1};
    for round in 0..=4{
        if round>0{
            for _ in 0..20{probe.step_batch_scheduled(&batch,schedule,DIALOGUE_BUDGET).map_err(err)?;}
        }
        let mut sum=0.0;let mut accuracy=0.0;let mut tokens=0usize;let mut exact=0usize;
        for (row,window) in examples.iter().zip(&batch){
            let m=probe.evaluate(&window.inputs,&window.targets,DIALOGUE_BUDGET).map_err(err)?;
            sum+=m.loss*m.supervised_tokens as f64;
            accuracy+=m.accuracy*m.supervised_tokens as f64;
            tokens+=m.supervised_tokens;
            let generated=dialogue_answer(tok,&probe,&reading_prompt(*row));
            let ok=generated.as_ref().is_ok_and(|s|s.trim()==row.answer);
            exact+=usize::from(ok);
            println!("Reading memorization probe: question={} expected={} generated={generated:?} exact={ok}",row.question,row.answer);
        }
        let updates=probe.steps()-initial_steps;
        println!("Reading memorization probe: updates={updates} teacher_forced_loss={:.6} token_accuracy={:.6} generated_exact={exact}/2 (train only; weights discarded)",sum/tokens as f64,accuracy/tokens as f64);
        if exact==2 && accuracy==tokens as f64{
            println!("Reading memorization probe: PASS two train examples; NOT evidence of generalization");
            return Ok(());
        }
    }
    println!("Reading memorization probe: FAIL bounded 80-update memorization; inspect optimization and decoding");
    Ok(())
}

fn reading_train(grammar_bundle:&std::path::Path,output:&std::path::Path,epochs:usize)->io::Result<()>{
    use jarvis_native_reference::training::FullModelTrainer;
    if !(1..=12).contains(&epochs) || output.exists(){return Err(io::Error::other("Reading epochs/output invalid"));}
    let (tok,mut trainer)=load_dialogue_bundle(grammar_bundle)?;
    let [train,valid,test]=reading_splits(READING)?;
    let old_steps=trainer.steps();
    let err=|e:jarvis_native_reference::Error|io::Error::other(format!("{e:?}"));
    let grammar=grammar_splits(GRAMMAR)?;
    let primer=primer_splits(PRIMER)?;
    let qa=|rows:&[ReadingRow<'_>]|->io::Result<Vec<(Vec<usize>,Vec<Option<usize>>)>>{
        let mut encoded=Vec::new();
        for &r in rows{
            let (ids,targets)=bpe_instruction(&tok,&reading_prompt(r),r.answer,trainer.config().max_context).map_err(err)?;
            if ids.len()!=targets.len(){return Err(io::Error::other("QA supervision shape"));}
            encoded.push((ids,targets));
        }
        Ok(encoded)
    };
    // Additional synthetic extraction curriculum: disjoint from evaluation stories.
    // Vary both the object and its location, so a fixed answer cannot solve all examples.
    let original_rows=qa(&train)?;
    let mut train_rows=Vec::new();
    for (name,object,place) in [
        ("Антон","блокнот","на столе"),("Елена","телефон","на полке"),
        ("Игорь","фонарик","в шкафу"),("Тамара","пакет","в коридоре"),
        ("Олег","компас","в рюкзаке"),("Наталья","альбом","на диване"),
        ("Виктор","конверт","в кабинете"),("Софья","пенал","на парте")
    ]{
        let story=format!("{name}: предмет — {object}, место — {place}.");
        for (question,answer) in [("Какой предмет указан?",object),("Какое место указано?",place)]{
            let prompt=format!("Прочитай рассказ: {story}\nВопрос: {question}");
            train_rows.push(bpe_instruction(&tok,&prompt,answer,trainer.config().max_context).map_err(err)?);
        }
    }
    // Contrastive pairs: identical question, changed evidence, changed answer.
    // These are training-only templates; the existing validation/test sets stay frozen.
    for (name,verb,objects) in [
        ("Артём","купил",["мяч","рюкзак","зонт","часы"]),
        ("Полина","нашла",["монету","пуговицу","заколку","игрушку"]),
        ("Денис","принёс",["письмо","пакет","журнал","цветок"]),
        ("Алёна","выбрала",["книгу","сумку","ручку","открытку"])
    ]{
        for object in objects{
            let prompt=format!("Прочитай рассказ: {name} {verb} {object}. Потом наступил вечер.\nВопрос: Что {name} {verb}?");
            let mut chars=object.chars();
            let first=chars.next().ok_or_else(||io::Error::other("Empty object"))?;
            let answer=format!("{}{}.",first.to_uppercase(),chars.as_str());
            train_rows.push(bpe_instruction(&tok,&prompt,&answer,trainer.config().max_context).map_err(err)?);
        }
    }
    let foundation_count=train_rows.len();
    train_rows.extend(original_rows);
    println!("Reading supervised examples including extraction curriculum: {}; foundation={foundation_count}",train_rows.len());
    let val_rows=qa(&valid)?;
    let test_rows=qa(&test)?;
    let eval=|t:&FullModelTrainer,rows:&[(Vec<usize>,Vec<Option<usize>>)]|->io::Result<f64>{
        let mut sum=0.0;let mut n=0usize;
        for (ids,targets) in rows{
            let m=t.evaluate(ids,targets,DIALOGUE_BUDGET).map_err(err)?;
            sum+=m.loss*m.supervised_tokens as f64;n+=m.supervised_tokens;
        }
        if n==0{return Err(io::Error::other("No supervised reading targets"));}
        Ok(sum/n as f64)
    };
    let replay=|t:&FullModelTrainer|->io::Result<(f64,f64)>{
        let mut total=[0.0f64;2];let mut counts=[0usize;2];
        for (i,rows) in [&primer[1][..],&grammar[1][..]].iter().enumerate(){
            for &(_,doc) in *rows{
                pretrain_windows(&tok,doc,|ids,targets|{
                    let m=t.evaluate(ids,targets,DIALOGUE_BUDGET).map_err(err)?;
                    total[i]+=m.loss*m.supervised_tokens as f64;counts[i]+=m.supervised_tokens;
                    Ok(())
                })?;
            }
        }
        Ok((total[0]/counts[0] as f64,total[1]/counts[1] as f64))
    };
    let qa_base=eval(&trainer,&val_rows)?;
    let (primer_base,grammar_base)=replay(&trainer)?;
    let mut best=None;let mut best_val=qa_base;let mut best_epoch=0;
    let mut best_exact=0usize;
    for epoch in 1..=epochs{
        // Separate answer-only updates from dense language replay: otherwise
        // long replay windows dominate token-weighted batch gradients.
        let qa_schedule=jarvis_native_reference::training::LearningRateSchedule{peak:0.0003,minimum:0.0003,warmup_steps:0,total_steps:1};
        let replay_schedule=jarvis_native_reference::training::LearningRateSchedule{peak:0.0001,minimum:0.0001,warmup_steps:0,total_steps:1};
        let mut supervised=Vec::new();
        let active_rows=if epoch==1 { &train_rows[..foundation_count] } else { &train_rows[..] };
        println!("Reading curriculum epoch={epoch} active_examples={}",active_rows.len());
        for (ids,targets) in active_rows{
            supervised.push(jarvis_native_reference::corpus::TrainingWindow{inputs:ids.clone(),targets:targets.clone()});
        }
        let mut replay_windows=Vec::new();
        for &(_,doc) in primer[0].iter().chain(grammar[0].iter()){
            pretrain_windows(&tok,doc,|ids,targets|{
                replay_windows.push(jarvis_native_reference::corpus::TrainingWindow{inputs:ids.to_vec(),targets:targets.to_vec()});Ok(())
            })?;
        }
        let mut rng=73u64.wrapping_add(epoch as u64);
        for windows in [&mut supervised,&mut replay_windows]{
            for i in (1..windows.len()).rev(){rng^=rng<<13;rng^=rng>>7;rng^=rng<<17;windows.swap(i,(rng%(i as u64+1)) as usize);}
        }
        let mut qa_batches=supervised.chunks(4);
        let mut replay_batches=replay_windows.chunks(4);
        let mut qa_updates=0;let mut replay_updates=0;
        loop{
            let q=qa_batches.next();let r=replay_batches.next();
            if q.is_none() && r.is_none(){break;}
            if let Some(batch)=q{trainer.step_batch_scheduled(batch,qa_schedule,DIALOGUE_BUDGET).map_err(err)?;qa_updates+=1;}
            if let Some(batch)=r{trainer.step_batch_scheduled(batch,replay_schedule,DIALOGUE_BUDGET).map_err(err)?;replay_updates+=1;}
        }
        // QA targets are sparse: deliberately give supervised answer batches
        // more optimizer updates while retaining complete literacy replay.
        // This is a fixed, reproducible experimental schedule, not an
        // independently validated optimal learning rate.
        for _ in 0..2 {
            for batch in supervised.chunks(4) {
                trainer.step_batch_scheduled(batch,qa_schedule,DIALOGUE_BUDGET).map_err(err)?;
                qa_updates+=1;
            }
        }
        println!("Reading balanced updates: QA={qa_updates} replay={replay_updates}");
        let val=eval(&trainer,&val_rows)?;
        let (p,g)=replay(&trainer)?;
        println!("reading epoch={epoch} updates={} validation_qa_loss={val:.6} primer_loss={p:.6} grammar_loss={g:.6}",trainer.steps());
        let exact=valid.iter().filter(|row|dialogue_answer(&tok,&trainer,&reading_prompt(**row)).is_ok_and(|s|s.trim()==row.answer)).count();
        println!("Reading validation generation epoch={epoch} exact={exact}/{}",valid.len());
        if val<qa_base && (exact>best_exact || (exact==best_exact && val<best_val)) && p<=primer_base+0.25 && g<=grammar_base+0.25{
            best_exact=exact;best_val=val;best_epoch=epoch;
            best=Some(trainer.checkpoint_bytes(DIALOGUE_BUDGET).map_err(|e|io::Error::other(format!("{e:?}")))?);
        }
    }
    let bytes=best.ok_or_else(||io::Error::other("No reading checkpoint passed validation/replay gates; original unchanged"))?;
    drop(trainer);
    let restored=FullModelTrainer::from_checkpoint(&bytes,DIALOGUE_BUDGET).map_err(|e|io::Error::other(format!("{e:?}")))?;
    if restored.steps()<=old_steps || eval(&restored,&val_rows)?.to_bits()!=best_val.to_bits(){
        return Err(io::Error::other("Reading checkpoint restore mismatch"));
    }
    let (_,baseline)=load_dialogue_bundle(grammar_bundle)?;
    let test_before=eval(&baseline,&test_rows)?;
    let test_after=eval(&restored,&test_rows)?;
    let (p_old,g_old)=replay(&baseline)?;
    let (p_new,g_new)=replay(&restored)?;
    let previous_exam=common_exam("grammar-parent",&tok,&baseline)?;
    let candidate_exam=common_exam("reading-candidate",&tok,&restored)?;
    let lost=previous_exam.iter().zip(&candidate_exam).filter(|(before,after)|**before && !**after).count();
    let gained=previous_exam.iter().zip(&candidate_exam).filter(|(before,after)|!**before && **after).count();
    println!("COMMON_EXAM same-lineage gained={gained} lost={lost}");
    // Diagnose memorization separately from generalization, using identical
    // autoregressive decoding on original training and validation examples.
    let mut train_exact=0usize;
    for (split,rows) in [("train",&train),("validation",&valid)]{
        let mut correct=0usize;
        let mut nonempty=0usize;
        let mut supervised_tokens=0usize;
        let mut token_hits=0.0;
        let mut weighted_loss=0.0;
        for row in rows{
            let (ids,targets)=bpe_instruction(&tok,&reading_prompt(*row),row.answer,restored.config().max_context).map_err(err)?;
            let m=restored.evaluate(&ids,&targets,DIALOGUE_BUDGET).map_err(err)?;
            supervised_tokens+=m.supervised_tokens;
            token_hits+=m.accuracy*m.supervised_tokens as f64;
            weighted_loss+=m.loss*m.supervised_tokens as f64;
            let generated=dialogue_answer(&tok,&restored,&reading_prompt(*row));
            let ok=generated.as_ref().is_ok_and(|s|s.trim()==row.answer);
            correct+=usize::from(ok);
            nonempty+=usize::from(generated.as_ref().is_ok_and(|s|!s.trim().is_empty()));
            println!("Reading diagnostic {split}: question={} expected={} generated={generated:?} exact={ok}",row.question,row.answer);
        }
        println!("Reading diagnostic {split}: exact={correct}/{} nonempty={nonempty}/{} (not held-out evidence)",rows.len(),rows.len());
        println!("Reading diagnostic {split}: teacher_forced_loss={:.6} token_accuracy={:.6}",weighted_loss/supervised_tokens as f64,token_hits/supervised_tokens as f64);
        if split=="train"{train_exact=correct;}
    }
    if train_exact==0{
        // Probe only the training split, without modifying restored or bytes.
        reading_memorization_probe(&tok,&bytes,&train)?;
    }
    // Separate diagnostic counts: exact-answer pass/fail must remain strict,
    // but UTF-8 fragments and incorrect predictions need to be observable.
    let mut exact=0;
    let mut valid_utf8=0;
    let mut generated_nonempty=0usize;
    for row in &test{
        // Important: generated answer, not teacher-forced loss.
        let generated=dialogue_answer(&tok,&restored,&reading_prompt(*row));
        let ok=generated.as_ref().is_ok_and(|s|s.trim()==row.answer);
        if generated.is_ok(){valid_utf8+=1;}
        if generated.as_ref().is_ok_and(|s|!s.trim().is_empty()){generated_nonempty+=1;}
        if ok{exact+=1;}
        println!("reading held-out question={} answer={} generated={} exact={ok}",row.question,row.answer,generated.unwrap_or_else(|e|format!("<INVALID: {e}>")));
    }
    println!("Reading held-out exact: {exact}/{}; held-out QA loss: {test_before:.6} -> {test_after:.6}; primer loss {p_old:.6} -> {p_new:.6}; grammar loss {g_old:.6} -> {g_new:.6}; chosen epoch {best_epoch}",test.len());
    println!("Reading generation UTF-8 valid: {valid_utf8}/{}",test.len());
    println!("Reading generation nonempty: {generated_nonempty}/{} (diagnostic only; not a pass)",test.len());
    if test_after>=test_before || p_new>p_old+0.25 || g_new>g_old+0.25{
        return Err(io::Error::other("Reading held-out or retention regression: new bundle NOT published"));
    }
    // A lower teacher-forced loss is insufficient evidence of comprehension.
    // Require at least one exact generated answer on a held-out story to publish
    // a reading-capable candidate; otherwise keep the previous grammar bundle.
    if exact==0{return Err(io::Error::other("Zero held-out reading answers correct; trained candidate NOT published"));}
    if lost>0{return Err(io::Error::other("Common exam detected a previously correct answer lost; candidate NOT published"));}
    // Counterfactual evaluation, independent of the training templates and stories.
    // Both answers must be correct, not merely different.
    let mut pairs_correct=0usize;
    for (name,verb,objects) in [
        ("Григорий","увидел",["парусник","самолёт"]),
        ("Людмила","принесла",["корзину","газету"]),
        ("Степан","потерял",["билет","кошелёк"])
    ]{
        let mut pair_ok=true;
        for object in objects{
            let prompt=format!("Прочитай рассказ: На рассвете {name} {verb} {object}. День был ясным.\nВопрос: Что {name} {verb}?");
            let mut chars=object.chars();
            let expected=format!("{}{}.",chars.next().unwrap().to_uppercase(),chars.as_str());
            let generated=dialogue_answer(&tok,&restored,&prompt);
            let ok=generated.as_ref().is_ok_and(|s|s.trim()==expected);
            pair_ok &= ok;
            println!("Context contrast: expected={expected} generated={generated:?} exact={ok}");
        }
        if pair_ok{pairs_correct+=1;}
    }
    println!("Context contrast pairs correct: {pairs_correct}/3");
    if pairs_correct==0{return Err(io::Error::other("No complete context contrast pair correct; original retained"));}

    // Even a passing tiny evaluation is not a general reading comprehension guarantee.
    let artifact=tok.to_artifact(DIALOGUE_BUDGET).map_err(err)?;
    save_dialogue_bundle(output,&artifact,&bytes)?;
    println!("PASS: reading continuation weights published; generated exact {exact}/{} (not necessarily comprehension)",test.len());
    Ok(())
}
#[cfg(test)]
#[test]
fn reading_corpus_is_disjoint(){
    let split=reading_splits(READING).unwrap();
    assert_eq!(split.iter().map(Vec::len).collect::<Vec<_>>(),vec![24,4,4]);
    assert!(reading_splits(&format!("{READING}\ntest\t{}\t{}\t{}",split[0][0].story,split[0][0].question,split[0][0].answer)).is_err());
    assert!(reading_splits("train\tbad").is_err());
}


fn reading_evidence_eval()->io::Result<()>{
    let [train,valid,test]=reading_splits(READING)?;
    for (name,rows) in [("train",&train),("validation",&valid),("held-out",&test)]{
        let mut exact=0usize;
        let mut covered=0usize;
        for row in rows{
            let result=jarvis_native_reference::reading::answer(row.story,row.question);
            if let Some(found)=&result{
                covered+=1;
                // Evidence must come from the supplied story, never a stored expected answer.
                println!("{name}: question={} evidence={} generated={} expected={}",row.question,found.sentence,found.answer,row.answer);
                if found.answer==row.answer{exact+=1;}
            }else{
                println!("{name}: question={} ABSTAIN expected={}",row.question,row.answer);
            }
        }
        println!("READING_EVIDENCE {name} covered={covered}/{} exact={exact}/{}",rows.len(),rows.len());
        if name=="held-out" && exact<2{
            return Err(io::Error::other("Grounded reading tool failed independent held-out gate"));
        }
    }
    println!("PASS: symbolic evidence engine (not neural reading comprehension)");
    Ok(())
}

fn main()->io::Result<()>{
    let args:Vec<_>=std::env::args_os().skip(1).collect();
    let bundle=if args.len()==2 && args[0]=="dialogue-serve"{Some(load_dialogue_bundle(std::path::Path::new(&args[1]))?)}else{None};
    if !args.is_empty() && bundle.is_none(){
        if args.len()==1 && args[0]=="reading-evidence"{return reading_evidence_eval();}
        if args.len()==3 && args[0]=="common-exam"{
            let label=args[1].to_str().ok_or_else(||io::Error::other("Invalid exam label"))?;
            let (tok,model)=load_dialogue_bundle(std::path::Path::new(&args[2]))?;
            common_exam(label,&tok,&model)?;
            return Ok(());
        }
        if args.len()==4 && args[0]=="reading-train"{
            let epochs=args[3].to_string_lossy().parse::<usize>().map_err(io::Error::other)?;
            return reading_train(std::path::Path::new(&args[1]),std::path::Path::new(&args[2]),epochs);
        }
        if args.len()==4 && args[0]=="grammar-train"{
            let epochs=args[3].to_str().ok_or_else(||io::Error::other("Invalid epochs"))?.parse::<usize>().map_err(io::Error::other)?;
            return grammar_train(std::path::Path::new(&args[1]),std::path::Path::new(&args[2]),epochs);
        }
        if args.len()==3 && args[0]=="primer-train"{
            let epochs=args[1].to_string_lossy().parse::<usize>().map_err(io::Error::other)?;
            return primer_train(epochs,std::path::Path::new(&args[2]));
        }
        if args.len()==4 && args[0]=="creator-integrate"{
            let epochs=args[3].to_string_lossy().parse::<usize>().map_err(io::Error::other)?;
            println!("{}",creator_integrate(std::path::Path::new(&args[1]),std::path::Path::new(&args[2]),epochs)?);
            return Ok(());
        }
        if args.len()==3 && args[0]=="creator-train"{
            let epochs=args[1].to_string_lossy().parse::<usize>().map_err(io::Error::other)?;
            creator_train(epochs,Some(std::path::Path::new(&args[2])))?;
            return Ok(());
        }
        if args.len()==4 && args[0]=="library-pretrain-resume"{
            let interval=args[3].to_string_lossy().parse::<u64>().map_err(io::Error::other)?;
            return library_pretrain_resume_every(std::path::Path::new(&args[1]),std::path::Path::new(&args[2]),interval);
        }
        if args.len()==7 && args[0]=="library-pretrain-steps"{
            let epochs=args[4].to_string_lossy().parse::<usize>().map_err(io::Error::other)?;
            let interval=args[5].to_string_lossy().parse::<u64>().map_err(io::Error::other)?;
            let stop=args[6].to_string_lossy().parse::<u64>().map_err(io::Error::other)?;
            return library_pretrain_start_steps(std::path::Path::new(&args[1]),std::path::Path::new(&args[2]),std::path::Path::new(&args[3]),epochs,epochs,interval,(stop!=0).then_some(stop));
        }
        if args.len()==3 && args[0]=="library-pretrain-resume"{
            return library_pretrain_resume(std::path::Path::new(&args[1]),std::path::Path::new(&args[2]));
        }
        if args.len()==6 && args[0]=="library-pretrain-pause"{
            let epochs=args[4].to_string_lossy().parse::<usize>().map_err(io::Error::other)?;
            let stop=args[5].to_string_lossy().parse::<usize>().map_err(io::Error::other)?;
            return library_pretrain_start(std::path::Path::new(&args[1]),std::path::Path::new(&args[2]),std::path::Path::new(&args[3]),epochs,stop);
        }
        if args.len()==5 && args[0]=="library-pretrain-10m"{
            let epochs=args[4].to_string_lossy().parse::<usize>().map_err(io::Error::other)?;
            return library_pretrain_start_scaled(std::path::Path::new(&args[1]),std::path::Path::new(&args[2]),std::path::Path::new(&args[3]),epochs,epochs,16,None,true);
        }
        if args.len()==5 && args[0]=="library-pretrain"{
            let epochs=args[4].to_string_lossy().parse::<usize>().map_err(io::Error::other)?;
            return library_pretrain(std::path::Path::new(&args[1]),std::path::Path::new(&args[2]),std::path::Path::new(&args[3]),epochs);
        }
        if args.len()==4 && args[0]=="foundation-pretrain"{
            let epochs=args[3].to_string_lossy().parse::<usize>().map_err(io::Error::other)?;
            return foundation_pretrain(std::path::Path::new(&args[1]),std::path::Path::new(&args[2]),epochs);
        }
        if args.len()==2 && args[0]=="cognitive-validate"{
            if !cognitive_validate(std::path::Path::new(&args[1]))?{return Err(io::Error::other("Cognitive gate failed"));}
            return Ok(());
        }
        if args.len()==2 && (args[0]=="knowledge-validate" || args[0]=="reasoning-validate" || args[0]=="math-validate" || args[0]=="logic-validate" || args[0]=="causal-validate" || args[0]=="planning-validate" || args[0]=="correction-validate"){
            let path=std::path::Path::new(&args[1]);
            let (report,passed)=if args[0]=="knowledge-validate"{knowledge_validate(path)?}else if args[0]=="correction-validate"{benchmark_validate(path,"Correction",include_str!("../../corpora/correction-ru-v1/train.tsv"),include_str!("../../corpora/correction-ru-v1/test.tsv"))?}else if args[0]=="planning-validate"{benchmark_validate(path,"Planning",include_str!("../../corpora/planning-ru-v1/train.tsv"),include_str!("../../corpora/planning-ru-v1/test.tsv"))?}else if args[0]=="causal-validate"{benchmark_validate(path,"Causal",include_str!("../../corpora/causal-ru-v1/train.tsv"),include_str!("../../corpora/causal-ru-v1/test.tsv"))?}else if args[0]=="logic-validate"{benchmark_validate(path,"Logic",include_str!("../../corpora/logic-ru-v1/train.tsv"),include_str!("../../corpora/logic-ru-v1/test.tsv"))?}else if args[0]=="math-validate"{benchmark_validate(path,"Math",include_str!("../../corpora/math-ru-v1/train.tsv"),include_str!("../../corpora/math-ru-v1/test.tsv"))?}else{benchmark_validate(path,"Reasoning",include_str!("../../corpora/reasoning-ru-v1/train.tsv"),include_str!("../../corpora/reasoning-ru-v1/test.tsv"))?};
            println!("{report}");
            if !passed{return Err(io::Error::other("Benchmark exact-match gate failed"));}
            return Ok(());
        }
        if args.len()==5 && args[0]=="dialogue-resume"{
            let epochs=args[4].to_str().and_then(|s|s.parse::<usize>().ok()).ok_or_else(||io::Error::other("Invalid epochs"))?;
            println!("{}",dialogue_resume(std::path::Path::new(&args[1]),std::path::Path::new(&args[2]),std::path::Path::new(&args[3]),epochs)?);return Ok(());
        }
        if args.len()==3 && args[0]=="cognitive-save"{
            let epochs=args[1].to_string_lossy().parse::<usize>().map_err(io::Error::other)?;
            println!("{}",train_cognitive(epochs,Some(std::path::Path::new(&args[2])),true)?);return Ok(());
        }
        if args.len()==3 && args[0]=="dialogue-save"{
            let epochs=args[1].to_str().and_then(|s|s.parse::<usize>().ok()).ok_or_else(||io::Error::other("Invalid epochs"))?;
            println!("{}",dialogue_generalization(epochs,Some(std::path::Path::new(&args[2])))?);return Ok(());
        }
        if args.len()==2 && (args[0]=="dialogue-chat" || args[0]=="creator-chat"){
            let (tok,t)=load_dialogue_bundle(std::path::Path::new(&args[1]))?;
            println!("JARVIS: trained experimental model; steps={}. /exit to quit",t.steps());
            use std::io::BufRead;
            for line in io::stdin().lock().lines(){
                let q=line?;
                if q.trim()=="/exit"{break;}
                match dialogue_answer(&tok,&t,&q){Ok(a)=>println!("JARVIS: {}",if args[0]=="creator-chat"{creator_address(&a)}else{a}),Err(e)=>println!("FAIL: {e}")}
            }
            return Ok(());
        }
        if args.len()==2 && args[0]=="dialogue-trial"{
            let epochs=args[1].to_str().and_then(|s|s.parse::<usize>().ok()).ok_or_else(||io::Error::other("Invalid epochs"))?;
            println!("{}",dialogue_trial(epochs)?);return Ok(());
        }
        if args.len()==4 && args[0]=="dialogue-check"{
            let limit=args[3].to_str().and_then(|s|s.parse::<usize>().ok()).ok_or_else(||io::Error::other("Invalid context"))?;
            let (a,b)=dialogue_corpus_check(&read_dialogue_corpus(std::path::Path::new(&args[1]))?,&read_dialogue_corpus(std::path::Path::new(&args[2]))?,limit)?;
            println!("PASS: dialogue corpus; train={a}; validation={b}");return Ok(());
        }
        if args.len()==5 && args[0]=="train-instructions"{
            let epochs=args[4].to_str().and_then(|s|s.parse::<usize>().ok()).ok_or_else(||io::Error::other("Invalid epochs"))?;
            println!("{}",train_instructions(std::path::Path::new(&args[1]),std::path::Path::new(&args[2]),std::path::Path::new(&args[3]),epochs)?);return Ok(());
        }
        if args.len()==6 && args[0]=="train-epochs"{
            let parse=|i:usize|args[i].to_str().and_then(|s|s.parse::<usize>().ok()).ok_or_else(||io::Error::other("Invalid epoch argument"));
            return train_epochs(std::path::Path::new(&args[1]),std::path::Path::new(&args[2]),std::path::Path::new(&args[3]),parse(4)?,parse(5)?);
        }
        if args.len()==4 && args[0]=="train-dataset"{
            println!("{}",train_dataset(std::path::Path::new(&args[1]),std::path::Path::new(&args[2]),std::path::Path::new(&args[3]))?);return Ok(());
        }
        if args.len()==2 && args[0]=="dataset-stats"{
            let root=std::path::Path::new(&args[1]);
            for split in ["train","validation"]{
                println!("{split}: {:?}",scan_dataset(&dataset_files(&root.join(split))?,|_,_|Ok(()))?);
            }
            return Ok(());
        }
        if args.len()==4 && args[0]=="train-text"{
            println!("{}",train_text(std::path::Path::new(&args[1]),std::path::Path::new(&args[2]),std::path::Path::new(&args[3]))?);return Ok(());
        }
        if args.len()==3 && args[0]=="generate-trained"{
            let prompt=args[2].to_str().ok_or_else(||io::Error::other("Invalid UTF-8 prompt"))?;
            println!("{}",trained_generate(std::path::Path::new(&args[1]),prompt)?);return Ok(());
        }
        if args.len()==3 && args[0]=="train-resume"{println!("{}",resume_training(std::path::Path::new(&args[1]),std::path::Path::new(&args[2]))?);return Ok(()); }
        if args.len()!=2 || args[0]!="train-save"{return Err(io::Error::new(io::ErrorKind::InvalidInput,"usage: jarvis-lab [reading-evidence | reading-train GRAMMAR_BUNDLE OUTPUT EPOCHS | grammar-train PRIMER_BUNDLE OUTPUT EPOCHS | primer-train EPOCHS_PER_STAGE OUTPUT | creator-integrate INPUT OUTPUT EPOCHS | creator-train EPOCHS OUTPUT | creator-chat BUNDLE | library-pretrain DOCS META NEW_DIR EPOCHS | library-pretrain-10m DOCS META NEW_DIR EPOCHS | library-pretrain-pause DOCS META NEW_DIR EPOCHS STOP_AFTER | library-pretrain-resume OLD_RUN NEW_DIR [INTERVAL] | library-pretrain-steps DOCS META NEW_DIR EPOCHS INTERVAL STOP_STEP_OR_0 | train-save PATH | train-resume INPUT OUTPUT | generate-trained PATH PROMPT | train-text INPUT CORPUS OUTPUT | dataset-stats ROOT | train-dataset INPUT ROOT OUTPUT | train-epochs INPUT ROOT NEW_DIR EPOCHS PATIENCE | train-instructions INPUT TSV OUTPUT EPOCHS | dialogue-check TRAIN VALIDATION CONTEXT]"));}
        let report=training_experiment(Some(std::path::Path::new(&args[1]))).map_err(|e|io::Error::other(format!("{e:?}")))?;
        println!("{report}");return Ok(());
    }
    let listener=TcpListener::bind("127.0.0.1:8777")?;
    println!("JARVIS LAB http://127.0.0.1:8777");
    for s in listener.incoming(){match s{Ok(s)=>{if let Err(e)=serve(s,bundle.as_ref()){eprintln!("request: {e}");}},Err(e)=>eprintln!("accept: {e}")}}
    Ok(())
}
#[cfg(test)]
mod tests{
    use super::*;
    #[test]fn status_is_real_registry(){let (s,_,b)=route("GET /api/status HTTP/1.1");assert_eq!(s,"200 OK");assert!(b.contains("1032931328"));assert!(b.contains(r#""trained_weights":false"#));}
    #[test]fn inference_route(){assert_eq!(route("GET /api/generate/6869 HTTP/1.1").0,"200 OK");assert_eq!(route("GET /api/generate/zz HTTP/1.1").0,"400 Bad Request");}
    #[test]fn training_route(){let (s,_,b)=route("GET /api/training-test HTTP/1.1");assert_eq!(s,"200 OK");assert!(b.starts_with("PASS: native training"),"{b}");}
    #[test]fn checkpoint_roundtrip(){
        let dir=std::env::temp_dir().join(format!("jarvis-lab-checkpoint-{}",std::process::id()));
        std::fs::create_dir(&dir).unwrap();
        let path=dir.join("trained.jrv");
        let result=training_experiment(Some(&path));
        let exists=path.is_file();
        let original=std::fs::read(&path).unwrap();
        let next=dir.join("resumed.jrv");
        let resumed=resume_training(&path,&next).unwrap();
        assert!(resumed.contains("steps 12 -> 24"));
        let generated=trained_generate(&next,"A").unwrap();
        assert!(generated.contains("Training steps: 24"));
        assert_eq!(generated,trained_generate(&next,"A").unwrap());
        assert!(trained_generate(&dir.join("missing.jrv"),"A").is_err());
        assert_eq!(std::fs::read(&path).unwrap(),original);
        assert!(resume_training(&path,&next).is_err());
        let corpus=dir.join("corpus.txt");
        std::fs::write(&corpus,"Привет, JARVIS!").unwrap();
        let text_model=dir.join("text.jrv");
        assert!(train_text(&next,&corpus,&text_model).unwrap().contains("steps 24 -> 26"));
        assert!(text_model.is_file());
        assert!(train_text(&next,&corpus,&text_model).is_err());
        let duplicate=training_experiment(Some(&path));
        std::fs::remove_dir_all(&dir).unwrap();
        assert!(exists);
        assert!(result.unwrap().contains("PASS: checkpoint restored"));
        assert!(duplicate.is_err());
    }
    #[test]fn routes(){assert_eq!(route("GET / HTTP/1.1").0,"200 OK");assert_eq!(route("POST / HTTP/1.1").0,"404 Not Found");}
}

#[cfg(test)]
mod streaming_tests{
    use super::*;
    #[test]fn large_unicode_and_boundaries(){
        let text="я".repeat(5000);
        let mut actual=Vec::new();
        let mut last=256;
        let n=stream_corpus(text.as_bytes(),|ids,targets|{
            assert_eq!(ids[0],last);assert!(ids.len()<=16);
            for (i,t) in targets.iter().enumerate(){let v=t.unwrap();if i+1<ids.len(){assert_eq!(v,ids[i+1]);}actual.push(v);last=v;}
            Ok(())
        }).unwrap();
        let mut expected=text.bytes().map(usize::from).collect::<Vec<_>>();expected.push(257);
        assert_eq!(actual,expected);assert_eq!(n,10000);
    }
    #[test]fn invalid_utf8(){
        for bytes in [&[][..],&[0xff][..],&[0xd0][..]]{assert!(stream_corpus(bytes,|_,_|Ok(())).is_err());}
    }
}

#[cfg(test)]
mod dataset_tests{
    use super::*;
    #[test]fn dataset_order_and_stats(){
        let root=std::env::temp_dir().join(format!("jarvis-dataset-test-{}",std::process::id()));
        std::fs::create_dir(&root).unwrap();
        std::fs::write(root.join("b.txt"),"я").unwrap();
        std::fs::write(root.join("a.txt"),"A").unwrap();
        std::fs::write(root.join("ignored.bin"),"X").unwrap();
        let files=dataset_files(&root).unwrap();
        assert_eq!(files.len(),2);
        let mut actual=Vec::new();
        let s=scan_dataset(&files,|_,targets|{actual.extend(targets.iter().map(|x|x.unwrap()));Ok(())}).unwrap();
        assert_eq!(actual,vec![65,257,209,143,257]);
        assert_eq!((s.files,s.bytes,s.windows,s.targets),(2,3,2,5));
        std::fs::remove_dir_all(root).unwrap();
    }
}

#[cfg(test)]
mod epoch_tests{
    use super::*;
    #[test]fn epochs_publish_and_resume(){
        let root=std::env::temp_dir().join(format!("jarvis-epochs-{}",std::process::id()));
        std::fs::create_dir(&root).unwrap();
        for split in ["train","validation"]{std::fs::create_dir(root.join(split)).unwrap();}
        std::fs::write(root.join("train/a.txt"),"AB").unwrap();
        std::fs::write(root.join("validation/b.txt"),"BA").unwrap();
        let initial=root.join("initial.jrv");
        training_experiment(Some(&initial)).unwrap();
        let run=root.join("run");
        train_epochs(&initial,&root,&run,2,2).unwrap();
        let last=run.join("epoch-0002.jrv");
        assert!(last.is_file());
        assert!(train_epochs(&last,&root,&run,1,1).is_err());
        assert!(train_epochs(&last,&root,&root.join("invalid"),0,1).is_err());
        train_epochs(&last,&root,&root.join("resume"),1,1).unwrap();
        use jarvis_native_reference::training::FullModelTrainer;
        let load=|p:&std::path::Path|FullModelTrainer::load_checkpoint(p,8*1024*1024,8*1024*1024).unwrap().steps();
        assert_eq!(load(&last),14);
        assert_eq!(load(&root.join("resume/epoch-0001.jrv")),15);
        std::fs::remove_dir_all(root).unwrap();
    }
}

#[cfg(test)]
mod instruction_tests{
    use super::*;
    #[test]fn masked_russian(){
        let (ids,t)=instruction_example("Да?","Да",32).unwrap();
        assert_eq!(ids.len(),t.len());
        let p=t.iter().position(Option::is_some).unwrap();
        assert_eq!(ids[p],260);
        assert!(t[..p].iter().all(Option::is_none));
        let answer=t[p..].iter().copied().flatten().collect::<Vec<_>>();
        let mut expected="Да".bytes().map(usize::from).collect::<Vec<_>>();expected.push(257);
        assert_eq!(answer,expected);
        assert!(instruction_example("Да?","Да",4).is_err());
        assert!(instruction_example("","Да",32).is_err());
    }
}

#[cfg(test)]
mod dialogue_corpus_tests{
    use super::*;
    #[test]fn splits(){
        let a=include_str!("../../corpora/dialogue-ru/train.tsv");
        let b=include_str!("../../corpora/dialogue-ru/validation.tsv");
        assert_eq!(dialogue_corpus_check(a,b,128).unwrap(),(12,5));
        assert!(dialogue_corpus_check(a,a,128).is_err());
        assert!(dialogue_corpus_check("Привет\tДа"," привет \tНет",128).is_err());
        assert!(dialogue_corpus_check(a,b,8).is_err());
        assert!(dialogue_corpus_check(a,"",128).is_err());
    }
}

#[cfg(test)]
#[test]
fn browser_epoch_bounds(){
    assert_eq!(trial_epochs("GET /api/dialogue-trial/30 HTTP/1.1"),Some(30));
    for n in ["0","101","abc"]{assert_eq!(route(&format!("GET /api/dialogue-trial/{n} HTTP/1.1")).0,"400 Bad Request");}
}

#[cfg(test)]
#[test]
fn chat_requires_loaded_model(){assert_eq!(chat_route("GET /api/chat/6869 HTTP/1.1",None).0,"503 Service Unavailable");assert_eq!(chat_route("GET / HTTP/1.1",None).0,"200 OK");}

#[test]
fn reasoning_split_is_disjoint(){
    assert_eq!(dialogue_corpus_check(include_str!("../../corpora/reasoning-ru-v1/train.tsv"),include_str!("../../corpora/reasoning-ru-v1/test.tsv"),4096).unwrap(),(24,9));
}

fn math_step_matches(expected:&str,generated:&[u8])->(bool,bool){
    let Some((a,b))=expected.split_once("; ") else{return (false,false);};
    let Ok(text)=std::str::from_utf8(generated) else{return (false,false);};
    let Some((x,y))=text.split_once("; ") else{return (false,false);};
    (a==x,b==y)
}
#[test]
fn math_benchmark_checks_steps(){
    assert_eq!(math_step_matches("2*3=6; 6+1=7.",b"2*3=6; 6+1=8."),(true,false));
    assert_eq!(math_step_matches("2*3=6; 6+1=7.",b"2*3=5; 6+1=7."),(false,true));
    assert_eq!(math_step_matches("2*3=6; 6+1=7.",b"7"),(false,false));
    assert_eq!(math_step_matches("2*3=6; 6+1=7.",b"2*3=6; 6+1=7."),(true,true));
    assert_eq!(dialogue_corpus_check(include_str!("../../corpora/math-ru-v1/train.tsv"),include_str!("../../corpora/math-ru-v1/test.tsv"),4096).unwrap(),(40,10));
}

#[test]
fn logic_benchmark_split(){
    let train=include_str!("../../corpora/logic-ru-v1/train.tsv");
    let test=include_str!("../../corpora/logic-ru-v1/test.tsv");
    assert_eq!(dialogue_corpus_check(train,test,4096).unwrap(),(48,12));
    for split in [train,test]{
        let mut counts=[0;3];
        for line in split.lines(){
            match line.split_once('\t').unwrap().1{
                "Да."=>counts[0]+=1,"Нет."=>counts[1]+=1,"Недостаточно данных."=>counts[2]+=1,_=>panic!("Invalid logic label")
            }
        }
        assert_eq!(counts[0],counts[1]);assert_eq!(counts[1],counts[2]);
    }
}

#[test]
fn causal_benchmark_split(){
    let train=include_str!("../../corpora/causal-ru-v1/train.tsv");
    let test=include_str!("../../corpora/causal-ru-v1/test.tsv");
    assert_eq!(dialogue_corpus_check(train,test,4096).unwrap(),(48,12));
}

#[test]
fn planning_benchmark_split(){
 let train=include_str!("../../corpora/planning-ru-v1/train.tsv");
 let test=include_str!("../../corpora/planning-ru-v1/test.tsv");
 assert_eq!(dialogue_corpus_check(train,test,4096).unwrap(),(48,12));
}

#[test]
fn correction_benchmark_split(){
 let train=include_str!("../../corpora/correction-ru-v1/train.tsv");
 let test=include_str!("../../corpora/correction-ru-v1/test.tsv");
 assert_eq!(dialogue_corpus_check(train,test,4096).unwrap(),(48,12));
}
