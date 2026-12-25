#![forbid(unsafe_code)]
use std::{io::{self,Read,Write},net::{TcpListener,TcpStream},time::Duration};
use jarvis_native_reference::{parameters::{DecoderLayout,DType},checkpoint,inference::ResidentModel,backend::CpuReference,initializer::Init,generation::{Sampling,TextConfig},tokenizer::ByteBpe};
use std::sync::atomic::AtomicBool;
const PAGE:&str=r#"<!doctype html><html lang="ru"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>JARVIS LAB</title><style>body{background:#101820;color:#d9e8ef;font:16px system-ui;max-width:720px;margin:40px auto;padding:20px}h1{color:#65d5ff}pre{white-space:pre-wrap;background:#192934;padding:20px;border-radius:12px}button{padding:12px;border:0;border-radius:8px;background:#65d5ff;color:#101820}</style><h1>JARVIS LAB</h1><p>Native Rust · System Diagnostics</p><pre id="status">Проверка...</pre><button id="refresh">Обновить диагностику</button><p>Экспериментальная генерация: веса случайные, осмысленных ответов пока нет.</p><input id="prompt" maxlength="64" placeholder="Введите текст"><button id="send">Тест ядра</button><pre id="answer"></pre><button id="train">Тест обучения (12 шагов)</button><pre id="training"></pre><script>async function refresh(){try{const r=await fetch('/api/status',{cache:'no-store'});if(!r.ok)throw Error(r.status);document.getElementById('status').textContent=JSON.stringify(await r.json(),null,2)}catch(e){document.getElementById('status').textContent='FAIL: '+e.message}}document.getElementById('refresh').onclick=refresh;refresh();document.getElementById("send").onclick=async()=>{const a=document.getElementById("answer");try{const bytes=new TextEncoder().encode(document.getElementById("prompt").value);const hex=Array.from(bytes,b=>b.toString(16).padStart(2,"0")).join("");const r=await fetch("/api/generate/"+hex);a.textContent=await r.text()}catch(e){a.textContent=e.message}};document.getElementById("train").onclick=async()=>{const b=document.getElementById("train"),a=document.getElementById("training");b.disabled=true;a.textContent="Обучение...";try{a.textContent=await (await fetch("/api/training-test",{cache:"no-store"})).text()}catch(e){a.textContent=e.message}finally{b.disabled=false}}</script></html>"#;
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
fn train_text(input:&std::path::Path,corpus:&std::path::Path,output:&std::path::Path)->io::Result<String>{
    use jarvis_native_reference::training::FullModelTrainer;
    const B:usize=8*1024*1024;
    let err=|e:jarvis_native_reference::Error|io::Error::other(format!("{e:?}"));
    let mut bytes=Vec::new();
    std::fs::File::open(corpus)?.take(4097).read_to_end(&mut bytes)?;
    if bytes.is_empty() || bytes.len()>4096{return Err(io::Error::other("Corpus must contain 1..4096 bytes"));}
    let text=std::str::from_utf8(&bytes).map_err(io::Error::other)?;
    let tok=ByteBpe::new(&[]).map_err(err)?;
    let mut ids=vec![256];
    ids.extend(tok.encode(text,4096).map_err(err)?);
    ids.push(257);
    let mut trainer=FullModelTrainer::load_checkpoint(input,B,B).map_err(|e|io::Error::other(format!("{e:?}")))?;
    let start=trainer.steps();
    let mut loss=0.0f64;
    let mut count=0usize;
    for offset in (0..ids.len()-1).step_by(16){
        let end=(offset+16).min(ids.len()-1);
        let targets=ids[offset+1..=end].iter().copied().map(Some).collect::<Vec<_>>();
        loss+=trainer.step(&ids[offset..end],&targets,B).map_err(err)?.metrics.loss as f64;
        count+=1;
    }
    trainer.save_checkpoint(output,B).map_err(|e|io::Error::other(format!("{e:?}")))?;
    let restored=FullModelTrainer::load_checkpoint(output,B,B).map_err(|e|io::Error::other(format!("{e:?}")))?;
    if restored.steps()!=trainer.steps(){return Err(io::Error::other("Checkpoint step mismatch"));}
    Ok(format!("PASS: text training; bytes={}; steps {} -> {}; mean window loss={:.6}",bytes.len(),start,restored.steps(),loss/count as f64))
}
fn route(line:&str)->(&'static str,&'static str,String){
    if let Some(hex)=line.strip_prefix("GET /api/generate/").and_then(|s|s.strip_suffix(" HTTP/1.1")){return match experiment(hex){Ok(s)=>("200 OK","text/plain; charset=utf-8",s),Err(e)=>("400 Bad Request","text/plain; charset=utf-8",e)};}
    match line{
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
fn serve(mut s:TcpStream)->io::Result<()>{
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
    let (status,kind,body)=route(line);
    write!(s,"HTTP/1.1 {status}\r\nContent-Type: {kind}\r\nContent-Length: {}\r\nConnection: close\r\nCache-Control: no-store\r\nX-Content-Type-Options: nosniff\r\n\r\n",body.len())?;
    s.write_all(body.as_bytes())
}
fn main()->io::Result<()>{
    let args:Vec<_>=std::env::args_os().skip(1).collect();
    if !args.is_empty(){
        if args.len()==4 && args[0]=="train-text"{
            println!("{}",train_text(std::path::Path::new(&args[1]),std::path::Path::new(&args[2]),std::path::Path::new(&args[3]))?);return Ok(());
        }
        if args.len()==3 && args[0]=="generate-trained"{
            let prompt=args[2].to_str().ok_or_else(||io::Error::other("Invalid UTF-8 prompt"))?;
            println!("{}",trained_generate(std::path::Path::new(&args[1]),prompt)?);return Ok(());
        }
        if args.len()==3 && args[0]=="train-resume"{println!("{}",resume_training(std::path::Path::new(&args[1]),std::path::Path::new(&args[2]))?);return Ok(()); }
        if args.len()!=2 || args[0]!="train-save"{return Err(io::Error::new(io::ErrorKind::InvalidInput,"usage: jarvis-lab [train-save PATH | train-resume INPUT OUTPUT | generate-trained PATH PROMPT | train-text INPUT CORPUS OUTPUT]"));}
        let report=training_experiment(Some(std::path::Path::new(&args[1]))).map_err(|e|io::Error::other(format!("{e:?}")))?;
        println!("{report}");return Ok(());
    }
    let listener=TcpListener::bind("127.0.0.1:8777")?;
    println!("JARVIS LAB http://127.0.0.1:8777");
    for s in listener.incoming(){match s{Ok(s)=>{if let Err(e)=serve(s){eprintln!("request: {e}");}},Err(e)=>eprintln!("accept: {e}")}}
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
