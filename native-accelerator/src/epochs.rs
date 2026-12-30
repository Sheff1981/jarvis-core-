//! Three complete passes over the verified train split, with resumable state.
use super::{Decoder, Result, invalid, CONTEXT};
use jarvis_native_reference::{
    parameters::DecoderLayout, storage::Storage, tokenizer::{ByteBpe,BOS,EOS,PAD,is_special},
    training::{FullModelTrainer,AdamWConfig}, corpus::{TrainingWindow,visit_dialogue_windows},
    generation::{Turn,dialogue_prompt},
};
use serde::{Serialize,Deserialize};
use sha2::{Digest,Sha256};
use std::{collections::BTreeMap,fs::{self,File},io::{BufReader,Read,Seek,SeekFrom,Write},path::Path};
use tch::{nn,Device,Kind,Tensor};

const LAYOUT:DecoderLayout=DecoderLayout::PILOT_135M_RU;
const DOCS:u64=90723;
const PASSES:u64=3;
const BATCH:usize=8;
const TRAIN_SHA:&str="acd86db83c907683f570d919ea3894ead9ed3085369a0ac48420591e2e47f6ff";
const VALID_SHA:&str="e23037653355812ced6ef8b4aa11e113963a088c5683991dc75cee005307b3f3";

#[derive(Clone,Debug,Serialize,Deserialize,PartialEq,Eq)]
struct Cursor{epoch:u64,offset:u64,index:usize,documents:u64,text_targets:u64,replay_targets:u64,replay_index:u64,step:u64}
impl Cursor{
    fn new(step:u64)->Self{Self{epoch:0,offset:8,index:0,documents:0,text_targets:0,replay_targets:0,replay_index:0,step}}
}
struct Corpus<R:Read+Seek>{file:R,ids:Vec<i64>,next:u64,docs_per_epoch:u64,passes:u64,cursor:Cursor}
impl<R:Read+Seek> Corpus<R>{
    fn open(mut file:R,cursor:Cursor,docs:u64,passes:u64)->Result<Self>{
        let mut h=[0;8];file.read_exact(&mut h)?;
        if &h!=b"JRVTEXT1"||docs==0||passes==0||cursor.offset<8||cursor.epoch>passes
          ||cursor.documents<cursor.epoch*docs||cursor.documents>(cursor.epoch+1).min(passes)*docs{
            return Err(invalid("Invalid corpus cursor/header"));
        }
        file.seek(SeekFrom::Start(cursor.offset))?;
        Ok(Self{file,ids:Vec::new(),next:cursor.offset,docs_per_epoch:docs,passes,cursor})
    }
    fn window(&mut self,tok:&ByteBpe,context:usize)->Result<Option<(Vec<i64>,Vec<i64>)>>{
        if context==0{return Err(invalid("Invalid context"))}
        loop{
            if self.cursor.epoch==self.passes{return Ok(None)}
            if self.ids.is_empty(){
                let mut n=[0;4];self.file.read_exact(&mut n)?;
                let n=u32::from_le_bytes(n) as usize;
                if n==0{
                    let mut tail=[0];
                    if self.file.read(&mut tail)?!=0||self.cursor.index!=0
                    ||self.cursor.documents!=(self.cursor.epoch+1)*self.docs_per_epoch{
                        return Err(invalid("Invalid epoch completion: document count or EOF"));
                    }
                    self.cursor.epoch+=1;self.cursor.offset=8;
                    self.file.seek(SeekFrom::Start(8))?;
                    continue
                }
                if n>1<<20{return Err(invalid("Document exceeds corpus frame limit"))}
                let mut raw=vec![0;n];self.file.read_exact(&mut raw)?;
                let text=std::str::from_utf8(&raw)?;
                self.ids.push(BOS as i64);
                self.ids.extend(tok.encode(text,n).map_err(|e|invalid(format!("{e:?}")))?.into_iter().map(|x|x as i64));
                self.ids.push(EOS as i64);self.next=self.file.stream_position()?;
            }
            let start=self.cursor.index;
            if start>=self.ids.len()-1{return Err(invalid("Invalid token cursor"))}
            let end=(start+context).min(self.ids.len()-1);
            let input=self.ids[start..end].to_vec();
            let targets=self.ids[start+1..=end].to_vec();
            self.cursor.index=end;
            self.cursor.text_targets+=targets.len() as u64;
            if end==self.ids.len()-1{
                self.cursor.documents+=1;
                self.cursor.offset=self.next;self.cursor.index=0;self.ids.clear();
                // Commit an epoch only at the verified final EOF, never merely at a step limit.
                if self.cursor.documents==(self.cursor.epoch+1)*self.docs_per_epoch{
                    let mut end_marker=[0;4];self.file.read_exact(&mut end_marker)?;
                    let mut tail=[0];
                    if end_marker != [0;4]||self.file.read(&mut tail)?!=0{return Err(invalid("Expected terminal corpus frame"))}
                    self.cursor.epoch+=1;self.cursor.offset=8;
                    self.file.seek(SeekFrom::Start(8))?;
                }
            }
            return Ok(Some((input,targets)))
        }
    }
}

fn hash(path:&Path)->Result<String>{
    let mut f=BufReader::new(File::open(path)?);let mut h=Sha256::new();let mut b=vec![0;1024*1024];
    loop{let n=f.read(&mut b)?;if n==0{break}h.update(&b[..n]);}
    Ok(format!("{:x}",h.finalize()))
}

fn names(layout:DecoderLayout)->Vec<String>{
    let mut n=vec!["embedding".to_owned()];
    for i in 0..layout.layers{
        for role in ["attention_norm","q","k","v","o","ffn_norm","gate","up","down"]{
            n.push(format!("layers.{i:04}.{role}"));
        }
    }
    n.extend(["final_norm".to_owned(),"head".to_owned()]);n
}

#[derive(Clone,Serialize,Deserialize)]
struct Optim{lr:f64,beta1:f64,beta2:f64,epsilon:f64,decay:f64,clip:Option<f64>}
impl Optim{
    fn from_native(c:AdamWConfig)->Self{Self{lr:c.learning_rate*0.25,beta1:c.beta1,beta2:c.beta2,epsilon:c.epsilon,decay:c.weight_decay,clip:c.clip_norm}}
    fn valid(&self)->bool{self.lr.is_finite()&&self.lr>0.&&self.beta1>=0.&&self.beta1<1.&&self.beta2>=0.&&self.beta2<1.&&self.epsilon.is_finite()&&self.epsilon>0.&&self.decay.is_finite()&&self.decay>=0.&&self.clip.map_or(true,|x|x.is_finite()&&x>0.)}
}
type Moments=BTreeMap<String,(Tensor,Tensor)>;

fn import_native(model:&mut Decoder,path:&Path)->Result<(Moments,Optim,Cursor)>{
    let t=FullModelTrainer::load_checkpoint(path,3*1024*1024*1024,3*1024*1024*1024).map_err(|e|invalid(format!("Native checkpoint: {e:?}")))?;
    let ns=names(LAYOUT);
    if t.parameter_count()!=135285504||t.config().max_context!=CONTEXT||t.config().block.heads!=12
      ||t.config().block.epsilon.to_bits()!=1e-5f32.to_bits()||t.steps()!=1408||t.weights().len()!=ns.len(){
        return Err(invalid("Expected exact 135M foundation checkpoint 1408"));
    }
    let mut moments=Moments::new();
    tch::no_grad(||->Result<()>{
        for (i,n) in ns.iter().enumerate(){
            let w=model.weights.get_mut(n).ok_or_else(||invalid("Missing named weight"))?;
            let src=&t.weights()[i]; let dims=src.shape().dims().iter().map(|&x|x as i64).collect::<Vec<_>>();
            if dims!=w.size(){return Err(invalid("Parameter shape mismatch"))}
            let values=match src.storage(){Storage::F32(v)=>v,_=>return Err(invalid("Native weight dtype"))};
            w.f_copy_(&Tensor::from_slice(values).view(dims.as_slice()).to_device(w.device()))?;
            let (m,v)=t.optimizer_moments(i).ok_or_else(||invalid("Missing Adam state"))?;
            let conv=|a:&[f64]|->Result<Tensor>{
                let a:Vec<f32>=a.iter().map(|&x|x as f32).collect();
                if a.iter().any(|x|!x.is_finite()){return Err(invalid("Adam moment precision overflow"))}
                Ok(Tensor::from_slice(&a).view(dims.as_slice()).to_device(w.device()))
            };
            moments.insert(n.clone(),(conv(m)?,conv(v)?));
        }
        Ok(())
    })?;
    Ok((moments,Optim::from_native(t.optimizer_config()),Cursor::new(t.steps())))
}

fn batch_logits(model:&Decoder,ids:&[i64],batch:usize,seq:usize)->Result<Tensor>{
    if batch==0||seq==0||seq>CONTEXT||batch*seq!=ids.len()||ids.iter().any(|&x|x<0||x>=model.layout.vocab as i64){return Err(invalid("Batch shape or token range"))}
    let (b,s,h,d)=(batch as i64,seq as i64,model.layout.heads as i64,(model.layout.hidden/model.layout.heads) as i64);
    let hidden=h*d;let dev=model.weights["embedding"].device();
    let mut x=model.weights["embedding"].index_select(0,&Tensor::from_slice(ids).to_device(dev)).view([b,s,hidden]);
    let pos=Tensor::arange(s,(Kind::Float,dev)).unsqueeze(1);
    let inv=Tensor::from_slice(&(0..d/2).map(|j|10000_f64.powf(-2.*j as f64/d as f64) as f32).collect::<Vec<_>>()).to_device(dev).unsqueeze(0);
    let a=(pos*inv).view([1,s,1,d/2]);let (cos,sin)=(a.cos(),a.sin());
    let rotate=|q:Tensor|{
        let q=q.view([b,s,h,d/2,2]); let (u,v)=(q.select(-1,0),q.select(-1,1));
        Tensor::stack(&[&u*&cos-&v*&sin,&u*&sin+&v*&cos],-1).view([b,s,h,d]).transpose(1,2)
    };
    let mask=Tensor::ones([s,s],(Kind::Bool,dev)).triu(1);
    for i in 0..model.layout.layers{
        let w=|role:&str|&model.weights[&format!("layers.{i:04}.{role}")];
        let z=Decoder::norm(&x,w("attention_norm"));
        let q=rotate(z.matmul(w("q")));let k=rotate(z.matmul(w("k")));
        let v=z.matmul(w("v")).view([b,s,h,d]).transpose(1,2);
        let att=(q.matmul(&k.transpose(-2,-1))/(d as f64).sqrt()).masked_fill(&mask,f64::NEG_INFINITY).softmax(-1,Kind::Float);
        x=x+att.matmul(&v).transpose(1,2).contiguous().view([b,s,hidden]).matmul(w("o"));
        let z=Decoder::norm(&x,w("ffn_norm"));
        x=x+(z.matmul(w("gate")).silu()*z.matmul(w("up"))).matmul(w("down"));
    }
    Ok(Decoder::norm(&x,&model.weights["final_norm"]).matmul(&model.weights["head"]))
}
type Window=(Vec<i64>,Vec<i64>);
fn loss(model:&Decoder,windows:&[Window])->Result<(Tensor,u64)>{
    let seq=windows.iter().map(|w|w.0.len()).max().ok_or_else(||invalid("Empty batch"))?;
    let (mut ids,mut targets,mut count)=(Vec::new(),Vec::new(),0u64);
    for (x,y) in windows{
        if x.is_empty()||x.len()!=y.len()||y.iter().any(|&v|v != -100 && (v<0 || v>=model.layout.vocab as i64)){return Err(invalid("Invalid window"))}
        ids.extend(x);ids.resize(ids.len()+seq-x.len(),PAD as i64);
        targets.extend(y);targets.resize(targets.len()+seq-y.len(),-100);
        count+=y.iter().filter(|&&v|v!=-100).count() as u64;
    }
    if count==0{return Err(invalid("No target tokens"))}
    let logits=batch_logits(model,&ids,windows.len(),seq)?;
    let target=Tensor::from_slice(&targets).to_device(logits.device());
    Ok((logits.view([-1,model.layout.vocab as i64]).cross_entropy_for_logits(&target),count))
}

fn update(model:&mut Decoder,moments:&mut Moments,c:&Optim,step:u64)->Result<f64>{
    let device=model.weights["embedding"].device();
    let mut norm=Tensor::zeros([], (Kind::Float,device));
    for w in model.weights.values(){
        let g=w.grad();
        if !g.defined(){return Err(invalid("Missing gradient"))}
        norm=norm+g.square().sum(Kind::Float);
    }
    let norm=norm.sqrt().double_value(&[]);
    if !norm.is_finite()||norm==0.{return Err(invalid("Invalid gradient norm"))}
    let scale=c.clip.map_or(1.,|x|if norm>x{x/norm}else{1.});
    let (bc1,bc2)=(1.-c.beta1.powf(step as f64),1.-c.beta2.powf(step as f64));
    tch::no_grad(||->Result<()>{
        let mut staged=Vec::new();
        for (name,w) in &model.weights{
            let (m,v)=moments.get(name).ok_or_else(||invalid("Missing moments"))?;
            let g=w.grad()*scale;
            let mm=m*c.beta1+&g*(1.-c.beta1);
            let vv=v*c.beta2+g.square()*(1.-c.beta2);
            let next=w-((&mm/bc1)/((&vv/bc2).sqrt()+c.epsilon)+w*c.decay)*c.lr;
            if next.isfinite().all().int64_value(&[])!=1||mm.isfinite().all().int64_value(&[])!=1||vv.isfinite().all().int64_value(&[])!=1{
                return Err(invalid("Nonfinite Adam update"));
            }
            staged.push((name.clone(),next,mm,vv));
        }
        for (name,w,m,v) in staged{
            let dest=model.weights.get_mut(&name).unwrap();
            dest.f_copy_(&w)?;dest.zero_grad();
            moments.insert(name,(m,v));
        }
        Ok(())
    })?;
    Ok(norm)
}

fn replay(tok:&ByteBpe,path:&Path)->Result<Vec<Window>>{
    let raw=fs::read_to_string(path)?;let mut result=Vec::new();
    for line in raw.lines().filter(|s|!s.trim().is_empty()){
        let (q,a)=line.split_once('\t').ok_or_else(||invalid("Replay TSV"))?;
        let turns=[Turn{user:q,assistant:a}];
        visit_dialogue_windows(tok,"",&turns,4096,CONTEXT,|w:TrainingWindow|{
            result.push((w.inputs.into_iter().map(|x|x as i64).collect(),w.targets.into_iter().map(|x|x.map_or(-100,|v|v as i64)).collect()));Ok(())
        }).map_err(|e|invalid(format!("{e:?}")))?;
    }
    if result.is_empty(){return Err(invalid("Empty replay"))}Ok(result)
}

fn exam(model:&Decoder,tok:&ByteBpe,path:&Path)->Result<Vec<bool>>{
    let mut results=Vec::new();
    for line in fs::read_to_string(path)?.lines().filter(|s|!s.trim().is_empty()).take(12){
        let (q,expected)=line.split_once('\t').ok_or_else(||invalid("Exam TSV"))?;
        let mut input=dialogue_prompt(tok,"",&[],q,CONTEXT).map_err(|e|invalid(format!("{e:?}")))?.into_iter().map(|x|x as i64).collect::<Vec<_>>();
        let mut ids=Vec::new();
        for _ in 0..64{
            if input.len()>=CONTEXT{break}
            let next=model.logits(&input)?.get(-1).argmax(-1,false).int64_value(&[]) as usize;
            if next==EOS||is_special(next){break}
            ids.push(next);input.push(next as i64);
        }
        let answer=tok.decode(&ids,4096).unwrap_or_default();
        let correct=answer.trim()==expected.trim();
        println!("EXAM question={q:?} generated={answer:?} expected={expected:?} exact={correct}");
        results.push(correct);
    }
    if results.len()!=12{return Err(invalid("Incomplete exam"))}Ok(results)
}

#[derive(Serialize,Deserialize)]
struct Metadata{version:u32,cursor:Cursor,optim:Optim,inputs:Vec<String>,weights_sha:String,exam:Vec<bool>}
fn save(root:&Path,model:&Decoder,moments:&Moments,cursor:&Cursor,optim:&Optim,inputs:&[String],exam:Vec<bool>)->Result<()>{
    fs::create_dir_all(root)?;
    let final_path=root.join(format!("step-{}",cursor.step));
    let temp=root.join(format!(".step-{}.tmp",cursor.step));
    if final_path.exists(){return Err(invalid("Immutable checkpoint already exists"))}
    fs::create_dir(&temp)?;
    let mut ts=Vec::new();
    for (name,w) in &model.weights{
        let (m,v)=&moments[name];
        ts.push((format!("p.{name}"),w.detach().to_device(Device::Cpu)));
        ts.push((format!("m.{name}"),m.to_device(Device::Cpu)));
        ts.push((format!("v.{name}"),v.to_device(Device::Cpu)));
    }
    let path=temp.join("state.safetensors");
    Tensor::write_safetensors(&ts,&path)?;
    File::open(&path)?.sync_all()?;
    let metadata=Metadata{version:1,cursor:cursor.clone(),optim:optim.clone(),inputs:inputs.to_vec(),weights_sha:hash(&path)?,exam};
    let mut f=File::create(temp.join("manifest.json"))?;
    f.write_all(&serde_json::to_vec_pretty(&metadata)?)?;f.sync_all()?;
    File::open(&temp)?.sync_all()?;
    fs::rename(&temp,&final_path)?;File::open(root)?.sync_all()?;
    println!("CHECKPOINT={} sha256={}",final_path.display(),metadata.weights_sha);Ok(())
}
fn resume(parent:&Path,model:&mut Decoder,inputs:&[String])->Result<(Moments,Optim,Cursor,Vec<bool>)>{
    let meta:Metadata=serde_json::from_slice(&fs::read(parent.join("manifest.json"))?)?;
    let path=parent.join("state.safetensors");
    if meta.version!=1||meta.inputs!=inputs||!meta.optim.valid()||meta.cursor.step<1408||meta.exam.len()!=12
      ||hash(&path)?!=meta.weights_sha{return Err(invalid("Checkpoint identity or SHA mismatch"))}
    let mut ts: BTreeMap<_,_>=Tensor::read_safetensors(&path)?.into_iter().collect();
    let mut moments=Moments::new();
    tch::no_grad(||->Result<()>{
        for (n,w) in &mut model.weights{
            let mut take=|kind:&str|->Result<Tensor>{
                let v=ts.remove(&format!("{kind}.{n}")).ok_or_else(||invalid("Missing state tensor"))?;
                if v.kind()!=Kind::Float||v.size()!=w.size()||v.isfinite().all().int64_value(&[])!=1{return Err(invalid("Invalid state tensor"))}
                Ok(v.to_device(w.device()))
            };
            let (p,m,v)=(take("p")?,take("m")?,take("v")?);
            if v.min().double_value(&[])<0.{return Err(invalid("Negative second moment"))}
            w.f_copy_(&p)?;moments.insert(n.clone(),(m,v));
        }Ok(())
    })?;
    if !ts.is_empty(){return Err(invalid("Unexpected state tensor"))}
    Ok((moments,meta.optim,meta.cursor,meta.exam))
}

pub(super) fn run(inputs:&str,parent:&str,out:&str,updates:&str)->Result<()>{
    if !tch::Cuda::is_available(){return Err(invalid("CUDA required; refusing CPU fallback"))}
    let limit:usize=updates.parse()?;if limit==0||limit>10000{return Err(invalid("MAX_UPDATES must be 1..10000"))}
    let root=Path::new(inputs);let train=root.join("train.jrvtext");let val=root.join("validation.jrvtext");
    let vocab=root.join("vocab.jrvbpe");
    let replay_path=Path::new("native-reference/corpora/dialogue-ru-v2/train.tsv");
    let exam_path=Path::new("native-reference/corpora/dialogue-ru-v2/validation.tsv");
    if hash(&train)?!=TRAIN_SHA||hash(&val)?!=VALID_SHA{return Err(invalid("Pinned corpus SHA mismatch"))}
    let input_digests=vec![TRAIN_SHA.to_owned(),VALID_SHA.to_owned(),hash(&vocab)?,hash(replay_path)?,hash(exam_path)?];
    let tok=ByteBpe::from_artifact(&fs::read(vocab)?).map_err(|e|invalid(format!("{e:?}")))?;
    if tok.vocab_size()!=32768{return Err(invalid("Unexpected vocabulary"))}
    let replay=replay(&tok,replay_path)?;
    let vs=nn::VarStore::new(Device::Cuda(0));let mut model=Decoder::new(&vs,LAYOUT)?;
    let parent=Path::new(parent);
    let (mut moments,optim,cursor,before)=if parent.is_dir(){
        resume(parent,&mut model,&input_digests)?
    }else{
        let (m,c,s)=import_native(&mut model,parent)?;
        let before=tch::no_grad(||exam(&model,&tok,exam_path))?;(m,c,s,before)
    };
    if !optim.valid(){return Err(invalid("Optimizer config"))}
    let start=cursor.step;
    let mut corpus=Corpus::open(BufReader::new(File::open(train)?),cursor,DOCS,PASSES)?;
    let mut valid_reader=Corpus::open(BufReader::new(File::open(val)?),Cursor::new(0),948,1)?;
    let mut validation=Vec::new();for _ in 0..24{
        validation.push(valid_reader.window(&tok,CONTEXT)?.ok_or_else(||invalid("Validation corpus too small"))?);
    }
    let evaluate=|model:&Decoder|->Result<f64>{
        let (mut weighted,mut count)=(0.,0u64);
        for batch in validation.chunks(BATCH){let (l,n)=loss(model,batch)?;weighted+=l.double_value(&[])*n as f64;count+=n;}
        Ok(weighted/count as f64)
    };
    let initial=tch::no_grad(||evaluate(&model))?;
    for _ in 0..limit{
        let mut windows=Vec::new();
        for _ in 0..6{if let Some(w)=corpus.window(&tok,CONTEXT)?{windows.push(w)}else{break}}
        if windows.is_empty(){break}
        for _ in 0..((windows.len()+2)/3){
            let j=(corpus.cursor.replay_index%replay.len() as u64) as usize;
            corpus.cursor.replay_index+=1;
            corpus.cursor.replay_targets+=replay[j].1.iter().filter(|&&x|x!=-100).count() as u64;
            windows.push(replay[j].clone());
        }
        let (l,_)=loss(&model,&windows)?;
        let value=l.double_value(&[]);if !value.is_finite(){return Err(invalid("Nonfinite loss"))}
        l.backward();drop(l);
        let step=corpus.cursor.step+1;
        let norm=update(&mut model,&mut moments,&optim,step)?;
        corpus.cursor.step=step;
        println!("TRAIN step={step} epoch={} docs={} text_targets={} replay_targets={} loss={value} grad_norm={norm}",corpus.cursor.epoch,corpus.cursor.documents,corpus.cursor.text_targets,corpus.cursor.replay_targets);
        if (step-start)%250==0{
            let results=tch::no_grad(||exam(&model,&tok,exam_path))?;
            save(Path::new(out),&model,&moments,&corpus.cursor,&optim,&input_digests,results)?;
        }
        if corpus.cursor.epoch==PASSES{break}
    }
    if corpus.cursor.step==start{
        println!("NO_UPDATE epochs={} docs={}",corpus.cursor.epoch,corpus.cursor.documents);return Ok(())
    }
    let after=tch::no_grad(||evaluate(&model))?;
    let results=tch::no_grad(||exam(&model,&tok,exam_path))?;
    println!("VALID before={initial} after={after} perplexity={}",after.exp());
    println!("RETENTION lost={} correct={}/12",before.iter().zip(&results).filter(|(a,b)|**a&&!**b).count(),results.iter().filter(|&&x|x).count());
    if !Path::new(out).join(format!("step-{}",corpus.cursor.step)).exists(){
        save(Path::new(out),&model,&moments,&corpus.cursor,&optim,&input_digests,results)?;
    }
    println!("PROGRESS passes={}/{} docs={}/{}",corpus.cursor.epoch,PASSES,corpus.cursor.documents,PASSES*DOCS);
    Ok(())
}

#[cfg(test)]
mod tests{
    use super::*;
    fn frames()->Vec<u8>{let mut b=b"JRVTEXT1".to_vec();for d in [b"abc".as_slice(),b"defgh".as_slice()]{b.extend((d.len() as u32).to_le_bytes());b.extend(d)}b.extend(0u32.to_le_bytes());b}
    #[test]fn three_passes_and_resume(){
        let tok=ByteBpe::new(&[]).unwrap();let mut c=Corpus::open(std::io::Cursor::new(frames()),Cursor::new(1408),2,3).unwrap();
        let first=c.window(&tok,2).unwrap().unwrap();assert_eq!(first.0,vec![BOS as i64,97]);assert_eq!(first.1,vec![97,98]);
        let mut r=Corpus::open(std::io::Cursor::new(frames()),c.cursor.clone(),2,3).unwrap();
        while let Some(w)=c.window(&tok,2).unwrap(){assert_eq!(Some(w),r.window(&tok,2).unwrap())}
        assert!(r.window(&tok,2).unwrap().is_none());assert_eq!(c.cursor,r.cursor);assert_eq!(r.cursor.epoch,3);assert_eq!(r.cursor.documents,6);assert_eq!(r.cursor.text_targets,30);
    }
    #[test]fn batch_matches_single(){
        let vs=nn::VarStore::new(Device::Cpu);
        let m=Decoder::new(&vs,DecoderLayout{vocab:263,hidden:8,heads:2,layers:2,ff:16}).unwrap();
        let ids=[256,1,2,256,3,4];let batch=batch_logits(&m,&ids,2,3).unwrap();
        for i in 0..2{let single=m.logits(&ids[i*3..i*3+3]).unwrap();assert!((batch.get(i as i64)-single).abs().max().double_value(&[])<5e-4)}
    }
}
