//! Resident FP32 inference adapter. Budget covers numeric payloads, not RSS.
use std::{collections::BTreeMap,io::{self,Read}};
use crate::{checkpoint,parameters::{DecoderLayout,DType},storage::Tensor,tensor::Shape,language::{LanguageModel,ModelConfig},transformer::{BlockConfig,BlockWeights},backend::Backend,Error};
#[derive(Debug)]
pub enum InferenceError { Layout, Budget, Checkpoint(io::Error), Compute(Error) }
pub struct ResidentModel {
    layout:DecoderLayout,
    weights:BTreeMap<String,Tensor>,
    bytes:usize,
}
impl ResidentModel {
    pub fn load(reader:&mut impl Read,layout:DecoderLayout,chunk_budget:u64,ram_budget:usize)->Result<Self,InferenceError>{
        let reg=layout.registry(DType::F32,u64::MAX).map_err(|_|InferenceError::Layout)?;
        let bytes=usize::try_from(reg.bytes()).map_err(|_|InferenceError::Budget)?;
        let scratch=reg.iter().map(|(_,p)|p.bytes).max().unwrap_or(0).min(chunk_budget);
        let scratch=usize::try_from(scratch).map_err(|_|InferenceError::Budget)?;
        if bytes.checked_add(scratch).filter(|&n|n<=ram_budget).is_none(){return Err(InferenceError::Budget);}
        let mut staging=BTreeMap::new();
        for (name,p) in reg.iter(){
            let n=usize::try_from(p.elements).map_err(|_|InferenceError::Budget)?;
            let mut v=Vec::<f32>::new();v.try_reserve_exact(n).map_err(|_|InferenceError::Budget)?;
            staging.insert(name.to_owned(),v);
        }
        checkpoint::load(reader,&reg,chunk_budget,|name,offset,values|{
            let v=staging.get_mut(name).ok_or_else(||io::Error::from(io::ErrorKind::InvalidData))?;
            if u64::try_from(v.len()).ok()!=Some(offset){return Err(io::Error::from(io::ErrorKind::InvalidData));}
            v.extend_from_slice(values);Ok(())
        }).map_err(InferenceError::Checkpoint)?;
        let mut weights=BTreeMap::new();
        for (name,p) in reg.iter(){
            let dims=p.shape.iter().map(|&d|usize::try_from(d).map_err(|_|InferenceError::Budget)).collect::<Result<Vec<_>,_>>()?;
            let shape=Shape::new(&dims).map_err(InferenceError::Compute)?;
            let v=staging.remove(name).ok_or(InferenceError::Layout)?;
            weights.insert(name.to_owned(),Tensor::from_f32(shape,v,bytes).map_err(InferenceError::Compute)?);
        }
        Ok(Self{layout,weights,bytes})
    }
    pub fn weight_bytes(&self)->usize{self.bytes}
    fn with_model<T>(&self,max_context:usize,run:impl FnOnce(&LanguageModel<'_>)->Result<T,Error>)->Result<T,InferenceError>{
        let mut blocks=Vec::new();
        for i in 0..self.layout.layers{
            let get=|name:&str|self.weights.get(&format!("layers.{i:04}.{name}")).ok_or(InferenceError::Layout);
            blocks.push(BlockWeights{attention_norm:get("attention_norm")?,q:get("q")?,k:get("k")?,v:get("v")?,o:get("o")?,ffn_norm:get("ffn_norm")?,gate:get("gate")?,up:get("up")?,down:get("down")?});
        }
        let get=|name:&str|self.weights.get(name).ok_or(InferenceError::Layout);
        let heads=usize::try_from(self.layout.heads).map_err(|_|InferenceError::Layout)?;
        let model=LanguageModel::new(ModelConfig{block:BlockConfig{heads,epsilon:1e-5},max_context},get("embedding")?,&blocks,get("final_norm")?,get("head")?).map_err(InferenceError::Compute)?;
        run(&model).map_err(InferenceError::Compute)
    }
    pub fn next_logits(&self,backend:&dyn Backend,ids:&[usize],max_context:usize,total_budget:usize)->Result<Tensor,InferenceError>{
        let budget=total_budget.checked_sub(self.bytes).ok_or(InferenceError::Budget)?;
        self.with_model(max_context,|m|m.next_logits(backend,ids,budget))
    }
    /// Configuration budget includes resident weight payload.
    pub fn generate(&self,backend:&dyn Backend,prompt:&[usize],max_context:usize,mut config:crate::generation::GenerationConfig<'_>,cancelled:&std::sync::atomic::AtomicBool)->Result<crate::generation::Generation,InferenceError>{
        config.budget=config.budget.checked_sub(self.bytes).ok_or(InferenceError::Budget)?;
        self.with_model(max_context,|m|crate::generation::generate(m,backend,prompt,config,cancelled))
    }
    pub fn generate_text(&self,backend:&dyn Backend,tokenizer:&crate::tokenizer::ByteBpe,prompt:&str,max_context:usize,mut config:crate::generation::TextConfig,cancelled:&std::sync::atomic::AtomicBool)->Result<crate::generation::GeneratedText,InferenceError>{
        config.budget=config.budget.checked_sub(self.bytes).ok_or(InferenceError::Budget)?;
        self.with_model(max_context,|m|crate::generation::generate_text(m,backend,tokenizer,prompt,config,cancelled))
    }
}
#[cfg(test)]
mod tests{
    use super::*;
    use crate::{initializer::Init,backend::CpuReference,storage::Storage};
    #[test]fn checkpoint_to_logits(){
        let layout=DecoderLayout{vocab:8,hidden:4,heads:2,layers:2,ff:8};
        let reg=layout.registry(DType::F32,u64::MAX).unwrap();
        let mut data=vec![];
        checkpoint::save_initialized(&mut data,&reg,16,42,|_|Init::Zero).unwrap();
        let m=ResidentModel::load(&mut &data[..],layout,16,65536).unwrap();
        let t=m.next_logits(&CpuReference,&[1,2],16,65536).unwrap();
        assert_eq!(t.shape().dims(),&[1,8]);
        assert!(matches!(t.storage(),Storage::F32(v) if v.iter().all(|&x|x==0.)));
        assert!(m.next_logits(&CpuReference,&[8],16,65536).is_err());
        assert!(m.next_logits(&CpuReference,&[1],16,1).is_err());
        assert!(ResidentModel::load(&mut &data[..],layout,16,1).is_err());
        data.push(0);
        assert!(ResidentModel::load(&mut &data[..],layout,16,65536).is_err());
    }
}

#[cfg(test)]
mod generation_tests {
    use super::*;
    use crate::{backend::CpuReference,initializer::Init,generation::{Sampling,GenerationConfig,StopReason,TextConfig},tokenizer::ByteBpe};
    use std::sync::atomic::{AtomicBool,Ordering};
    #[test]
    fn resident_generation(){
        let tok=ByteBpe::new(&[]).unwrap();
        let layout=DecoderLayout{vocab:tok.vocab_size() as u64,hidden:4,heads:2,layers:1,ff:8};
        let reg=layout.registry(DType::F32,u64::MAX).unwrap();
        let mut data=vec![];
        checkpoint::save_initialized(&mut data,&reg,64,42,|_|Init::Zero).unwrap();
        let m=ResidentModel::load(&mut &data[..],layout,64,65536).unwrap();
        let cancel=AtomicBool::new(false);
        let sampling=Sampling{temperature:0.,top_k:0,top_p:1.,seed:42};
        let cfg=GenerationConfig{sampling,max_new_tokens:3,eos:Some(1),forbidden:&[0],budget:65536};
        let g=m.generate(&CpuReference,&[2],8,cfg,&cancel).unwrap();
        assert_eq!(g.generated(),&[1]);assert_eq!(g.stop,StopReason::Eos);
        let g=m.generate(&CpuReference,&[2],2,GenerationConfig{eos:None,..cfg},&cancel).unwrap();
        assert_eq!(g.stop,StopReason::ContextLimit);
        let t=m.generate_text(&CpuReference,&tok,"",8,TextConfig{sampling,max_new_tokens:2,budget:65536,max_output_bytes:8},&cancel).unwrap();
        assert_eq!(t.bytes,vec![0,0]);
        cancel.store(true,Ordering::Relaxed);
        assert_eq!(m.generate(&CpuReference,&[2],8,cfg,&cancel).unwrap().stop,StopReason::Cancelled);
        assert!(matches!(m.generate(&CpuReference,&[2],8,GenerationConfig{budget:0,..cfg},&cancel),Err(InferenceError::Budget)));
    }
}
