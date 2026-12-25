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
    pub fn next_logits(&self,backend:&dyn Backend,ids:&[usize],max_context:usize,total_budget:usize)->Result<Tensor,InferenceError>{
        let budget=total_budget.checked_sub(self.bytes).ok_or(InferenceError::Budget)?;
        let mut blocks=Vec::new();
        for i in 0..self.layout.layers{
            let get=|name:&str|self.weights.get(&format!("layers.{i:04}.{name}")).ok_or(InferenceError::Layout);
            blocks.push(BlockWeights{attention_norm:get("attention_norm")?,q:get("q")?,k:get("k")?,v:get("v")?,o:get("o")?,ffn_norm:get("ffn_norm")?,gate:get("gate")?,up:get("up")?,down:get("down")?});
        }
        let get=|name:&str|self.weights.get(name).ok_or(InferenceError::Layout);
        let heads=usize::try_from(self.layout.heads).map_err(|_|InferenceError::Layout)?;
        let model=LanguageModel::new(ModelConfig{block:BlockConfig{heads,epsilon:1e-5},max_context},get("embedding")?,&blocks,get("final_norm")?,get("head")?).map_err(InferenceError::Compute)?;
        model.next_logits(backend,ids,budget).map_err(InferenceError::Compute)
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
