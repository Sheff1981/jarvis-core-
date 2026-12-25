//! Streaming checkpoint with exact registry binding and bounded scratch space.
//! A failed read invalidates the checkpoint; consumers must stage side effects.
use std::io::{self, Read, Write};
use crate::{parameters::{Registry,DType}, initializer::{self,Init}, memory_planner::Chunks, sharded_storage::{read_shard,write_shard}};
const MAGIC:&[u8;8]=b"JRVCP001";
fn invalid()->io::Error {io::Error::new(io::ErrorKind::InvalidData,"invalid checkpoint")}
fn num(r:&mut impl Read)->io::Result<u64>{let mut b=[0;8];r.read_exact(&mut b)?;Ok(u64::from_le_bytes(b))}
fn put(w:&mut impl Write,n:u64)->io::Result<()>{w.write_all(&n.to_le_bytes())}
fn scratch(reg:&Registry,budget:u64)->io::Result<Vec<f32>>{
    if budget<4 || reg.iter().any(|(_,p)|p.dtype!=DType::F32){return Err(invalid());}
    let max=reg.iter().map(|(_,p)|p.elements).max().unwrap_or(0).min(budget/4);
    let n=usize::try_from(max).map_err(|_|invalid())?;
    let mut v=Vec::new();v.try_reserve_exact(n).map_err(|_|invalid())?;v.resize(n,0.);Ok(v)
}
pub fn save_initialized(w:&mut impl Write,reg:&Registry,budget:u64,seed:u64,policy:impl Fn(&str)->Init)->io::Result<()>{
    let mut buf=scratch(reg,budget)?;
    w.write_all(MAGIC)?;put(w,budget)?;put(w,reg.iter().count() as u64)?;
    for (name,p) in reg.iter(){
        put(w,name.len() as u64)?;w.write_all(name.as_bytes())?;
        put(w,p.shape.len() as u64)?;for &d in &p.shape{put(w,d)?;}
        let init=policy(name);
        for c in Chunks::new(p.dtype,p.elements,budget).map_err(|_|invalid())?{
            let out=&mut buf[..c.elements as usize];
            initializer::fill(p,init,initializer::parameter_seed(seed,name),c.offset,out).map_err(|_|invalid())?;
            write_shard(w,c.offset,out)?;
        }
    }
    w.flush()
}
pub fn load(r:&mut impl Read,reg:&Registry,max_budget:u64,mut consume:impl FnMut(&str,u64,&[f32])->io::Result<()>)->io::Result<()>{
    let mut magic=[0;8];r.read_exact(&mut magic)?;if &magic!=MAGIC{return Err(invalid());}
    let budget=num(r)?;if budget>max_budget{return Err(invalid());}
    if num(r)?!=reg.iter().count() as u64{return Err(invalid());}
    let mut buf=scratch(reg,budget)?;
    for (name,p) in reg.iter(){
        if num(r)?!=name.len() as u64{return Err(invalid());}
        let mut b=[0;256];r.read_exact(&mut b[..name.len()])?;if &b[..name.len()]!=name.as_bytes(){return Err(invalid());}
        if num(r)?!=p.shape.len() as u64{return Err(invalid());}
        for &d in &p.shape{if num(r)?!=d{return Err(invalid());}}
        for c in Chunks::new(p.dtype,p.elements,budget).map_err(|_|invalid())?{
            let out=&mut buf[..c.elements as usize];read_shard(r,c.offset,c.elements,out)?;
            consume(name,c.offset,out)?;
        }
    }
    let mut tail=[0;1];if r.read(&mut tail)?!=0{return Err(invalid());}Ok(())
}
#[cfg(test)]
mod tests{
    use super::*;
    fn registry()->Registry{let mut r=Registry::new(1024);r.register("a",&[5],DType::F32).unwrap();r.register("b",&[2,3],DType::F32).unwrap();r}
    #[test]fn roundtrip(){let r=registry();let mut b=vec![];save_initialized(&mut b,&r,8,42,|n|if n=="a"{Init::One}else{Init::Zero}).unwrap();let mut n=0;load(&mut &b[..],&r,8,|name,_,v|{assert!(v.iter().all(|&x|x==if name=="a"{1.}else{0.}));n+=v.len();Ok(())}).unwrap();assert_eq!(n,11);}
    #[test]fn rejects_truncated_and_trailing(){let r=registry();let mut b=vec![];save_initialized(&mut b,&r,8,0,|_|Init::Zero).unwrap();for i in 0..b.len(){assert!(load(&mut &b[..i],&r,8,|_,_,_|Ok(())).is_err());}b.push(0);assert!(load(&mut &b[..],&r,8,|_,_,_|Ok(())).is_err());}
    #[test]fn rejects_budget_and_registry(){let r=registry();let mut b=vec![];save_initialized(&mut b,&r,8,0,|_|Init::Zero).unwrap();assert!(load(&mut &b[..],&r,4,|_,_,_|Ok(())).is_err());assert!(load(&mut &b[..],&Registry::new(0),8,|_,_,_|Ok(())).is_err());}
    #[test]fn unsupported_format(){let mut r=Registry::new(8);r.register("a",&[2],DType::I8).unwrap();let mut b=vec![];assert!(save_initialized(&mut b,&r,8,0,|_|Init::Zero).is_err());assert!(b.is_empty());}
}
