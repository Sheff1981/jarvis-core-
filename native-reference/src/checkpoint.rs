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

/// Publish a complete checkpoint by same-directory rename.
/// The parent directory must be trusted. On Unix, sync directory metadata
/// after publication; an error at that stage means publication may have occurred.
pub fn atomic_save(path:&std::path::Path, write:impl FnOnce(&mut std::fs::File)->io::Result<()>)->io::Result<()>{
    use std::fs::{self,OpenOptions};
    use std::sync::atomic::{AtomicU64,Ordering};
    static NEXT:AtomicU64=AtomicU64::new(0);
    let parent=path.parent().filter(|p|!p.as_os_str().is_empty()).unwrap_or(std::path::Path::new("."));
    if path.file_name().is_none(){return Err(invalid());}
    let (temp,mut file)=loop{
        let id=NEXT.fetch_add(1,Ordering::Relaxed);
        let temp=parent.join(format!(".jarvis-checkpoint-{}-{}.tmp",std::process::id(),id));
        match OpenOptions::new().write(true).create_new(true).open(&temp){
            Ok(f)=>break(temp,f),
            Err(e) if e.kind()==io::ErrorKind::AlreadyExists=>continue,
            Err(e)=>return Err(e),
        }
    };
    struct Cleanup(std::path::PathBuf);
    impl Drop for Cleanup{fn drop(&mut self){let _=std::fs::remove_file(&self.0);}}
    let guard=Cleanup(temp);
    let result=write(&mut file).and_then(|_|file.sync_all());
    drop(file);
    result?;
    fs::rename(&guard.0,path)?;
    #[cfg(unix)]
    fs::File::open(parent)?.sync_all()?;
    Ok(())
}
pub fn save_initialized_file(path:&std::path::Path,reg:&Registry,budget:u64,seed:u64,policy:impl Fn(&str)->Init)->io::Result<()>{
    atomic_save(path,|f|save_initialized(&mut io::BufWriter::new(f),reg,budget,seed,policy))
}
#[cfg(test)]
mod persistence_tests{
    use super::*;
    use std::fs;
    use std::sync::atomic::{AtomicU64,Ordering};
    struct Dir(std::path::PathBuf);
    impl Dir{fn new()->Self{
        static NEXT:AtomicU64=AtomicU64::new(0);
        loop{let p=std::env::temp_dir().join(format!("jarvis-persist-{}-{}",std::process::id(),NEXT.fetch_add(1,Ordering::Relaxed)));
        match fs::create_dir(&p){Ok(())=>return Self(p),Err(e) if e.kind()==io::ErrorKind::AlreadyExists=>continue,Err(e)=>panic!("{}",e)}}
    }}
    impl Drop for Dir{fn drop(&mut self){let _=fs::remove_dir_all(&self.0);}}
    #[test]fn publish_and_replace(){let d=Dir::new();let p=d.0.join("model");atomic_save(&p,|f|f.write_all(b"old")).unwrap();atomic_save(&p,|f|f.write_all(b"new")).unwrap();assert_eq!(fs::read(&p).unwrap(),b"new");assert_eq!(fs::read_dir(&d.0).unwrap().count(),1);}
    #[test]fn failed_write_preserves_previous(){let d=Dir::new();let p=d.0.join("model");fs::write(&p,b"old").unwrap();assert!(atomic_save(&p,|f|{f.write_all(b"partial")?;Err(invalid())}).is_err());assert_eq!(fs::read(&p).unwrap(),b"old");assert_eq!(fs::read_dir(&d.0).unwrap().count(),1);}
    #[test]fn initialized_file_roundtrip(){let d=Dir::new();let p=d.0.join("model");let mut r=Registry::new(64);r.register("a",&[5],DType::F32).unwrap();save_initialized_file(&p,&r,8,42,|_|Init::One).unwrap();let mut n=0;load(&mut fs::File::open(p).unwrap(),&r,8,|_,_,v|{assert!(v.iter().all(|&x|x==1.));n+=v.len();Ok(())}).unwrap();assert_eq!(n,5);}
}

/// Materialize the registered decoder with the versioned initialization policy.
/// Validate every role before opening the temporary checkpoint.
pub fn materialize_decoder(path:&std::path::Path,reg:&Registry,budget:u64,seed:u64)->io::Result<()>{
    if reg.iter().next().is_none(){return Err(invalid());}
    let mut policies=std::collections::BTreeMap::new();
    for (name,p) in reg.iter(){
        policies.insert(name,initializer::decoder_policy(name,p).map_err(|_|invalid())?);
    }
    save_initialized_file(path,reg,budget,seed,|name|policies[name])
}
/// Verify every shard and registry entry without retaining the model.
pub fn verify_decoder_file(path:&std::path::Path,reg:&Registry,budget:u64)->io::Result<()>{
    let mut reader=io::BufReader::new(std::fs::File::open(path)?);
    load(&mut reader,reg,budget,|_,_,_|Ok(()))
}
#[cfg(test)]
mod materialization_tests{
    use super::*;
    #[test]fn policy_roundtrip(){
        let dir=std::env::temp_dir().join(format!("jarvis-materialize-{}",std::process::id()));
        std::fs::create_dir(&dir).unwrap();
        struct Cleanup(std::path::PathBuf);
        impl Drop for Cleanup{fn drop(&mut self){let _=std::fs::remove_dir_all(&self.0);}}
        let guard=Cleanup(dir);
        let path=guard.0.join("model");
        let mut r=Registry::new(1024);
        r.register("embedding",&[3,4],DType::F32).unwrap();
        r.register("final_norm",&[4],DType::F32).unwrap();
        materialize_decoder(&path,&r,12,42).unwrap();
        verify_decoder_file(&path,&r,12).unwrap();
        load(&mut std::fs::File::open(&path).unwrap(),&r,12,|name,offset,values|{
            let mut expected=vec![0.;values.len()];
            initializer::fill_decoder(&r,name,42,offset,&mut expected).unwrap();
            assert_eq!(values,expected.as_slice());Ok(())
        }).unwrap();
        let old=std::fs::read(&path).unwrap();
        r.register("unknown",&[1],DType::F32).unwrap();
        assert!(materialize_decoder(&path,&r,12,42).is_err());
        assert_eq!(std::fs::read(&path).unwrap(),old);
    }
}
