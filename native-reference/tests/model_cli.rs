#![forbid(unsafe_code)]
use std::{fs,path::PathBuf,process::{Command,Output},sync::atomic::{AtomicU64,Ordering}};
static NEXT:AtomicU64=AtomicU64::new(0);
struct Sandbox(PathBuf);
impl Sandbox {
    fn new()->Self{
        loop {
            let p=std::env::temp_dir().join(format!("jarvis-cli-{}-{}",std::process::id(),NEXT.fetch_add(1,Ordering::Relaxed)));
            match fs::create_dir(&p){
                Ok(())=>return Self(p),
                Err(e) if e.kind()==std::io::ErrorKind::AlreadyExists=>continue,
                Err(e)=>panic!("{e}"),
            }
        }
    }
    fn run(&self,args:&[&str])->Output{
        Command::new(env!("CARGO_BIN_EXE_jarvis-model")).current_dir(&self.0).args(args).output().unwrap()
    }
    fn pass(&self,args:&[&str]){
        let o=self.run(args);
        assert!(o.status.success(),"{:?}: {}",args,String::from_utf8_lossy(&o.stderr));
    }
    fn fail(&self,args:&[&str]){
        let o=self.run(args);
        assert!(!o.status.success(),"{:?}",args);
        assert!(String::from_utf8_lossy(&o.stderr).contains("FAIL:"));
    }
}
impl Drop for Sandbox{fn drop(&mut self){let _=fs::remove_dir_all(&self.0);}}
#[test]
fn checkpoint_lifecycle(){
    let s=Sandbox::new();
    s.pass(&["init","tiny","1","a.jrv","42"]);
    s.pass(&["verify","tiny","1","a.jrv"]);
    s.pass(&["init","tiny","1","b.jrv","42"]);
    s.pass(&["init","tiny","1","c.jrv","43"]);
    let a=fs::read(s.0.join("a.jrv")).unwrap();
    assert_eq!(a,fs::read(s.0.join("b.jrv")).unwrap());
    assert_ne!(a,fs::read(s.0.join("c.jrv")).unwrap());
    s.fail(&["init","tiny","1","a.jrv","44"]);
    assert_eq!(a,fs::read(s.0.join("a.jrv")).unwrap());
    s.fail(&["verify","billion","1","a.jrv"]);
}
#[test]
fn rejects_damaged_checkpoints(){
    let s=Sandbox::new();
    s.pass(&["init","tiny","1","good.jrv","42"]);
    let a=fs::read(s.0.join("good.jrv")).unwrap();
    let mut bad=a.clone();
    let i=bad.len()-1;bad[i]^=1;
    fs::write(s.0.join("bad.jrv"),bad).unwrap();
    fs::write(s.0.join("short.jrv"),&a[..a.len()-1]).unwrap();
    let mut extra=a;extra.push(0);
    fs::write(s.0.join("extra.jrv"),extra).unwrap();
    for path in ["bad.jrv","short.jrv","extra.jrv","missing.jrv"]{
        s.fail(&["verify","tiny","1",path]);
    }
}
