#![forbid(unsafe_code)]
use jarvis_native_reference::{parameters::{DecoderLayout,DType},memory_planner,checkpoint};
use std::path::Path;
const HELP:&str="jarvis-model plan <tiny|billion> <chunk-MiB>\njarvis-model init <tiny|billion> <chunk-MiB> <path> <seed>\njarvis-model verify <tiny|billion> <chunk-MiB> <path>\njarvis-model library-source-check <registry.tsv> <source-url>";
fn run(args:&[String])->Result<(),String>{
    if args.len()==1 && args[0]=="--help"{println!("{HELP}");return Ok(());}
    if args.len()==3 && args[0]=="library-source-check"{
        use std::io::Read;
        let file=std::fs::File::open(&args[1]).map_err(|e|e.to_string())?;
        let mut registry=String::new();
        file.take(1024*1024+1).read_to_string(&mut registry).map_err(|e|e.to_string())?;
        let registry=jarvis_native_reference::corpus::SourceRegistry::from_tsv(&registry).map_err(|e|e.to_string())?;
        if !registry.allows(&args[2]){return Err("source not approved".into());}
        println!("PASS source approved");
        return Ok(());
    }
    let command=args.first().map(String::as_str).ok_or(HELP)?;
    let count=match command{"plan"=>3,"init"=>5,"verify"=>4,_=>return Err(HELP.into())};
    if args.len()!=count{return Err(HELP.into());}
    let layout=match args[1].as_str(){
        "tiny"=>DecoderLayout{vocab:256,hidden:32,heads:4,layers:2,ff:64},
        "billion"=>DecoderLayout::BILLION,
        _=>return Err("unknown profile".into()),
    };
    let mib=args[2].parse::<u64>().map_err(|_|"invalid chunk budget")?;
    if !(1..=64).contains(&mib){return Err("chunk budget must be 1..64 MiB".into());}
    let budget=mib*1024*1024;
    let reg=layout.registry(DType::F32,u64::MAX).map_err(|e|format!("{e:?}"))?;
    let plan=memory_planner::plan(&reg,budget,0).map_err(|e|format!("{e:?}"))?;
    println!("parameters={} weight_bytes={} chunks={} peak_payload_bytes={}",reg.elements(),reg.bytes(),plan.chunks,plan.peak_payload_bytes);
    match command{
        "init"=>{
            let seed=args[4].parse::<u64>().map_err(|_|"invalid seed")?;
            let path=Path::new(&args[3]);
            if path.exists(){return Err("destination exists; choose a new path".into());}
            checkpoint::materialize_decoder(path,&reg,budget,seed).map_err(|e|e.to_string())?;
            println!("PASS initialized");
        },
        "verify"=>{
            checkpoint::verify_decoder_file(Path::new(&args[3]),&reg,budget).map_err(|e|e.to_string())?;
            println!("PASS verified");
        },
        _=>{},
    }
    Ok(())
}
fn main()->std::process::ExitCode{
    match run(&std::env::args().skip(1).collect::<Vec<_>>()){
        Ok(())=>std::process::ExitCode::SUCCESS,
        Err(e)=>{eprintln!("FAIL: {e}");std::process::ExitCode::FAILURE}
    }
}
#[cfg(test)]
mod tests{
    use super::*;
    fn args(s:&[&str])->Vec<String>{s.iter().map(|x|x.to_string()).collect()}
    #[test]fn source_check_cli(){
        let path=std::env::temp_dir().join(format!("jarvis-registry-cli-{}-{}.tsv",std::process::id(),std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_nanos()));
        std::fs::write(&path,"id\turl\tlanguage_hint\tdiscipline_hint\tlicense_status\treview_status\tadmission\ntest\thttps://example.org/\tru\tscience\tVERIFIED\tAPPROVED\tALLOW\n").unwrap();
        let p=path.to_str().unwrap();
        assert!(run(&args(&["library-source-check",p,"https://example.org/"])).is_ok());
        assert!(run(&args(&["library-source-check",p,"https://unknown.example/"])).is_err());
        std::fs::write(&path,"invalid").unwrap();
        assert!(run(&args(&["library-source-check",p,"https://example.org/"])).is_err());
        std::fs::remove_file(path).unwrap();
    }
    #[test]fn plans(){for profile in ["tiny","billion"]{assert!(run(&args(&["plan",profile,"48"])).is_ok());}}
    #[test]fn rejects(){for s in [&["plan","tiny","0"][..],&["plan","bad","1"],&["init","tiny","1"],&["plan","tiny","65"]]{assert!(run(&args(s)).is_err());}}
}
