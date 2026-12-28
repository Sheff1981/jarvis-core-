#![forbid(unsafe_code)]
use jarvis_native_reference::{parameters::{DecoderLayout,DType},memory_planner,checkpoint};
use std::path::Path;
const HELP:&str="jarvis-model plan <tiny|100m|135m-ru|billion> <chunk-MiB>\njarvis-model init <tiny|100m|135m-ru|billion> <chunk-MiB> <path> <seed>\njarvis-model verify <tiny|100m|135m-ru|billion> <chunk-MiB> <path>\njarvis-model library-source-check <registry.tsv> <source-url>\njarvis-model library-import <registry.tsv> <docs> <meta> <file> <source-url> <author> <license> <language> <discipline>\njarvis-model library-acquire <registry.tsv> <originals> <metadata> <file> <source-url> <document-url> <author> <license> <language> <discipline> <retrieved-unix-seconds>\njarvis-model library-acquisition-audit <originals> <metadata> <max-entries>\njarvis-model library-import-acquired <registry> <docs> <meta> <lineage> <record> <originals>";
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
    if args.len()==10 && args[0]=="library-import"{
        use std::io::Read;
        use jarvis_native_reference::corpus::{DiskCorpus,SourceRegistry,Provenance,import_reviewed_batch,quality_signals,audit_library};
        let mut registry=String::new();
        std::fs::File::open(&args[1]).map_err(|e|e.to_string())?.take(1024*1024+1).read_to_string(&mut registry).map_err(|e|e.to_string())?;
        let registry=SourceRegistry::from_tsv(&registry).map_err(|e|e.to_string())?;
        if !registry.allows(&args[5]){return Err("source not approved".into());}
        let mut corpus=DiskCorpus::open(Path::new(&args[2]),1024*1024,100000).map_err(|e|e.to_string())?;
        let meta=Path::new(&args[3]);
        if corpus.len().map_err(|e|e.to_string())?>0 || meta.exists(){audit_library(&corpus,meta).map_err(|e|e.to_string())?;}
        let p=Provenance{source:args[5].clone(),author:args[6].clone(),license:args[7].clone(),language:args[8].clone(),discipline:args[9].clone()};
        let stats=import_reviewed_batch(&mut corpus,meta,[(std::path::PathBuf::from(&args[4]),p)],1,&registry,|text|{
            if quality_signals(text,1024*1024)?.alphabetic==0{return Err(std::io::Error::other("No alphabetic text"));}
            Ok(())
        },|_,status|{println!("{status}");Ok(())}).map_err(|e|e.to_string())?;
        if stats.failed>0 || stats.empty>0{return Err("document not imported".into());}
        let count=audit_library(&corpus,meta).map_err(|e|e.to_string())?;
        println!("PASS library documents={count} accepted={} duplicates={}",stats.accepted,stats.duplicates);
        return Ok(());
    }
    if args.len()==12 && args[0]=="library-acquire"{
        use std::io::Read;
        use jarvis_native_reference::corpus::{SourceRegistry,Provenance,AcquisitionManifest,stage_local_text,commit_acquisition};
        let mut registry=String::new();
        std::fs::File::open(&args[1]).map_err(|e|e.to_string())?.take(1024*1024+1).read_to_string(&mut registry).map_err(|e|e.to_string())?;
        let registry=SourceRegistry::from_tsv(&registry).map_err(|e|e.to_string())?;
        if !registry.allows(&args[5]){return Err("source not approved".into());}
        let staged=stage_local_text(Path::new(&args[4]),16*1024*1024).map_err(|e|e.to_string())?;
        let p=Provenance{source:args[5].clone(),author:args[7].clone(),license:args[8].clone(),language:args[9].clone(),discipline:args[10].clone()};
        let timestamp=args[11].parse::<u64>().map_err(|e|e.to_string())?;
        let manifest=AcquisitionManifest::new(&registry,p,args[6].clone(),timestamp,&staged).map_err(|e|e.to_string())?;
        let path=commit_acquisition(Path::new(&args[3]),Path::new(&args[2]),&manifest,staged.text.as_bytes()).map_err(|e|e.to_string())?;
        println!("PASS acquisition {}",path.display());
        return Ok(());
    }
    if args.len()==4 && args[0]=="library-acquisition-audit"{
        let budget=args[3].parse::<usize>().map_err(|e|e.to_string())?;
        let audit=jarvis_native_reference::corpus::audit_acquisition_library(Path::new(&args[2]),Path::new(&args[1]),budget).map_err(|e|e.to_string())?;
        println!("PASS acquisition records={} originals={}",audit.records,audit.originals);
        return Ok(());
    }
    if args.len()==7 && args[0]=="library-import-acquired"{
        use std::io::Read;
        use jarvis_native_reference::corpus::*;
        let mut raw=String::new();
        std::fs::File::open(&args[1]).map_err(|e|e.to_string())?.take(1024*1024+1).read_to_string(&mut raw).map_err(|e|e.to_string())?;
        let registry=SourceRegistry::from_tsv(&raw).map_err(|e|e.to_string())?;
        let record=Path::new(&args[5]);let originals=Path::new(&args[6]);
        let m=audit_acquisition_record(record,originals).map_err(|e|e.to_string())?;
        if !registry.allows(&m.source.source){return Err("source not approved".into());}
        let mut corpus=DiskCorpus::open(Path::new(&args[2]),1024*1024,100000).map_err(|e|e.to_string())?;
        let meta=Path::new(&args[3]);let lineage=Path::new(&args[4]);
        if corpus.len().map_err(|e|e.to_string())?>0 || meta.exists(){audit_library(&corpus,meta).map_err(|e|e.to_string())?;}
        import_acquisition_with_lineage(&mut corpus,meta,lineage,record,originals,&registry,|text|{
            if quality_signals(text,1024*1024)?.alphabetic==0{return Err(std::io::Error::other("No alphabetic text"));}
            Ok(())
        }).map_err(|e|e.to_string())?;
        let proof=store_acquisition_lineage(lineage,record,originals,1024*1024).map_err(|e|e.to_string())?;
        if !verify_acquisition_lineage(&corpus,meta,&proof,record,originals).map_err(|e|e.to_string())?{return Err("Exact corpus membership not established".into());}
        println!("PASS acquired corpus membership {}",proof.display());
        return Ok(());
    }
    let command=args.first().map(String::as_str).ok_or(HELP)?;
    let count=match command{"plan"=>3,"init"=>5,"verify"=>4,_=>return Err(HELP.into())};
    if args.len()!=count{return Err(HELP.into());}
    let layout=match args[1].as_str(){
        "tiny"=>DecoderLayout{vocab:256,hidden:32,heads:4,layers:2,ff:64},
        "100m"=>DecoderLayout::PILOT_100M,
        "135m-ru"=>DecoderLayout::PILOT_135M_RU,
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
    #[test]fn library_import_cli(){
        let root=std::env::temp_dir().join(format!("jarvis-import-cli-{}-{}",std::process::id(),std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_nanos()));
        std::fs::create_dir_all(&root).unwrap();
        let registry=root.join("registry.tsv");let docs=root.join("docs");let meta=root.join("meta");let input=root.join("input.txt");
        std::fs::write(&registry,"id\turl\tlanguage_hint\tdiscipline_hint\tlicense_status\treview_status\tadmission\ntest\thttps://example.org/\tru\tscience\tVERIFIED\tAPPROVED\tALLOW\n").unwrap();
        std::fs::write(&input,"Наука изучает мир").unwrap();
        let command=|source:&str|args(&["library-import",registry.to_str().unwrap(),docs.to_str().unwrap(),meta.to_str().unwrap(),input.to_str().unwrap(),source,"Test","CC0-1.0","ru","science"]);
        assert!(run(&command("https://unknown.example/")).is_err());
        assert!(!docs.exists());
        assert!(run(&command("https://example.org/")).is_ok());
        assert!(run(&command("https://example.org/")).is_ok());
        std::fs::write(&input,"123 !!!").unwrap();
        assert!(run(&command("https://example.org/")).is_err());
        let corpus=jarvis_native_reference::corpus::DiskCorpus::open(&docs,1024*1024,100000).unwrap();
        assert_eq!(jarvis_native_reference::corpus::audit_library(&corpus,&meta).unwrap(),1);
        std::fs::remove_dir_all(root).unwrap();
    }
    #[test]fn acquisition_cli(){
        let root=std::env::temp_dir().join(format!("jarvis-acq-cli-{}-{}",std::process::id(),std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_nanos()));
        std::fs::create_dir_all(&root).unwrap();
        let registry=root.join("registry.tsv");let originals=root.join("originals");let meta=root.join("meta");let input=root.join("input.txt");
        std::fs::write(&registry,"id\turl\tlanguage_hint\tdiscipline_hint\tlicense_status\treview_status\tadmission\ntest\thttps://example.org/\tru\tscience\tVERIFIED\tAPPROVED\tALLOW\n").unwrap();
        std::fs::write(&input,"Наука изучает мир\r\n").unwrap();
        let command=|source:&str|args(&["library-acquire",registry.to_str().unwrap(),originals.to_str().unwrap(),meta.to_str().unwrap(),input.to_str().unwrap(),source,"https://example.org/book","","CC0-1.0","ru","science","1"]);
        let audit=args(&["library-acquisition-audit",originals.to_str().unwrap(),meta.to_str().unwrap(),"10"]);
        assert!(run(&command("https://unknown.example/")).is_err());
        assert!(!originals.exists());
        assert!(run(&command("https://example.org/")).is_ok());
        assert!(run(&command("https://example.org/")).is_ok());
        assert!(run(&audit).is_ok());
        let record=std::fs::read_dir(&meta).unwrap().next().unwrap().unwrap().path();
        let m=jarvis_native_reference::corpus::audit_acquisition_record(&record,&originals).unwrap();
        assert_eq!(m.source.author,"UNKNOWN");
        assert_eq!(std::fs::read_dir(&originals).unwrap().count(),1);
        assert_eq!(std::fs::read_dir(&meta).unwrap().count(),1);
        let docs=root.join("docs");let corpus_meta=root.join("corpus-meta");let lineage=root.join("lineage");
        let import=args(&["library-import-acquired",registry.to_str().unwrap(),docs.to_str().unwrap(),corpus_meta.to_str().unwrap(),lineage.to_str().unwrap(),record.to_str().unwrap(),originals.to_str().unwrap()]);
        assert!(run(&import).is_ok());
        assert!(run(&import).is_ok());
        assert_eq!(std::fs::read_dir(&docs).unwrap().count(),1);
        assert_eq!(std::fs::read_dir(&lineage).unwrap().count(),1);
        std::fs::write(&record,b"corrupt").unwrap();
        assert!(run(&import).is_err());
        assert!(run(&audit).is_err());
        std::fs::remove_dir_all(root).unwrap();
    }
    #[test]fn plans(){for profile in ["tiny","100m","135m-ru","billion"]{assert!(run(&args(&["plan",profile,"48"])).is_ok());}}
    #[test]fn rejects(){for s in [&["plan","tiny","0"][..],&["plan","bad","1"],&["init","tiny","1"],&["plan","tiny","65"]]{assert!(run(&args(s)).is_err());}}
}
