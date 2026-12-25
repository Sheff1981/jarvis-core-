#![forbid(unsafe_code)]
use std::{io::{self,Read,Write},net::{TcpListener,TcpStream},time::Duration};
use jarvis_native_reference::parameters::{DecoderLayout,DType};
const PAGE:&str=r#"<!doctype html><html lang="ru"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>JARVIS LAB</title><style>body{background:#101820;color:#d9e8ef;font:16px system-ui;max-width:720px;margin:40px auto;padding:20px}h1{color:#65d5ff}pre{white-space:pre-wrap;background:#192934;padding:20px;border-radius:12px}button{padding:12px;border:0;border-radius:8px;background:#65d5ff;color:#101820}</style><h1>JARVIS LAB</h1><p>Native Rust · System Diagnostics</p><pre id="status">Проверка...</pre><button id="refresh">Обновить диагностику</button><p>Диалог пока не подключён. Обученных весов нет.</p><script>async function refresh(){try{const r=await fetch('/api/status',{cache:'no-store'});if(!r.ok)throw Error(r.status);document.getElementById('status').textContent=JSON.stringify(await r.json(),null,2)}catch(e){document.getElementById('status').textContent='FAIL: '+e.message}}document.getElementById('refresh').onclick=refresh;refresh()</script></html>"#;
fn route(line:&str)->(&'static str,&'static str,String){
    match line{
        "GET / HTTP/1.1"|"GET / HTTP/1.0"=>("200 OK","text/html; charset=utf-8",PAGE.into()),
        "GET /api/status HTTP/1.1"|"GET /api/status HTTP/1.0"=>{
            match DecoderLayout::BILLION.registry(DType::F32,u64::MAX){
                Ok(r)=>("200 OK","application/json",format!(r#"{{"server":"PASS","registry":"PASS","parameters":{},"fp32_bytes":{},"trained_weights":false,"dialogue_connected":false,"voice_connected":false}}"#,r.elements(),r.bytes())),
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
    let listener=TcpListener::bind("127.0.0.1:8777")?;
    println!("JARVIS LAB http://127.0.0.1:8777");
    for s in listener.incoming(){match s{Ok(s)=>{if let Err(e)=serve(s){eprintln!("request: {e}");}},Err(e)=>eprintln!("accept: {e}")}}
    Ok(())
}
#[cfg(test)]
mod tests{
    use super::*;
    #[test]fn status_is_real_registry(){let (s,_,b)=route("GET /api/status HTTP/1.1");assert_eq!(s,"200 OK");assert!(b.contains("1032931328"));assert!(b.contains(r#""trained_weights":false"#));}
    #[test]fn routes(){assert_eq!(route("GET / HTTP/1.1").0,"200 OK");assert_eq!(route("POST / HTTP/1.1").0,"404 Not Found");}
}
