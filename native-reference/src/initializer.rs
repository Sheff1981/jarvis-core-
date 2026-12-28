//! Stateless, chunk-independent FP32 weight initialization.
use crate::parameters::{DType, Parameter};
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Init { Zero, One, XavierUniform { fan_in: u64, fan_out: u64 }, HeUniform { fan_in: u64 }, Normal { std: f32 } }
#[derive(Debug, PartialEq, Eq)]
pub enum InitError { Format, Range, Configuration, NonFinite }
fn mix(mut x: u64) -> u64 {
    x = (x ^ (x >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94d049bb133111eb);
    x ^ (x >> 31)
}
fn uniform(seed: u64, index: u64, lane: u64) -> f64 {
    let x = mix(seed ^ mix(index) ^ lane);
    ((x >> 12) as f64 + 0.5) / 4503599627370496.0
}
pub fn parameter_seed(seed: u64, name: &str) -> u64 {
    name.bytes().fold(seed ^ 0xcbf29ce484222325, |h,b| (h ^ u64::from(b)).wrapping_mul(0x100000001b3))
}
pub fn fill(p: &Parameter, init: Init, seed: u64, offset: u64, out: &mut [f32]) -> Result<(), InitError> {
    if p.dtype != DType::F32 { return Err(InitError::Format); }
    let len = u64::try_from(out.len()).map_err(|_| InitError::Range)?;
    if offset.checked_add(len).filter(|&n| n <= p.elements).is_none() { return Err(InitError::Range); }
    let scale = match init {
        Init::Zero | Init::One => 0.0,
        Init::XavierUniform { fan_in, fan_out } if fan_in > 0 && fan_out > 0 => (6.0 / (fan_in as f64 + fan_out as f64)).sqrt(),
        Init::HeUniform { fan_in } if fan_in > 0 => (6.0 / fan_in as f64).sqrt(),
        Init::Normal { std } if std.is_finite() && std >= 0.0 && std <= f32::MAX / 10.0 => f64::from(std),
        _ => return Err(InitError::Configuration),
    };
    for (i, v) in out.iter_mut().enumerate() {
        let index = offset + i as u64;
        let u = uniform(seed,index,0x243f6a8885a308d3);
        let x = match init {
            Init::Zero => 0.0,
            Init::One => 1.0,
            Init::Normal { .. } => scale * (-2.0*u.ln()).sqrt() * (std::f64::consts::TAU * uniform(seed,index,0x13198a2e03707344)).cos(),
            _ => scale * (2.0*u-1.0),
        };
        *v = x as f32;
        if !v.is_finite() { return Err(InitError::NonFinite); }
    }
    Ok(())
}
#[cfg(test)]
mod tests {
    use super::*;
    use crate::parameters::Registry;
    fn param(dtype: DType) -> Parameter {
        let mut r = Registry::new(4096);
        r.register("weight", &[128], dtype).unwrap();
        r.get("weight").unwrap().clone()
    }
    #[test] fn chunk_invariance() {
        let p = param(DType::F32);
        for init in [Init::Zero, Init::One, Init::XavierUniform{fan_in:16,fan_out:8}, Init::HeUniform{fan_in:16}, Init::Normal{std:0.02}] {
            let mut a = [0.;128]; let mut b = [0.;128];
            fill(&p,init,42,0,&mut a).unwrap();
            fill(&p,init,42,0,&mut b[..37]).unwrap();
            fill(&p,init,42,37,&mut b[37..]).unwrap();
            assert_eq!(a,b);
        }
    }
    #[test] fn bounds_and_seed() {
        let p=param(DType::F32); let mut a=[0.;128]; let mut b=[0.;128];
        let init=Init::XavierUniform{fan_in:16,fan_out:8};
        fill(&p,init,parameter_seed(42,"a"),0,&mut a).unwrap();
        fill(&p,init,parameter_seed(42,"b"),0,&mut b).unwrap();
        assert_ne!(a,b); assert!(a.iter().all(|v| v.abs()<=0.5));
    }
    #[test] fn invalid_inputs() {
        let p=param(DType::F32); let mut a=[7.;2];
        assert_eq!(fill(&p,Init::Zero,0,127,&mut a),Err(InitError::Range));
        assert_eq!(fill(&p,Init::HeUniform{fan_in:0},0,0,&mut a),Err(InitError::Configuration));
        assert_eq!(fill(&p,Init::Normal{std:f32::NAN},0,0,&mut a),Err(InitError::Configuration));
        assert_eq!(fill(&param(DType::I4),Init::Zero,0,0,&mut a),Err(InitError::Format));
        assert_eq!(a,[7.;2]);
    }
}

/// Versioned initialization policy for the dense decoder registry.
pub const DECODER_POLICY_VERSION:u32=1;
pub fn decoder_policy(name:&str,p:&Parameter)->Result<Init,InitError>{
    if p.dtype!=DType::F32 {return Err(InitError::Format);}
    let role=if let Some(rest)=name.strip_prefix("layers."){
        let (index,role)=rest.split_once('.').ok_or(InitError::Configuration)?;
        if index.len()!=4 || !index.bytes().all(|b|b.is_ascii_digit()){
            return Err(InitError::Configuration);
        }
        match role{
            "attention_norm"|"ffn_norm"|"q"|"k"|"v"|"o"|"gate"|"up"|"down"=>role,
            _=>return Err(InitError::Configuration),
        }
    }else{
        match name{"embedding"|"head"|"final_norm"=>name,_=>return Err(InitError::Configuration)}
    };
    let elements=p.shape.iter().try_fold(1u64,|a,&b|a.checked_mul(b));
    if p.shape.contains(&0)||elements!=Some(p.elements)||p.dtype.bytes(p.elements)!=Some(p.bytes){
        return Err(InitError::Configuration);
    }
    match (role,p.shape.as_slice()){
        ("attention_norm"|"ffn_norm"|"final_norm",[_])=>Ok(Init::One),
        ("embedding",[_,_])=>Ok(Init::Normal{std:0.02}),
        ("q"|"k"|"v"|"o"|"gate"|"up"|"down"|"head",[a,b])=>Ok(Init::XavierUniform{fan_in:*a,fan_out:*b}),
        _=>Err(InitError::Configuration),
    }
}
pub fn fill_decoder(registry:&crate::parameters::Registry,name:&str,seed:u64,offset:u64,out:&mut[f32])->Result<(),InitError>{
    let p=registry.get(name).ok_or(InitError::Configuration)?;
    fill(p,decoder_policy(name,p)?,parameter_seed(seed,name),offset,out)
}
#[cfg(test)]
mod policy_tests{
    use super::*;
    use crate::parameters::{DecoderLayout,Registry};
    #[test]fn all_billion_roles(){
        let r=DecoderLayout::BILLION.registry(DType::F32,u64::MAX).unwrap();
        for (name,p) in r.iter(){
            let init=decoder_policy(name,p).unwrap();
            let mut out=[0.;8];
            fill_decoder(&r,name,42,0,&mut out).unwrap();
            assert!(out.iter().all(|x|x.is_finite()));
            if name.ends_with("_norm"){assert_eq!(init,Init::One);assert_eq!(out,[1.;8]);}
        }
    }
    #[test]fn deterministic_chunks(){
        let r=DecoderLayout::BILLION.registry(DType::F32,u64::MAX).unwrap();
        let mut a=[0.;16];let mut b=[0.;16];
        fill_decoder(&r,"layers.0000.q",42,100,&mut a).unwrap();
        fill_decoder(&r,"layers.0000.q",42,100,&mut b[..5]).unwrap();
        fill_decoder(&r,"layers.0000.q",42,105,&mut b[5..]).unwrap();
        assert_eq!(a,b);
        fill_decoder(&r,"layers.0000.k",42,100,&mut b).unwrap();
        assert_ne!(a,b);
    }
    #[test]fn rejects_unknown_and_invalid(){
        let mut r=Registry::new(1024);
        r.register("unknown",&[2,2],DType::F32).unwrap();
        r.register("layers.0000.q",&[4],DType::F32).unwrap();
        r.register("embedding",&[2,2],DType::I8).unwrap();
        let mut out=[7.;2];
        for name in ["unknown","layers.0000.q","missing"]{
            assert_eq!(fill_decoder(&r,name,0,0,&mut out),Err(InitError::Configuration));
        }
        assert_eq!(fill_decoder(&r,"embedding",0,0,&mut out),Err(InitError::Format));
        assert_eq!(out,[7.;2]);
    }
}
