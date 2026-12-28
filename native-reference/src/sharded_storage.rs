//! Versioned FP32 shard records with bounded decoding and CRC32 integrity.
use std::io::{self, Read, Write};
const MAGIC: &[u8;8] = b"JRVSH001";
fn invalid() -> io::Error { io::Error::new(io::ErrorKind::InvalidData,"invalid shard") }
fn crc(mut c:u32, bytes:&[u8])->u32 {
    for &b in bytes { c ^= u32::from(b); for _ in 0..8 { c=(c>>1) ^ (0xedb88320 & 0u32.wrapping_sub(c&1)); } } c
}
fn number(r:&mut impl Read)->io::Result<u64> { let mut b=[0;8]; r.read_exact(&mut b)?; Ok(u64::from_le_bytes(b)) }
pub fn write_shard(w:&mut impl Write, offset:u64, values:&[f32])->io::Result<()> {
    let n=u64::try_from(values.len()).map_err(|_|invalid())?;
    if n==0 || offset.checked_add(n).is_none() || values.iter().any(|v|!v.is_finite()) { return Err(invalid()); }
    w.write_all(MAGIC)?;
    let o=offset.to_le_bytes(); let l=n.to_le_bytes();
    w.write_all(&o)?; w.write_all(&l)?;
    let mut c=crc(crc(!0,&o),&l);
    for v in values { let b=v.to_le_bytes(); c=crc(c,&b); w.write_all(&b)?; }
    w.write_all(&(!c).to_le_bytes())
}
pub fn read_shard(r:&mut impl Read, expected_offset:u64, expected_elements:u64, out:&mut [f32])->io::Result<()> {
    let mut magic=[0;8]; r.read_exact(&mut magic)?;
    if &magic!=MAGIC { return Err(invalid()); }
    let offset=number(r)?; let n=number(r)?;
    if offset!=expected_offset || n!=expected_elements || n==0 || offset.checked_add(n).is_none() || usize::try_from(n).ok()!=Some(out.len()) { return Err(invalid()); }
    let mut c=crc(crc(!0,&offset.to_le_bytes()),&n.to_le_bytes());
    // On any error the caller must discard the output buffer.
    for v in out { let mut b=[0;4]; r.read_exact(&mut b)?; c=crc(c,&b); *v=f32::from_le_bytes(b); if !v.is_finite(){return Err(invalid());} }
    let mut b=[0;4]; r.read_exact(&mut b)?;
    if u32::from_le_bytes(b)!=!c { return Err(invalid()); }
    Ok(())
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test] fn roundtrip(){let mut b=vec![];write_shard(&mut b,42,&[1.,-2.,3.]).unwrap();let mut out=[0.;3];read_shard(&mut &b[..],42,3,&mut out).unwrap();assert_eq!(out,[1.,-2.,3.]);}
    #[test] fn corruption(){let mut b=vec![];write_shard(&mut b,0,&[1.]).unwrap();b[24]^=1;assert!(read_shard(&mut &b[..],0,1,&mut [0.]).is_err());}
    #[test] fn truncated(){let mut b=vec![];write_shard(&mut b,0,&[1.]).unwrap();for i in 0..b.len(){assert!(read_shard(&mut &b[..i],0,1,&mut [0.]).is_err());}}
    #[test] fn bounds(){let mut b=vec![];assert!(write_shard(&mut b,u64::MAX,&[1.]).is_err());assert!(write_shard(&mut b,0,&[f32::NAN]).is_err());assert!(b.is_empty());write_shard(&mut b,0,&[1.]).unwrap();assert!(read_shard(&mut &b[..],1,1,&mut [0.]).is_err());assert!(read_shard(&mut &b[..],0,2,&mut [0.;2]).is_err());}
    #[test] fn crc_oracle(){assert_eq!(!crc(!0,b"123456789"),0xcbf43926);}
}
