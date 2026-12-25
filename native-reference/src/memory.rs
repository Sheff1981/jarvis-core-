//! Bounded structured factual memory, independent of neural weights.
use crate::Error;
#[derive(Debug,Clone,PartialEq,Eq)]
pub struct Fact {
    pub category:String,
    pub key:String,
    pub value:String,
    pub priority:u8,
}
pub struct Memory {
    facts:Vec<Fact>,
    max_facts:usize,
    max_bytes:usize,
    used:usize,
}
impl Memory {
    pub fn new(max_facts:usize,max_bytes:usize)->Result<Self,Error>{
        if max_facts==0 || max_facts>100_000{return Err(Error::Budget);}
        Ok(Self{facts:Vec::new(),max_facts,max_bytes,used:0})
    }
    pub fn len(&self)->usize{self.facts.len()}
    pub fn is_empty(&self)->bool{self.facts.is_empty()}
    pub fn payload_bytes(&self)->usize{self.used}
    pub fn get(&self,category:&str,key:&str)->Option<&Fact>{
        self.facts.iter().find(|f|f.category==category && f.key==key)
    }
    pub fn put(&mut self,category:&str,key:&str,value:&str,priority:u8)->Result<(),Error>{
        if category.trim().is_empty() || key.trim().is_empty() || value.trim().is_empty() || priority>100{return Err(Error::Shape);}
        let n=category.len().checked_add(key.len()).and_then(|n|n.checked_add(value.len())).ok_or(Error::Budget)?;
        let pos=self.facts.iter().position(|f|f.category==category && f.key==key);
        let old=pos.map(|i|{let f=&self.facts[i];f.category.len()+f.key.len()+f.value.len()}).unwrap_or(0);
        let next=(self.used-old).checked_add(n).ok_or(Error::Budget)?;
        if next>self.max_bytes || (pos.is_none() && self.len()>=self.max_facts){return Err(Error::Budget);}
        fn copy(s:&str)->Result<String,Error>{let mut out=String::new();out.try_reserve_exact(s.len()).map_err(|_|Error::Budget)?;out.push_str(s);Ok(out)}
        let f=Fact{category:copy(category)?,key:copy(key)?,value:copy(value)?,priority};
        if let Some(i)=pos{self.facts[i]=f;}else{self.facts.try_reserve(1).map_err(|_|Error::Budget)?;self.facts.push(f);}
        self.used=next;Ok(())
    }
    pub fn remove(&mut self,category:&str,key:&str)->bool{
        if let Some(i)=self.facts.iter().position(|f|f.category==category && f.key==key){
            let f=self.facts.remove(i);self.used-=f.category.len()+f.key.len()+f.value.len();true
        }else{false}
    }
    /// Exact substring retrieval, ranked by priority with stable insertion-order ties.
    pub fn search(&self,query:&str,limit:usize)->Result<Vec<&Fact>,Error>{
        if query.trim().is_empty(){return Err(Error::Shape);}
        let limit=limit.min(self.len());
        let mut out:Vec<&Fact>=Vec::new();
        out.try_reserve_exact(limit).map_err(|_|Error::Budget)?;
        if limit==0{return Ok(out);}
        for f in &self.facts{
            if !(f.category.contains(query)||f.key.contains(query)||f.value.contains(query)){continue;}
            let i=out.partition_point(|x|x.priority>=f.priority);
            if i>=limit{continue;}
            if out.len()==limit{out.pop();}
            out.insert(i,f);
        }
        Ok(out)
    }
}
#[cfg(test)]
mod tests{
    use super::*;
    #[test]fn unicode_rank_and_update(){
        let mut m=Memory::new(4,256).unwrap();
        m.put("проект","имя","JARVIS",10).unwrap();
        m.put("проект","язык","Rust",90).unwrap();
        assert_eq!(m.search("проект",1).unwrap()[0].value,"Rust");
        m.put("проект","имя","JARVIS Native",100).unwrap();
        assert_eq!(m.len(),2);assert_eq!(m.search("проект",2).unwrap()[0].key,"имя");
    }
    #[test]fn rejection_is_atomic(){
        let mut m=Memory::new(1,8).unwrap();
        m.put("a","b","c",1).unwrap();
        assert_eq!(m.put("a","b","12345678",2),Err(Error::Budget));
        assert_eq!(m.put("x","y","z",2),Err(Error::Budget));
        assert_eq!(m.get("a","b").unwrap().value,"c");
        assert_eq!(m.payload_bytes(),3);
        assert!(m.remove("a","b"));assert_eq!(m.payload_bytes(),0);
    }
    #[test]fn stable_ties_and_validation(){
        let mut m=Memory::new(3,64).unwrap();
        m.put("a","first","x",5).unwrap();m.put("a","second","x",5).unwrap();
        assert_eq!(m.search("x",1).unwrap()[0].key,"first");
        assert!(m.search("x",0).unwrap().is_empty());
        assert!(m.search("",1).is_err());assert!(m.put("a","b","c",101).is_err());
    }
}
