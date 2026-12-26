//! Conservative, explainable Russian span extraction for short stories.
//! This is a symbolic evidence tool, NOT learned language comprehension.
//! It never sees the expected answer and abstains when a span is unavailable.
#[derive(Debug,Clone,Copy,PartialEq,Eq)]
pub enum QuestionKind { What, Whom, Where, When, Why }

#[derive(Debug,Clone,PartialEq,Eq)]
pub struct Evidence {
    pub kind:QuestionKind,
    pub answer:String,
    pub sentence:String,
}

fn words(input:&str)->Vec<&str>{
    input.split_whitespace()
        .map(|w|w.trim_matches(|c:char| !c.is_alphanumeric() && c!='-'))
        .filter(|w|!w.is_empty())
        .collect()
}
fn normalized(input:&str)->String{input.to_lowercase().replace('ё',"е")}
fn formatted(phrase:&str)->Option<String>{
    let s=phrase.trim().trim_matches(|c:char|c=='.'||c==','||c=='!'||c=='?'||c==':'||c==';').trim();
    if s.is_empty() || s.len()>256 {return None;}
    let mut chars=s.chars();
    let first=chars.next()?;
    Some(format!("{}{}.",first.to_uppercase(),chars.as_str()))
}
fn stopword(s:&str)->bool{
    matches!(s,"что"|"кого"|"где"|"когда"|"почему"|"в"|"на"|"и"|"он"|"она"|"его"|"её"|"у"|"к"|"во"|"от"|"до"|"после"|"возле"|"из"|"с"|"со"|"под"|"за"|"был"|"была"|"это"|"то"|"же")
}
fn kind(question:&str)->Option<QuestionKind>{
    match normalized(words(question).first()?).as_str(){
        "что"=>Some(QuestionKind::What),
        "кого"=>Some(QuestionKind::Whom),
        "где"=>Some(QuestionKind::Where),
        "когда"=>Some(QuestionKind::When),
        "почему"=>Some(QuestionKind::Why),
        _=>None,
    }
}
fn sentence<'a>(story:&'a str,question:&str)->Option<&'a str>{
    let qw=words(question).into_iter().map(normalized).filter(|w|!stopword(w)).collect::<Vec<_>>();
    let mut chosen=None;
    let mut max=0usize;
    let mut tied=false;
    for s in story.split(|c|matches!(c,'.'|'!'|'?')).map(str::trim).filter(|s|!s.is_empty()){
        let sw=words(s).into_iter().map(normalized).collect::<Vec<_>>();
        let score=qw.iter().filter(|w|sw.iter().any(|a|a==*w)).count();
        if score>max{max=score;chosen=Some(s);tied=false;}
        else if score>0 && score==max{tied=true;}
    }
    if max==0 || tied{None}else{chosen}
}
fn extract_from(s:&str,q:&str,k:QuestionKind)->Option<String>{
    let ws=words(s);
    let nws=ws.iter().map(|w|normalized(w)).collect::<Vec<_>>();
    let qws=words(q);
    let nqw=qws.iter().map(|w|normalized(w)).collect::<Vec<_>>();
    match k {
        QuestionKind::Why=>{
            let lower=normalized(s);
            if let Some(idx)=lower.find("потому что"){
                let tail=lower[idx+"потому что".len()..].trim().trim_end_matches('.');
                return formatted(&format!("потому что {tail}"));
            }
            if let Some(idx)=lower.find(", поэтому "){
                let before=lower[..idx].trim();
                return formatted(&format!("потому что {before}"));
            }
            if let Some(rest)=lower.strip_prefix("когда "){
                if let Some((before,_))=rest.split_once(','){
                    return formatted(&format!("потому что {before}"));
                }
            }
            None
        },
        QuestionKind::When=>{
            for (i,w) in nws.iter().enumerate(){
                if matches!(w.as_str(),"утром"|"ночью"|"вечером"|"летом"|"осенью"|"весной"|"зимой"|"вчера"|"сегодня"|"завтра"){
                    return formatted(ws[i]);
                }
                if i+1<nws.len() && ((w=="после" && nws[i+1]=="обеда") ||
                    (w=="в" && matches!(nws[i+1].as_str(),"понедельник"|"вторник"|"среду"|"четверг"|"пятницу"|"субботу"|"воскресенье"))){
                    return formatted(&format!("{} {}",ws[i],ws[i+1]));
                }
            }
            None
        },
        QuestionKind::Where=>{
            // Select a spatial phrase in the sentence justified by shared story/question words.
            // Avoid making up grammatical cases or inflecting nouns.
            for i in 0..nws.len().saturating_sub(1){
                if matches!(nws[i].as_str(),"в"|"на"|"под"|"у"|"возле"|"за") &&
                  !matches!(nws[i+1].as_str(),"семь"|"субботу"|"пятницу"|"вторник"|"понедельник"){
                    return formatted(&format!("{} {}",ws[i],ws[i+1]));
                }
            }
            None
        },
        QuestionKind::What|QuestionKind::Whom=>{
            // Copy an object that follows the SAME verb explicitly mentioned in the question.
            // The common simple form is «Что/Кого NAME VERB ...?».
            let verb=nqw.get(2)?;
            let pos=nws.iter().position(|w|w==verb)?;
            if pos+1>=ws.len(){return None;}
            let mut out=Vec::new();
            for i in (pos+1)..ws.len(){
                if matches!(nws[i].as_str(),"в"|"на"|"у"|"к"|"под"|"возле"|"для"|"после"|"перед"|"из"|"за"|"с"|"со"|"и"|"а"|"но"|"потому"|"чтобы"){break;}
                out.push(ws[i]);
                if out.len()==3 {break;}
            }
            if out.is_empty(){None}else{formatted(&out.join(" "))}
        }
    }
}

/// Uses only the story and question. A refusal to answer is preferable to a fabricated span.
pub fn answer(story:&str,question:&str)->Option<Evidence>{
    if story.is_empty() || question.is_empty() || story.len()>4096 || question.len()>1024 {return None;}
    let k=kind(question)?;
    let s=sentence(story,question)?;
    let a=extract_from(s,question,k)?;
    Some(Evidence{kind:k,answer:a,sentence:format!("{}.",s.trim_end_matches('.'))})
}
#[cfg(test)]
mod tests{
    use super::*;
    #[test]fn object_on_unseen_story(){
        let x=answer("Наташа купила велосипед у соседа. Позже она поехала домой.","Что Наташа купила у соседа?").unwrap();
        assert_eq!(x.answer,"Велосипед.");
        assert!(x.sentence.contains("купила велосипед"));
    }
    #[test]fn location_on_unseen_story(){
        let x=answer("Борис оставил папку на полке. Затем он вышел.","Где Борис оставил папку?").unwrap();
        assert_eq!(x.answer,"На полке.");
    }
    #[test]fn cause_on_unseen_story(){
        let x=answer("Дедушка закрыл дверь, потому что дул холодный ветер.","Почему дедушка закрыл дверь?").unwrap();
        assert_eq!(x.answer,"Потому что дул холодный ветер.");
    }
    #[test]fn time_on_unseen_story(){
        let x=answer("Наташа приехала в субботу. На следующий день она ушла.","Когда Наташа приехала?").unwrap();
        assert_eq!(x.answer,"В субботу.");
    }
    #[test]fn abstention_and_ambiguity(){
        assert_eq!(answer("Кот спит.","Почему трактор шумит?"),None);
        assert_eq!(answer("Анна взяла книгу. Анна взяла ручку.","Что Анна взяла?"),None);
        assert_eq!(answer("Ира ждала автобус.","Сколько людей было в автобусе?"),None);
    }
}
