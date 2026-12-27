//! Opt-in full-size forward/backward/AdamW acceptance smoke. Not language training.
use jarvis_native_reference::{
    parameters::{DecoderLayout,DType}, initializer::fill_decoder, tensor::Shape,
    storage::Tensor, training::{FullModelTrainer,AdamWConfig},
    language::ModelConfig,transformer::BlockConfig,
};
#[test]
#[ignore = "135M model requires several GiB of RAM"]
fn native_135m_first_update(){
    let layout=DecoderLayout::PILOT_135M_RU;
    let persistent=3usize*1024*1024*1024;
    let scratch=4usize*1024*1024*1024;
    let registry=layout.registry(DType::F32,u64::MAX).unwrap();
    let mut names=vec!["embedding".to_string()];
    for i in 0..layout.layers{
        for role in ["attention_norm","q","k","v","o","ffn_norm","gate","up","down"]{
            names.push(format!("layers.{i:04}.{role}"));
        }
    }
    names.extend(["final_norm".to_string(),"head".to_string()]);
    let weights=names.into_iter().map(|name|{
        let p=registry.get(&name).unwrap();
        let mut v=vec![0.;p.elements as usize];
        fill_decoder(&registry,&name,42,0,&mut v).unwrap();
        let dims=p.shape.iter().map(|&d|d as usize).collect::<Vec<_>>();
        Tensor::from_f32(Shape::new(&dims).unwrap(),v,persistent).unwrap()
    }).collect();
    let mut trainer=FullModelTrainer::new(
        ModelConfig{block:BlockConfig{heads:12,epsilon:1e-5},max_context:8},weights,
        AdamWConfig{learning_rate:0.00001,beta1:0.9,beta2:0.999,epsilon:1e-8,weight_decay:0.,clip_norm:Some(1.)},persistent
    ).unwrap();
    assert_eq!(trainer.parameter_count(),135285504);
    let ids=[256,65];
    let targets=[Some(65),Some(32767)];
    let before=trainer.evaluate(&ids,&targets,scratch).unwrap();
    let step=trainer.step(&ids,&targets,scratch).unwrap();
    let after=trainer.evaluate(&ids,&targets,scratch).unwrap();
    assert_eq!(trainer.steps(),1);
    assert!(step.gradient_norm.is_finite() && step.gradient_norm>0.);
    assert!(before.loss.is_finite() && after.loss.is_finite() && after.loss<before.loss);
    println!("PASS native 135M update: parameters={} steps={} loss_before={} loss_after={} grad_norm={}",trainer.parameter_count(),trainer.steps(),before.loss,after.loss,step.gradient_norm);
}
