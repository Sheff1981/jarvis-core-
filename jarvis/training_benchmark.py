"""Synthetic generalization benchmark; not a natural-language intelligence test."""
import json
import math
from .training_language import LanguageModel

TRAIN=((0,1,2,3),(1,2,3,0),(2,3,0,1),(3,0,1,2))
TEST=((0,1,2,3,0,1),(1,2,3,0,1,2),(2,3,0,1,2,3),(3,0,1,2,3,0))

def evaluate(model):
    # Only score positions beyond the training context.
    losses=[]
    correct=total=0
    for seq in TEST:
        for i in range(4,len(seq)):
            prefix=seq[:i]
            row=model.logits(prefix).values()[-1]
            peak=max(row)
            losses.append(peak+math.log(sum(math.exp(v-peak) for v in row))-row[seq[i]])
            correct+=model.next_token(prefix)==seq[i]
            total+=1
    return {"loss":sum(losses)/total,"accuracy":correct/total,"targets":total}

def run():
    assert not set(TRAIN)&set(TEST)
    results=[]
    for seed in (42,43,44):
        model=LanguageModel(vocab=4,d=4,context=8,layers=1,seed=seed)
        before=evaluate(model)
        for step in range(160):
            model.train_step(TRAIN[step%len(TRAIN)])
        after=evaluate(model)
        results.append({"seed":seed,"before":before,"after":after})
    return {"task":"cyclic continuation at unseen positions","uniform_baseline":{"accuracy":0.25,"loss":math.log(4)},"rule_baseline_accuracy":1.0,"runs":results,"accepted":all(r["after"]["accuracy"]>=0.75 and r["after"]["loss"]<math.log(4) for r in results)}

if __name__=="__main__":
    print(json.dumps(run(),sort_keys=True,allow_nan=False))
