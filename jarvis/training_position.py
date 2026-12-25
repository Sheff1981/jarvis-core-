"""Position ablation; previously observed benchmark is development only."""
import math
import json
from .training_language import LanguageModel
from .training_autograd import Value
from .training_optimizer import AdamW
from .training_benchmark import TRAIN, evaluate

class FixedPositionModel(LanguageModel):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        excluded={id(p) for row in self.positions for p in row}
        d=len(self.positions[0])
        self.positions=[[Value((math.sin if j%2==0 else math.cos)(i/10000**(2*(j//2)/d))) for j in range(d)] for i in range(self.context)]
        self.params=[p for p in self.params if id(p) not in excluded]
        self.optimizer=AdamW(len(self.params),lr=0.01,decay=0)

def run():
    results=[]
    for seed in (42,43,44):
        for cls in (LanguageModel,FixedPositionModel):
            m=cls(vocab=4,d=4,context=8,layers=1,seed=seed)
            before=evaluate(m)
            fixed=[[p.data for p in row] for row in m.positions]
            for step in range(160):
                m.train_step(TRAIN[step%len(TRAIN)])
            if cls is FixedPositionModel:
                assert fixed==[[p.data for p in row] for row in m.positions]
            results.append({"seed":seed,"variant":cls.__name__,"parameters":len(m.params),"before":before,"after":evaluate(m)})
    return {"partition":"development","runs":results,"production_accepted":False}

if __name__=="__main__":
    print(json.dumps(run(),sort_keys=True,allow_nan=False))
