"""Independent polynomial arithmetic reconstruction. Standard library only."""
import json,sys
from pathlib import Path

def features(a,b):return [1,a,b,a*a,a*b,b*b]

def predict(model,a,b):
 if type(a)!=int or type(b)!=int or not 0<=a<=9 or not 0<=b<=9:raise ValueError('integer digits 0..9 required')
 score=sum(w*x for w,x in zip(model['coefficients'],features(a,b)))
 return round(score),score

if __name__=='__main__':
 model=json.loads(Path(sys.argv[1]).read_text())
 for line in sys.stdin:
  a,b=json.loads(line);value,score=predict(model,a,b)
  print(json.dumps(dict(value=value,raw=score)),flush=True)
