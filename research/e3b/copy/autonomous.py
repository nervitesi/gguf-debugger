"""Standalone copy reconstruction using only frozen matrices and Python."""
import json,sys
from pathlib import Path

def predict(model,letter):
 if not isinstance(letter,str) or len(letter)!=1 or not 'A'<=letter<='Z':raise ValueError('A..Z required')
 s=model['shared'];x=[v-m for v,m in zip(s['inputs'][ord(letter)-65],s['input_mean'])]
 c=[sum(u*v for u,v in zip(row,x)) for row in s['basis']]
 h=[mean+sum(c[k]*model['weights'][k][j] for k in range(12)) for j,mean in enumerate(s['output_mean'])]
 scores=[sum(u*v for u,v in zip(row,h)) for row in s['head']]
 return chr(65+max(range(26),key=lambda j:scores[j])),h
if __name__=='__main__':
 model=json.loads(Path(sys.argv[1]).read_text())
 for line in sys.stdin:
  answer,h=predict(model,json.loads(line));print(json.dumps(dict(letter=answer)),flush=True)
