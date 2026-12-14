"""Capability screening and frozen, disjoint addition/copy partitions."""
from pathlib import Path
import json

def row(kind,a,b,i,split,style=0):
 if kind=='add':
  spec=f'What is {a} + {b}? Reply with only the integer result.' if style==0 else f'Calculate the sum of {a} and {b}. Output just the number.'
  answer=str(a+b)
 elif kind=='negate':
  spec=f'What is the opposite of {a}? Reply with only the integer result.';answer=str(-a)
 elif kind=='copy':
  spec=f'Repeat exactly this letter: {a}. Output only that letter.';answer=str(a)
 else:
  spec=f'The two letters are {a} {b}. Output only the last letter.';answer=str(b)
 prompt='<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n<|im_start|>user\n'+spec+'<|im_end|>\n<|im_start|>assistant\n'
 return dict(id=f'{split}-{kind}-{i:03}',kind=kind,a=a,b=b,prompt=prompt,answer=answer)

def pilot():
 pairs=[(0,0),(1,2),(2,1),(3,4),(4,3),(7,1),(1,7),(8,2),(2,8),(9,9),(5,0),(0,5)]
 return [row(k,a,b,i,'pilot') for k in ('add','negate','copy','last') for i,(a,b) in enumerate(pairs if k=='add' else ([(n,0) for n in (-9,-7,-4,-1,0,1,2,3,5,7,8,9)] if k=='negate' else [(chr(65+i),chr(90-i)) for i in range(12)]))]

def cases(kind,split):
 if kind=='add':
  pairs=[(a,b) for a in range(10) for b in range(10) if (a,b) not in [(r['a'],r['b']) for r in pilot() if r['kind']=='add']]
 elif kind=='negate':pairs=[(a,0) for a in range(-60,61) if a not in {r['a'] for r in pilot() if r['kind']==kind}]
 else:pairs=[(chr(a),chr(b)) for a in range(65,91) for b in range(65,91) if a!=b and (chr(a),chr(b)) not in {(r['a'],r['b']) for r in pilot() if r['kind']==kind}]
 if kind=='copy':pairs=list(dict.fromkeys((a,0) for a,b in pairs if a not in 'ABCDEFGHIJKL'))
 buckets={'fit':[],'dev':[],'test':[]}
 for i,(a,b) in enumerate(pairs):
  splitkey=('fit','fit','dev','test')[i%4]
  buckets[splitkey].append(row(kind,a,b,i,splitkey,i%2))
 return buckets[split]

if __name__=='__main__':
 Path(__file__).with_name('tasks.json').write_text(json.dumps(dict(pilot=pilot(),partitions={k:{s:cases(k,s) for s in ('fit','dev','test')} for k in ('add','negate','copy','last')}),sort_keys=True)+'\n')
