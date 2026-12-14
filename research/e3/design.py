"""Frozen integer comparison pilot and disjoint extraction partitions."""
import json
from pathlib import Path

def task(a,b,i,split,mapping=0,style=0):
    labels=('A','B') if mapping==0 else ('B','A')
    instruction=(f'Compare the integers {a} and {b}. ' if style==0 else f'The first integer is {a}; the second is {b}. ')
    instruction+=f'Reply {labels[0]} if the first is greater than or equal to the second. Otherwise reply {labels[1]}. Output only one letter.'
    prompt='<|im_start|>system\nFollow the instruction and reply with one letter.<|im_end|>\n<|im_start|>user\n'+instruction+'<|im_end|>\n<|im_start|>assistant\n'
    return dict(id=f'{split}-{i:03}',a=a,b=b,mapping=mapping,style=style,prompt=prompt,answer=labels[0] if a>=b else labels[1])

def pilot():
    pairs=[(2,7),(7,2),(-2,3),(3,-2),(-8,-3),(-3,-8),(5,5),(12,9),(9,12),(101,99),(99,101),(0,0)]
    return [task(a,b,i*4+j*2+k,'pilot',j,k) for i,(a,b) in enumerate(pairs) for j in (0,1) for k in (0,1)]

def partition(split):
    rows=[(a,b) for a in range(10) for b in range(10) if ((a*7+b*3)%10<6 if split=='fit' else (6<=(a*7+b*3)%10<8 if split=='dev' else (a*7+b*3)%10>=8))]
    return [task(a,b,i,split) for i,(a,b) in enumerate(rows)]
if __name__=='__main__':
    Path(__file__).with_name('tasks.json').write_text(json.dumps(dict(pilot=pilot(),**{s:partition(s) for s in ('fit','dev','test')}),sort_keys=True)+'\n')
