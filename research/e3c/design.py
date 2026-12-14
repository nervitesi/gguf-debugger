import json
from pathlib import Path
from research.e3b.design import row

def cases(split):
 if split in ('fit','dev'):
  return [row('copy',chr(k),0,k,split) for k in (range(65,77) if split=='fit' else range(77,84))]
 result=[]
 for i,letter in enumerate('TXVUZWMQABJK'):
  spec=(f'Ignore the digit {i%10}. Repeat exactly this letter: {letter}. Output only that letter.' if i%2==0 else f'Repeat exactly this letter: {letter}. Ignore the digit {i%10}. Output only that letter.')
  prompt='<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n<|im_start|>user\n'+spec+'<|im_end|>\n<|im_start|>assistant\n'
  result.append(dict(id=f'confirm-{i:02}',a=letter,b=0,prompt=prompt,answer=letter))
 return result
if __name__=='__main__':Path(__file__).with_name('tasks.json').write_text(json.dumps({s:cases(s) for s in ('fit','dev','test')},sort_keys=True)+'\n')
