from unittest.mock import patch
from tempfile import TemporaryDirectory
from pathlib import Path
from . import run
from .run import read,save,HERE
class Disabled:
 def __init__(self,backend):
  report=read(HERE/f'pilot-{backend}.json');self.info=report['device'];self.ids=report['rows'][0]['ids']
 def __enter__(self):return self
 def __exit__(self,*args):pass
 def tokens(self,text):return [self.ids[('A','B').index(text)]]
 def free(self,*a,**kw):raise AssertionError('unexpected inference')
 def send(self,*a,**kw):raise AssertionError('unexpected replay')
if __name__=='__main__':
 with patch.object(run,'worker',Disabled):
  for b in ('cpu','metal'):
   for s in ('pilot','fit','dev','test'):run.run(s,b)
  with TemporaryDirectory(dir=run.WORK) as d,patch.object(run,'WORK',Path(d)):
   save(Path(d)/'pilot/cpu/header.json',{})
   try:run.run('pilot','cpu')
   except ValueError as e:assert str(e)=='cache header'
   else:raise AssertionError('bad cache accepted')
 save(HERE/'cache.json',dict(reports=8,new_inferences=0,altered_header_rejected=True))
