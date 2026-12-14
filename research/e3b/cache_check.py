from unittest.mock import patch
from tempfile import TemporaryDirectory
from pathlib import Path
from . import run
from .copy import run as copier
class Disabled:
 def __init__(self,backend):
  doc=run.read(run.HERE/f'pilot-{backend}.json');self.info=doc['device'];self.ids=doc['rows'][0]['ids']
 def __enter__(self):return self
 def __exit__(self,*args):pass
 def tokens(self,text):return [self.ids[('A','B').index(text)]]
 def free(self,*a,**kw):raise AssertionError('unexpected inference')
 def send(self,*a,**kw):raise AssertionError('unexpected capture')
if __name__=='__main__':
 with patch.object(run,'worker',Disabled),patch.object(copier,'worker',Disabled):
  for b in ('cpu','metal'):
   for s in ('pilot','fit','dev','test'):run.run(s,b)
   for s in ('dev','test'):copier.run(s,b)
  with TemporaryDirectory(dir=run.WORK) as d,patch.object(run,'WORK',Path(d)):
   run.save(Path(d)/'pilot/cpu/header.json',{})
   try:run.run('pilot','cpu')
   except ValueError as e:assert str(e)=='cache header'
   else:raise AssertionError('invalid cache accepted')
 run.save(run.HERE/'cache.json',dict(reports=12,new_inferences=0,altered_header_rejected=True))
