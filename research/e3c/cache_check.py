"""Exercise cache-only routing and tracing with execution disabled."""
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
from . import routing,attention
class Disabled:
 def __init__(self,backend):self.info=routing.read(routing.HERE/f'routing-dev-{backend}.json')['device']
 def __enter__(self):return self
 def __exit__(self,*args):pass
 def free(self,*a,**kw):raise AssertionError('unexpected inference')
 def send(self,*a,**kw):raise AssertionError('unexpected intervention')
if __name__=='__main__':
 with patch.object(routing,'worker',Disabled):
  for backend in ('cpu','metal'):
   for split in ('dev','test'):routing.run(split,backend)
  with TemporaryDirectory(dir=routing.WORK) as d,patch.object(routing,'WORK',Path(d)):
   routing.save(Path(d)/'routing/dev/cpu/header.json',{})
   try:routing.run('dev','cpu')
   except ValueError as e:assert str(e)=='cache header'
   else:raise AssertionError('bad header accepted')
 with patch.object(attention.subprocess,'run',side_effect=AssertionError('unexpected tracer')):
  for backend in ('cpu','metal'):
   for split in ('fit','dev','test'):
    for v in attention.cases(split):
     path=attention.WORK/'attention'/split/backend/(v['id']+'.receipt')
     r=attention.read(path)
     assert r['program']==attention.sha(attention.__file__) and r['protocol']==attention.sha(attention.HERE/'protocol.md') and r['trace']==attention.sha(attention.TRACE)
    attention.collect(split,backend)
 routing.save(routing.HERE/'cache.json',dict(routing_reports=4,attention_reports=6,new_inferences=0,altered_routing_header_rejected=True))
