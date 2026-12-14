"""Check completed retries without running any native inference."""
import tempfile
from pathlib import Path
from unittest.mock import patch
from research.e2.lab import save
from research.ternary3 import sensitivity
from . import run

def check():
    counter={'contexts':0}
    class Disabled:
        def __init__(self,*args,**kwargs):pass
        def __enter__(self):counter['contexts']+=1;return self
        def __exit__(self,*args):pass
        def free(self,*args,**kwargs):raise AssertionError('unexpected inference')
        def send(self,*args,**kwargs):raise AssertionError('unexpected replay')
    with patch.object(run,'Worker',Disabled),patch.object(sensitivity,'Worker',Disabled):
        run.run('cpu');run.run('metal')
        with tempfile.TemporaryDirectory(dir=run.WORK) as tmp:
            path=Path(tmp)/'cpu/header.json';save(path,dict(invalid=True))
            with patch.object(run,'WORK',Path(tmp)):
                try:run.run('cpu')
                except ValueError as e:assert str(e)=='different cached run'
                else:raise AssertionError('corrupt header accepted')
    assert counter['contexts']==4
    save(run.HERE/'cache-checks.json',dict(contexts=4,new_inferences=0,altered_header_rejected=True))
if __name__=='__main__':check()
