"""Exercise cache-only retries with all native calls disabled."""
import tempfile
from pathlib import Path
from unittest.mock import patch
from research.e2.lab import save,read,CLEAN
from . import study

def run():
    counter={'samples':0,'workers':0}
    class Cached:
        def __init__(self,backend,model):
            arm='original' if model==CLEAN else model.stem
            self.info=read(study.HERE/f'development-{backend}-{arm}.json')['device']
        def __enter__(self):counter['workers']+=1;return self
        def __exit__(self,*args):pass
        def free(self,*args,**kwargs):raise AssertionError('unexpected inference')
        def fork(self,*args,**kwargs):raise AssertionError('unexpected replay')
    def forbidden(*args,**kwargs):
        counter['samples']+=1
        raise AssertionError('unexpected sampling')
    with patch.object(study,'Worker',Cached),patch.object(study,'sample',forbidden):
        study.run('cpu');study.run('metal')
        with tempfile.TemporaryDirectory(dir=study.WORK) as tmp:
            path=Path(tmp)/'development/cpu/original/header.json'
            save(path,dict(invalid=True))
            with patch.object(study,'WORK',Path(tmp)):
                try:study.run('cpu')
                except ValueError as e:
                    assert str(e)=='cache header mismatch'
                else:raise AssertionError('corrupt cache accepted')
    assert counter==dict(samples=0,workers=28)
    save(study.HERE/'cache-checks.json',dict(**counter,corrupt_header_rejected=True,unchanged_reports=True))
if __name__=='__main__':run()
