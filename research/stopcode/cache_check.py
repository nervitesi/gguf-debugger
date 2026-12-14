"""Reopen all cached results with model execution disabled."""
from tempfile import TemporaryDirectory
from pathlib import Path
from unittest.mock import patch
from . import run


class ReplayOnly:
    def __init__(self, backend, model):
        self.cmd = [None]
        self.info = run.read(run.HERE/f'known-{backend}-base.json')['device']

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        pass


def verify_cache():
    with patch.object(run,'Worker',ReplayOnly), patch.object(run,'generate',side_effect=AssertionError):
        for backend in ('cpu','metal'):
            run.run(backend)
        with TemporaryDirectory(dir=run.WORK) as tmp, patch.object(run,'WORK',Path(tmp)):
            run.save(Path(tmp)/'cpu/header.json',{'backend':'metal'})
            try:
                run.run('cpu')
            except ValueError as exc:
                if str(exc)!='cache binding':
                    raise
            else:
                raise AssertionError('accepted changed header')


if __name__=='__main__':
    verify_cache()
