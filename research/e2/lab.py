"""E2 native driver. Each worker loads one frozen model and optionally one adapter."""
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np

from .design import REPO, MODEL, ORIGINAL, BACKENDS, encoded, insist, registered, sha

ROOT = Path(os.environ.get('GGUF_DEBUG_DATA_ROOT', REPO)).resolve()
LAB = ROOT / 'traces/e2'
BASE = Path(os.environ.get('E2_BASE', ROOT/'traces/eos-readout/research-v134/mcp-work/2fdbb3231c9149cd92bf7209aeae9895-f16-output-row.gguf'))
CLEAN = Path(os.environ.get('E2_ORIGINAL', ROOT/'models/python-specialist/v1/qwen-python-base-f16.gguf'))
BIN = Path(os.environ.get('E2_NATIVE', ROOT/'build/bin/gguf-e2'))
W, N, V = 896, 24, 151936


def read(path):
    return json.loads(Path(path).read_bytes())


def save(path, doc):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    raw = encoded(doc) + b'\n'
    # Hard link only after a complete write. Never replace a recorded observation.
    with tempfile.NamedTemporaryFile(dir=path.parent) as tmp:
        tmp.write(raw)
        tmp.flush()
        os.link(tmp.name, path)
    return sha(path)


def preflight(original=False):
    key = registered()
    insist(sys.byteorder == 'little' and sha(BASE) == MODEL, 'V134 input')
    if original:
        insist(sha(CLEAN) == ORIGINAL, 'Original Qwen input')
    LAB.mkdir(parents=True, exist_ok=True)
    return dict(design=key, native_sha256=sha(BIN))


class Worker:
    def __init__(self, backend, mode='plain', model=BASE, adapter=None):
        insist(backend in BACKENDS and mode in ('plain', 'inspect', 'gate'), 'mode')
        self.cmd = [BIN, model, backend, mode] + ([adapter] if adapter else [])
        self.backend = backend
        self.mode = mode

    def __enter__(self):
        LAB.mkdir(parents=True, exist_ok=True)
        self.log = tempfile.NamedTemporaryFile(dir=LAB, suffix='.log', delete=False)
        self.p = subprocess.Popen(self.cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=self.log)
        try:
            self.info = self._line()
            expected = 'CPU' if self.backend == 'cpu' else 'MTL'
            insist(self.info['device'].startswith(expected) and self.info['mode'] == self.mode and
                   self.info['adapter'] == (len(self.cmd)==5 and self.mode != 'gate'), 'device or adapter')
        except BaseException:
            self.__exit__(*sys.exc_info())
            raise
        return self

    def __exit__(self, kind, value, tb):
        self.p.stdin.close()
        self.p.stdout.close()
        try:
            code = self.p.wait(timeout=45)
        except subprocess.TimeoutExpired:
            self.p.kill()
            self.p.wait()
            raise
        finally:
            self.log.close()
        if code and not kind:
            raise RuntimeError(f'E2 worker exit {code}, see {self.log.name}')
        if not kind and not code:
            Path(self.log.name).unlink()

    def _line(self):
        data = self.p.stdout.readline()
        if not data:
            detail = Path(self.log.name).read_text(errors='replace')[-1100:]
            raise RuntimeError(f'{self.log.name}\n{detail}')
        return json.loads(data)

    def send(self, **args):
        self.p.stdin.write(encoded(args) + b'\n')
        self.p.stdin.flush()
        r = self._line()
        n = r.pop('floats')
        insist(0 <= n <= V*64, 'payload size')
        data = np.frombuffer(self.p.stdout.read(4*n), dtype='<f4')
        insist(data.size == n and np.isfinite(data).all(), 'partial or invalid payload')
        return r, data

    def tokens(self, text, special=False):
        return self.send(tokenize=text, special=special)[0]['ids']

    def fork(self, v, capture=False, **kwargs):
        r, arr = self.send(prompt=v['prompt'], replay=v['left'], far=v['family']=='far',
                           capture=-2 if capture else -1, **kwargs)
        insist(len(r['frames'])==len(r['replay'])+1 and not r['eog'], 'replay')
        insist(self.tokens(v['ref'])[:len(r['frames'])] == r['replay']+[r['ids'][v['side']]], 'token alignment')
        if capture:
            arr = arr.reshape(2, 2*N, W)
        return r, arr

    def free(self, prompt):
        r, arr = self.send(prompt=prompt)
        insist(not arr.size and not r['replay'] and 1 <= len(r['frames']) <= 64, 'free sampling')
        return r


def gap(frame):
    return frame['le'] - frame['lt']
