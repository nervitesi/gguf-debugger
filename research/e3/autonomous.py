"""Standalone algebraic surrogate. Standard library only, no Qwen dependency."""
import json
from pathlib import Path

def predict(model,a,b):
    if type(a)!=int or type(b)!=int or not 0<=a<10 or not 0<=b<10:
        raise ValueError('only integer digits 0..9')
    score=model['intercept']+model['weights'][a]+model['weights'][10+b]
    return ('A' if score>=0 else 'B'),score

if __name__=='__main__':
    import sys
    model=json.loads(Path(sys.argv[1]).read_text())
    for line in sys.stdin:
        a,b=json.loads(line)
        label,score=predict(model,a,b)
        print(json.dumps(dict(label=label,margin=score)),flush=True)
    import resource
    print(json.dumps(dict(peak_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)),file=sys.stderr)
