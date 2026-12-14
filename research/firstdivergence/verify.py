"""Verify the portable diagnosis without loading a model."""
from .audit import HERE,read,sha,insist,run

def verify():
    for name,expected in read(HERE/'manifest.json').items():insist(sha(HERE/name)==expected,'changed published file '+name)
    for name,expected in read(HERE/'environment.json')['dependencies'].items():insist(sha(HERE.parents[1]/name)==expected,'changed dependency '+name)
    recorded=read(HERE/'audit.json');recorded.pop('logits')
    insist(run()==recorded,'audit differs')
    print('Recorded grades, common prefixes, first divergences and hashes verified')
    return True
if __name__=='__main__':verify()
