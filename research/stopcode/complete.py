"""Generate one Python return expression with opt-in live stopping."""
import argparse
import json
from research.e2.design import ORIGINAL, insist, prompt, sha
from research.e2.lab import CLEAN, Worker
from .run import ARMS, BIN, generate


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('spec', help='Instruction for a single return expression')
    parser.add_argument('signature', help='For example, def add(x, y):')
    parser.add_argument('--backend', choices=['cpu','metal'], default='cpu')
    parser.add_argument('--arm', choices=ARMS, default='stop')
    parser.add_argument('--trace', action='store_true')
    args = parser.parse_args()
    insist(sha(CLEAN)==ORIGINAL,'expected original Qwen F16')
    prefix = args.signature.rstrip()+'\n    return'
    worker = Worker(args.backend,model=CLEAN)
    worker.cmd[0] = BIN
    with worker as w:
        answer = generate(w,prompt(args.spec,prefix),args.arm)
    if args.trace:
        print(json.dumps(answer,ensure_ascii=False))
    else:
        print(prefix+answer['text'])


if __name__=='__main__':
    main()
