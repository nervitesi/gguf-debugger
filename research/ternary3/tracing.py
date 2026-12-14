"""Independent tracing controls using the frozen original E2 native tracer."""
from . import study
from research.ternary import tracing
from .design import cases
if __name__=='__main__':
    tracing.HERE=study.HERE
    tracing.WORK=study.WORK
    tracing.ARMS=study.ARMS
    tracing.cases=lambda split:cases('development')
    tracing.run()
