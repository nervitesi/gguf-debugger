"""An online policy with no reference text, class, paired prompt or target tokens."""
from math import fsum, isfinite
from .design import OPS, insist


def score(x, coef, bias):
    insist(len(x)==len(coef)==896, 'wrong state length')
    z = fsum(a*b for a,b in zip(x,coef,strict=True)) + bias
    insist(isfinite(z), 'nonfinite score')
    return z


def readout(state, params):
    return (score(state, params['detector'], params['detector_intercept']),
            score(state, params['coefficients'], params['intercept']))


def decide(step, token, detector, rule):
    insist(step>=0 and isfinite(detector) and isfinite(rule), 'invalid observation')
    if step==0 or detector<.5:
        return None
    for inclusive, strict in OPS:
        if token in (inclusive,strict):
            return dict(greedy=token, flip=strict if token==inclusive else inclusive,
                        probe=inclusive if rule>0 else strict if rule<0 else token,
                        opposite=strict if rule>0 else inclusive if rule<0 else token,
                        inclusive=inclusive, strict=strict)
    return None
