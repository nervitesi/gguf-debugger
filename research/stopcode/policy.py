"""Opt-in decoder for single-expression Python completions."""
import ast
import re

ARMS = ('base', 'stop', 'operator', 'initial', 'both')


def boundary(text):
    """First newline after a syntactically complete expression, if any."""
    for newline in re.finditer(r'[\r\n]', text):
        try:
            ast.parse(text[:newline.start()].strip(), mode='eval')
        except (SyntaxError, ValueError, RecursionError):
            continue
        return newline.start()
    return None


def decide(arm, prompt, text, piece):
    if arm == 'base':
        return {}
    end = boundary(text + piece)
    if end is not None:
        return {'stop': True, 'cut': end}
    if arm == 'stop':
        return {}
    # Only for the explicit two-input task. No scoring data enter this function.
    match = re.search(
        r'Compare abs\((\w+)\) and abs\((\w+)\)\. Return the input with the '
        r'(smaller|larger) absolute value, preserving that input’s sign\. '
        r'Equal absolute values favor (\w+)\.', prompt)
    if not match:
        return {}
    a, b, order, tie = match.groups()
    if tie not in (a, b) or a == b:
        return {}
    if arm in ('initial', 'both') and not text and piece in (' min', ' max'):
        return {'replace': ' ' + a}
    if arm in ('operator', 'both') and piece in (' <',' <=',' >',' >='):
        for first in (a,b):
            if text == f' {first} if abs({first})':
                target = (' <' if order == 'smaller' else ' >') + ('=' if first == tie else '')
                if piece != target:
                    return {'replace': target}
    return {}
