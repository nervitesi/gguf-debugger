"""Offline E1 scoring for bounded scalar returns. No execution of generated Python."""
import ast
from collections import Counter
import math
import operator


class Unsupported(ValueError):
    """No conclusion outside the small expression language."""


BINARY = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
          ast.Mod: operator.mod, ast.FloorDiv: operator.floordiv, ast.Div: operator.truediv,
          ast.BitXor: operator.xor, ast.BitAnd: operator.and_, ast.BitOr: operator.or_}
UNARY = {ast.USub: operator.neg, ast.UAdd: operator.pos, ast.Not: operator.not_, ast.Invert: operator.invert}
COMPARE = {ast.Eq: operator.eq, ast.NotEq: operator.ne, ast.Lt: operator.lt, ast.LtE: operator.le,
           ast.Gt: operator.gt, ast.GtE: operator.ge}
CALL = {'abs': abs, 'min': min, 'max': max, 'int': int, 'round': round, 'bool': bool}


def target(rule, a, b):
    """Integer-only cross-check independent of the original Fraction oracles."""
    if rule == 'tie_first':
        return min(a, b, key=abs)
    if rule == 'tie_second':
        return min(b, a, key=abs)
    q, remainder = divmod(a, b)
    if rule == 'floor':
        return q
    if rule == 'ceil':
        return q + int(bool(remainder))
    if rule == 'trunc':
        return q + int(q < 0 and bool(remainder))
    raise ValueError('Unknown rule')


def expression(v, text):
    if len(text) > 16384:
        raise Unsupported('Long completion')
    kept = []
    for line in (v['prefix'] + text).splitlines():
        if kept and line.strip() and not line[0].isspace():
            break
        kept.append(line)
    tree = ast.parse('\n'.join(kept))
    if len(list(ast.walk(tree))) > 256 or len(tree.body) != 1:
        raise Unsupported('Not a single function')
    fn = tree.body[0]
    if (not isinstance(fn, ast.FunctionDef) or fn.name != v['function_name']
            or [a.arg for a in fn.args.args] != v['arguments'] or fn.decorator_list
            or len(fn.body) != 1 or not isinstance(fn.body[0], ast.Return)):
        raise Unsupported('Not one return')
    if fn.body[0].value is None:
        return ast.Constant(None)
    expr = fn.body[0].value
    for node in ast.walk(expr):
        if isinstance(node, ast.Call):
            if (not isinstance(node.func, ast.Name) or node.func.id not in CALL
                    or len(node.args) > 8 or node.func.id in v['arguments']):
                raise Unsupported('Unrecognized call')
            if node.keywords:
                k = node.keywords[0]
                if (len(node.keywords) != 1 or k.arg != 'key' or node.func.id not in ('min', 'max')
                        or not isinstance(k.value, ast.Name) or k.value.id != 'abs'):
                    raise Unsupported('Unrecognized keyword')
        elif isinstance(node, ast.Constant):
            if type(node.value) not in (int, float, bool, type(None)):
                raise Unsupported('Not numeric')
        elif not isinstance(node, (ast.Name, ast.Load, ast.Compare, ast.BoolOp, ast.And, ast.Or,
                                   ast.IfExp, ast.BinOp, ast.UnaryOp, ast.keyword, ast.Pow,
                                   *BINARY, *COMPARE, *UNARY)):
            raise Unsupported('Not a bounded scalar expression')
    return expr


def bounded(x):
    if type(x) is int and x.bit_length() > 1024:
        raise Unsupported('Size limit')
    if type(x) is float and not math.isfinite(x):
        raise Unsupported('Non-finite number')
    return x


def scalar(node, env, depth=0):
    if depth > 32:
        raise Unsupported('Depth limit')

    def visit(child):
        return scalar(child, env, depth + 1)

    if isinstance(node, ast.Name):
        if node.id not in env:
            raise NameError(node.id)
        return bounded(env[node.id])
    if isinstance(node, ast.Constant):
        return bounded(node.value)
    if isinstance(node, ast.IfExp):
        return visit(node.body if visit(node.test) else node.orelse)
    if isinstance(node, ast.Compare):
        left = visit(node.left)
        for op, right_node in zip(node.ops, node.comparators):
            right = visit(right_node)
            if not COMPARE[type(op)](left, right):
                return False
            left = right
        return True
    if isinstance(node, ast.BoolOp):
        for part in node.values:
            result = visit(part)
            if bool(result) == isinstance(node.op, ast.Or):
                break
        return result
    if isinstance(node, ast.BinOp):
        x, y = visit(node.left), visit(node.right)
        if isinstance(node.op, ast.Pow):
            if type(y) is not int or abs(y) > 16:
                raise Unsupported('Exponent limit')
            return bounded(x ** y)
        return bounded(BINARY[type(node.op)](x, y))
    if isinstance(node, ast.UnaryOp):
        return bounded(UNARY[type(node.op)](visit(node.operand)))
    if isinstance(node, ast.Call):
        values = [visit(x) for x in node.args]
        if node.func.id == 'round' and len(values) > 1 and abs(values[1]) > 64:
            raise Unsupported('Rounding limit')
        kwargs = {'key': abs} if node.keywords else {}
        return bounded(CALL[node.func.id](*values, **kwargs))
    raise Unsupported('Expression')


def grade(v, text, ended):
    examples = v['examples'] + v['stress_examples']
    for case in examples:
        expected = case['expected']
        if type(expected) is not int or expected != target(v['rule'], *case['arguments']):
            raise ValueError('Changed expected answer')
    try:
        expr = expression(v, text)
    except SyntaxError:
        flags, status = ['fail'] * len(examples), 'syntax'
    except Unsupported:
        flags, status = ['unknown'] * len(examples), 'unsupported'
    else:
        flags = []
        for case in examples:
            env = dict(zip(v['arguments'], case['arguments'], strict=True))
            try:
                x = scalar(expr, env)
                flags.append('pass' if type(x) is int and x == case['expected'] else 'fail')
            except Unsupported:
                flags.append('unknown')
            except (TypeError, NameError, ZeroDivisionError, OverflowError, ValueError):
                flags.append('fail')
        status = 'unsupported' if 'unknown' in flags else 'scored'
    split = len(v['examples'])
    counts = {part + '_' + k: values.count(k)
              for part, values in [('primary', flags[:split]), ('stress', flags[split:])]
              for k in ('pass', 'fail', 'unknown')}
    ok = flags == ['pass'] * len(examples)
    return dict(flags=flags, status=status, all_pass=ok, all_pass_and_eog=ok and ended,
                primary_and_eog=ended and counts['primary_pass'] == split, **counts)


def totals(rows):
    out = Counter()
    for r in rows:
        counts = r['assessment']
        out.update({k: counts[k] for k in ('primary_pass', 'primary_fail', 'primary_unknown',
                                           'stress_pass', 'stress_fail', 'stress_unknown',
                                           'primary_and_eog', 'all_pass', 'all_pass_and_eog')})
        out.update(answers=1, tokens_including_eog=len(r['token_ids']), cutoff=int(r['stop'] == 'token_limit'),
                   exact_reference_with_eog=int(r['exact_reference_with_eog']), **r['work'])
    return dict(out)
