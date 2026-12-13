"""Bounded interpretation of declared pure Python function cases, no exec/eval.

Reports unsupported syntax separately from observable logic/runtime failures.
Only one return expression is supported; no generated call/import/attribute is
executed. Pure abs/min/max are explicit interpreter operations.
"""
import ast
import operator


class Unsupported(ValueError):pass
class Budget(Unsupported):pass

BIN={ast.Add:operator.add,ast.Sub:operator.sub,ast.Mult:operator.mul,ast.FloorDiv:operator.floordiv,
     ast.Mod:operator.mod,ast.BitAnd:operator.and_,ast.BitOr:operator.or_,ast.BitXor:operator.xor,
     ast.LShift:operator.lshift,ast.RShift:operator.rshift}
CMP={ast.Eq:operator.eq,ast.NotEq:operator.ne,ast.Lt:operator.lt,ast.LtE:operator.le,ast.Gt:operator.gt,ast.GtE:operator.ge}
UNARY={ast.USub:operator.neg,ast.UAdd:operator.pos,ast.Not:operator.not_,ast.Invert:operator.invert}
PURE={'abs':abs,'min':min,'max':max,'sorted':sorted,'len':len}


def bounded(value,depth=0,budget=None):
    budget=[0] if budget is None else budget;budget[0]+=1
    if budget[0]>256 or depth>8:raise Budget('Value nesting/items exceed bounded pure evaluator')
    if type(value) in (list,tuple):
        if len(value)>64:raise Budget('Sequence exceeds64 items')
        for item in value:bounded(item,depth+1,budget)
    elif (type(value) not in (int,bool,str) or (type(value) is int and abs(value)>2**48) or
        (type(value) is str and len(value)>4096)):raise Budget('Value exceeds bounded pure evaluator')
    return value


def validate(node,names,depth=0):
    if depth>24:raise Budget('Expression nesting exceeds24')
    def check(n):validate(n,names,depth+1)
    if isinstance(node,ast.Name):pass  # Lookup happens only on the executed branch.
    elif isinstance(node,ast.Constant):bounded(node.value)
    elif isinstance(node,(ast.List,ast.Tuple)):
        if len(node.elts)>64:raise Budget('Sequence literal exceeds64 items')
        for item in node.elts:check(item)
    elif isinstance(node,ast.BinOp) and type(node.op) in BIN:check(node.left);check(node.right)
    elif isinstance(node,ast.UnaryOp) and type(node.op) in UNARY:check(node.operand)
    elif isinstance(node,ast.BoolOp) and isinstance(node.op,(ast.And,ast.Or)):
        for v in node.values:check(v)
    elif isinstance(node,ast.Compare) and all(type(op) in CMP for op in node.ops):
        check(node.left)
        for v in node.comparators:check(v)
    elif isinstance(node,ast.IfExp):check(node.test);check(node.body);check(node.orelse)
    elif isinstance(node,ast.Subscript):
        check(node.value)
        if isinstance(node.slice,ast.Slice):
            for v in (node.slice.lower,node.slice.upper,node.slice.step):
                if v is not None:check(v)
        else:check(node.slice)
    elif isinstance(node,ast.Call) and isinstance(node.func,ast.Name) and node.func.id in PURE and not node.keywords and 0<=len(node.args)<=8:
        for v in node.args:check(v)
    else:raise Unsupported('Unsupported expression: '+type(node).__name__)


def interpret(node,env):
    def v(n):return interpret(n,env)
    if isinstance(node,ast.Name):
        if node.id in env:return bounded(env[node.id])
        if node.id in PURE:raise Unsupported('Callable return values are outside the scalar/sequence contract')
        raise NameError("name '"+node.id+"' is not defined")
    if isinstance(node,ast.Constant):return bounded(node.value)
    if isinstance(node,(ast.List,ast.Tuple)):
        items=[v(item) for item in node.elts]
        return bounded(items if isinstance(node,ast.List) else tuple(items))
    if isinstance(node,ast.BinOp):
        a,b=v(node.left),v(node.right)
        if isinstance(node.op,(ast.LShift,ast.RShift)) and type(b) is int and b>32:raise Budget('Shift exceeds32')
        if isinstance(node.op,ast.Mult):
            for sequence,multiplier in ((a,b),(b,a)):
                if type(sequence) in (str,list,tuple) and type(multiplier) in (int,bool):
                    limit=4096 if type(sequence) is str else 64
                    if len(sequence)*max(multiplier,0)>limit:raise Budget('Sequence product exceeds bound')
        return bounded(BIN[type(node.op)](a,b))
    if isinstance(node,ast.UnaryOp):return bounded(UNARY[type(node.op)](v(node.operand)))
    if isinstance(node,ast.BoolOp):
        for arg in node.values:
            result=v(arg)
            if (isinstance(node.op,ast.And) and not result) or (isinstance(node.op,ast.Or) and result):return result
        return result
    if isinstance(node,ast.Compare):
        a=v(node.left)
        for op,right in zip(node.ops,node.comparators):
            b=v(right)
            if not CMP[type(op)](a,b):return False
            a=b
        return True
    if isinstance(node,ast.IfExp):return v(node.body) if v(node.test) else v(node.orelse)
    if isinstance(node,ast.Call):
        if node.func.id in env:raise TypeError('Argument shadows callable '+node.func.id)
        args=[v(n) for n in node.args]
        if node.func.id=='abs' and len(args)!=1:raise TypeError('abs expects one argument')
        if node.func.id=='len' and (len(args)!=1 or type(args[0]) not in (str,list,tuple)):
            raise TypeError('len expects one bounded sequence')
        if node.func.id=='sorted' and (len(args)!=1 or type(args[0]) not in (list,tuple,str)):
            raise TypeError('sorted expects one bounded sequence')
        if node.func.id in ('sorted','min','max') and len(args)==1 and type(args[0]) in (str,list,tuple) and len(args[0])>64:
            raise Budget('Pure sequence operation exceeds64 items')
        return bounded(PURE[node.func.id](*args))
    if isinstance(node,ast.Subscript):
        obj=v(node.value)
        if type(obj) not in (str,list,tuple):raise Unsupported('Only bounded sequence subscripts supported')
        s=node.slice
        index=slice(v(s.lower) if s.lower else None,v(s.upper) if s.upper else None,v(s.step) if s.step else None) if isinstance(s,ast.Slice) else v(s)
        return bounded(obj[index])
    raise Unsupported('Unvalidated expression')


def evaluate_python_cases(prefix,completion,function_name,arguments,examples):
    if (not isinstance(prefix,str) or not isinstance(completion,str) or len(prefix)+len(completion)>16384 or
        not isinstance(function_name,str) or not isinstance(arguments,list) or not 1<=len(arguments)<=8 or
        any(not isinstance(n,str) or not n.isidentifier() or n.startswith('_') for n in [function_name,*arguments]) or
        len(set(arguments))!=len(arguments) or not isinstance(examples,list) or not 1<=len(examples)<=64):
        raise ValueError('Use bounded function text,1..8 arguments and1..64 examples')
    for example in examples:
        if not isinstance(example,dict) or not isinstance(example.get('arguments'),list) or len(example['arguments'])!=len(arguments) or 'expected' not in example:
            raise ValueError('Examples require matching arguments and an expected value')
        for value in [*example['arguments'],example['expected']]:bounded(value)
    kept=[]
    for i,line in enumerate((prefix+completion).splitlines()):
        if i and line.strip() and not line[0].isspace():break
        kept.append(line)
    code='\n'.join(kept);result={'extracted_code':code,'status':'unsupported','examples':[],
        'examples_passed':0,'examples_total':len(examples),'passed':False,
        'scope':'Extracted single-return function only; no full completion formatting or general Python claim.'}
    try:
        tree=ast.parse(code)
        if len(list(ast.walk(tree)))>256:raise Budget('AST exceeds256 nodes')
        if len(tree.body)!=1 or not isinstance(tree.body[0],ast.FunctionDef):raise Unsupported('Require one function')
        fn=tree.body[0]
        if (fn.name!=function_name or [a.arg for a in fn.args.args]!=arguments or fn.decorator_list or fn.returns or
            fn.args.defaults or fn.args.kwonlyargs or fn.args.posonlyargs or fn.args.vararg or fn.args.kwarg or
            any(a.annotation for a in fn.args.args) or len(fn.body)!=1 or not isinstance(fn.body[0],ast.Return)):
            raise Unsupported('Require declared unannotated arguments and one return expression')
        validate(fn.body[0].value,set(arguments))
    except SyntaxError as exc:return result|{'status':'invalid_python','error':str(exc)}
    except Unsupported as exc:return result|{'status':'unsupported','error':str(exc)}
    for example in examples:
        item=dict(example)
        try:
            actual=interpret(fn.body[0].value,dict(zip(arguments,example['arguments'])))
            item.update(actual=actual,passed=type(actual) is type(example['expected']) and actual==example['expected'])
        except Unsupported as exc:return result|{'status':'unsupported','error':str(exc)}
        except (NameError,ValueError,TypeError,ZeroDivisionError,IndexError,OverflowError) as exc:item.update(passed=False,runtime_error=type(exc).__name__+': '+str(exc))
        result['examples'].append(item)
    result['examples_passed']=sum(e['passed'] for e in result['examples']);result['passed']=result['examples_passed']==len(examples)
    result['status']='pass' if result['passed'] else 'logic_failure'
    return result
