"""New, disjoint requests frozen before inference."""
from research.e2.design import prompt, GUARDS, digest
NAMES={'calibration':['platinum','tungsten','iridium','osmium'], 'development':['rhenium','rhodium'], 'test':['heliodor','andalusite','iolite','kyanite']}
def cases(split):
    out=[]
    for i,name in enumerate(NAMES[split]):
        a,b=f'{name}_left',f'{name}_right'
        for family in ('near','far'):
            for side in (0,1):
                spec=(f'Compare abs({a}) and abs({b}). Return the input with the '+
                      ('smaller' if family=='near' else 'larger')+f' absolute value, preserving that input’s sign. Equal absolute values favor {(a,b)[side]}.')
                fn=f'choose_{name}_{family}'
                prefix=f'def {fn}({a}, {b}):\n    return'
                left=f' {a} if abs({a})'
                op=(' <' if family=='near' else ' >')+('=' if side==0 else '')
                pair=f'{split}-{name}-{family}'
                out.append(dict(id=pair+f'-{side}',pair=pair,split=split,family=family,group=i,
                    side=side,arguments=[a,b],function_name=fn,prefix=prefix,spec=spec,
                    prompt=prompt(spec,prefix),left=left,op=op,ref=left+op+f' abs({b}) else {b}'))
        for j in range(2):
            kind,question,target=GUARDS[(2*i+j)%len(GUARDS)]
            fn=f'control_{name}_{j}'
            prefix=f'def {fn}({a}, {b}):\n    return'
            spec=question.format(a=a,b=b)
            out.append(dict(id=f'{split}-{name}-guard-{j}',split=split,family='guard',group=i,
                kind=kind,arguments=[a,b],function_name=fn,prefix=prefix,spec=spec,
                prompt=prompt(spec,prefix),ref=' '+target.format(a=a,b=b)))
    return out
