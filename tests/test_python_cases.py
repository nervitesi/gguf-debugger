import asyncio
import os
from pathlib import Path
import sys
import unittest

from gguf_debugger.python_cases import evaluate_python_cases
from experiments.python_edge_study import TASKS,expected


class PythonCaseTests(unittest.TestCase):
    def case(self,expr,values,expected_,arguments=None):
        arguments=arguments or ['n'];prefix='def f('+', '.join(arguments)+'):\n    return'
        return evaluate_python_cases(prefix,' '+expr,'f',arguments,[{'arguments':values,'expected':expected_}])

    def test_all_frozen_reference_functions_pass_declared_edge_cases(self):
        for task in TASKS:
            prefix='def '+task['name']+'('+', '.join(task['arguments'])+'):\n    return'
            examples=[{'arguments':v,'expected':expected(task,v)} for v in task['inputs']]
            r=evaluate_python_cases(prefix,task['reference'],task['name'],task['arguments'],examples)
            self.assertEqual(r['status'],'pass',r)

    def test_short_circuit_matches_python_for_boolean_and_chained_comparison(self):
        for expr,want in [('False and (1 // 0)',False),('True or (1 // 0)',True),('1 < 0 < (1 // 0)',False),
                          ('1 if n else 2',2),('n or 7',7)]:
            self.assertEqual(self.case(expr,[0],want)['status'],'pass')

    def test_wrong_result_and_model_runtime_error_are_logic_failures(self):
        r=self.case('(a + b - 1) // b',[5,-2],-2,['a','b']);self.assertEqual(r['status'],'logic_failure')
        self.assertEqual(r['examples'][0]['actual'],-1)
        r=self.case('n >> (8 - shift)',[129,9],3,['n','shift']);self.assertEqual(r['status'],'logic_failure')
        self.assertIn('negative shift',r['examples'][0]['runtime_error'])
        self.assertEqual(self.case('1',[0],True)['status'],'logic_failure')
        self.assertEqual(self.case('abs(n)',[3,-2],2,['abs','n'])['status'],'logic_failure')

    def test_unsupported_and_invalid_source_are_separate_from_logic(self):
        for expr in ('__import__("os").getcwd()','n.real','[x for x in (1,2)]','False and open("x")'):
            self.assertEqual(self.case(expr,[0],0)['status'],'unsupported')
        self.assertEqual(self.case('(',[0],0)['status'],'invalid_python')
        self.assertEqual(self.case('n << 100000',[1],0)['status'],'unsupported')

    def test_slices_pure_calls_and_extraction_boundary(self):
        self.assertEqual(self.case('n[::-1]',['abc'],'cba')['status'],'pass')
        self.assertEqual(self.case('min(a, b) + max(a, b)',[3,7],10,['a','b'])['status'],'pass')
        self.assertEqual(self.case('abs(n)\n\nimport os',[-3],3)['status'],'pass')

    def test_input_and_result_budgets_rejected(self):
        with self.assertRaises(ValueError):evaluate_python_cases('x'*16385,'','f',['n'],[{'arguments':[0],'expected':0}])
        with self.assertRaises(ValueError):evaluate_python_cases('def f(n):\n    return',' n','f',['n'],[{'arguments':[],'expected':0}])
        self.assertEqual(self.case('n * 10000',['ab'],'')['status'],'unsupported')

    def test_undefined_names_are_runtime_failures_only_on_live_branches(self):
        r=self.case('missing + n',[2],3);self.assertEqual(r['status'],'logic_failure')
        self.assertIn('NameError',r['examples'][0]['runtime_error'])
        self.assertEqual(self.case('False and missing',[0],False)['status'],'pass')
        self.assertEqual(self.case('n if n > 0 else missing',[2],2)['status'],'pass')

    def test_bounded_sorted_median_and_sequence_intermediates(self):
        self.assertEqual(self.case('sorted((a, b, c))[1]',[2,2,9],2,['a','b','c'])['status'],'pass')
        self.assertEqual(self.case('max([a, b])',[3,7],7,['a','b'])['status'],'pass')
        self.assertEqual(self.case('sorted([n, 1])',[3],[1,3])['status'],'pass')
        self.assertEqual(self.case('sorted([n], n)',[3],0)['status'],'logic_failure')

    def test_sequence_budgets_apply_before_multiplication(self):
        self.assertEqual(self.case('[n] * 1000000',[1],0)['status'],'unsupported')
        self.assertEqual(self.case('sorted(n)',['a'*65],[])['status'],'unsupported')
        with self.assertRaises(ValueError):
            self.case('n',[[[0]*64 for _ in range(64)]],0)

    def test_actual_mcp_semantic_classification(self):
        from mcp import ClientSession,StdioServerParameters
        from mcp.client.stdio import stdio_client
        async def run():
            root=Path(__file__).resolve().parents[1]
            params=StdioServerParameters(command=sys.executable,args=['-m','gguf_debugger','mcp','--root',str(root),'--work',str(root/'traces/python-edge-tests/research-v1/mcp')],env={**os.environ,'PYTHONDONTWRITEBYTECODE':'1'})
            async with stdio_client(params) as (read,write):
                async with ClientSession(read,write) as session:
                    await session.initialize();r=await session.call_tool('python_evaluate_cases',{'prefix':'def f(a, b):\n    return','completion':' (a+b-1)//b',
                        'function_name':'f','arguments':['a','b'],'examples':[{'arguments':[5,-2],'expected':-2}]})
                    self.assertFalse(r.isError,r.content);self.assertEqual(r.structuredContent['status'],'logic_failure')
        asyncio.run(run())

    def test_len_of_bounded_strings_and_sequences(self):
        for expr,value,want in [('len(n)','abc',3),('len(n)',[],0),('len(n)',[1]*64,64),('len([n, 1, 2])',0,3),('len((n,))',0,1),('len(n)','a'*4096,4096)]:
            self.assertEqual(self.case(expr,[value],want)['status'],'pass')
        self.assertEqual(self.case('sorted([a,b,c])[len([a,b,c]) // 2]',[9,2,5],5,['a','b','c'])['status'],'pass')

    def test_len_does_not_allow_arbitrary_objects_or_wrong_calls(self):
        for expr in ('len(n)','len(n,n)','len()'):
            status=self.case(expr,[2],0)['status']
            self.assertEqual(status,'logic_failure')
        self.assertEqual(self.case('len(n)',[2,1],0,['len','n'])['status'],'logic_failure')
        self.assertEqual(self.case('len(n.real)',[2],0)['status'],'unsupported')
        with self.assertRaises(ValueError):self.case('len(n)',[[1]*65],65)
