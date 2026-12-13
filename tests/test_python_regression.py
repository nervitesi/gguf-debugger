import asyncio
import os
from pathlib import Path
import sys
import unittest

from gguf_debugger.python_regression import compare_python_cases


class PythonRegressionTests(unittest.TestCase):
    def compare(self, before, after, examples):
        return compare_python_cases('def f(n):\n    return', before, after, 'f', ['n'], examples)

    def test_equal_total_score_does_not_hide_example_loss(self):
        r=self.compare(' n', ' -n', [{'arguments': [1], 'expected': 1}, {'arguments': [2], 'expected': -2}])
        self.assertEqual(r['before']['examples_passed'],r['after']['examples_passed'])
        self.assertEqual(r['counts']['regression'],1)
        self.assertEqual(r['counts']['improvement'],1)
        self.assertFalse(r['declared_examples_gate_passed'])
        self.assertFalse(r['known_passing_examples_preserved'])

    def test_unknown_pair_does_not_erase_other_known_outcomes(self):
        r=self.compare(' sorted(n)', ' n', [{'arguments': ['ab'], 'expected': ['a','b']}, {'arguments': ['a'*65], 'expected': 'a'*65}])
        self.assertEqual(r['counts']['regression'],1)
        self.assertEqual(r['counts']['unknown'],1)
        self.assertFalse(r['all_pairs_comparable'])
        self.assertFalse(r['declared_examples_gate_passed'])

    def test_unsupported_is_neither_a_failure_nor_a_preserved_pass(self):
        r=self.compare(' n.real', ' n', [{'arguments': [1], 'expected': 1}])
        self.assertEqual(r['counts']['unknown'],1)
        self.assertEqual(r['counts']['improvement'],0)
        self.assertFalse(r['declared_examples_gate_passed'])

    def test_invalid_completion_loses_each_known_pass(self):
        r=self.compare(' n', ' (', [{'arguments': [1], 'expected': 1}, {'arguments': [2], 'expected': 2}])
        self.assertEqual(r['counts']['regression'],2)
        self.assertEqual(r['after']['status'],'invalid_python')

    def test_declared_gate_requires_all_examples_correct(self):
        r=self.compare(' 0', ' n', [{'arguments': [0], 'expected': 0}, {'arguments': [1], 'expected': 1}])
        self.assertEqual(r['counts']['preserved_pass'],1)
        self.assertEqual(r['counts']['improvement'],1)
        self.assertTrue(r['declared_examples_gate_passed'])
        self.assertFalse(self.compare(' 0',' 0',[{'arguments': [1], 'expected': 1}])['declared_examples_gate_passed'])
        with self.assertRaises(ValueError):self.compare(' n',' n',[])

    def test_actual_mcp_returns_example_regressions(self):
        from mcp import ClientSession,StdioServerParameters
        from mcp.client.stdio import stdio_client
        async def run():
            root=Path(__file__).resolve().parents[1]
            params=StdioServerParameters(command=sys.executable,args=['-m','gguf_debugger','mcp','--root',str(root),'--work',str(root/'traces/python-regression-tests/research-v1/mcp')],env={**os.environ,'PYTHONDONTWRITEBYTECODE':'1'})
            async with stdio_client(params) as (read,write):
                async with ClientSession(read,write) as session:
                    await session.initialize()
                    r=await session.call_tool('python_compare_cases',{'prefix':'def f(n):\n    return','before_completion':' n','after_completion':' -n','function_name':'f','arguments':['n'],'examples':[{'arguments':[1],'expected':1},{'arguments':[2],'expected':-2}]})
                    self.assertFalse(r.isError,r.content)
                    self.assertEqual(r.structuredContent['counts']['regression'],1)
                    self.assertFalse(r.structuredContent['declared_examples_gate_passed'])
        asyncio.run(run())
