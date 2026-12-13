import unittest
from experiments.audit_bounded_swiglu_outcomes import independent_quality,report_equal
from gguf_debugger.python_cases import evaluate_python_cases


class PairedOutcomeAuditTests(unittest.TestCase):
    def test_wrong_return_type_is_not_repaired_by_json_report_comparison(self):
        task={'name':'f','arguments':['x'],'prefix':'def f(x):\n    return','examples':[{'arguments':[0],'expected':False}],'stress_examples':[]}
        ev=evaluate_python_cases(task['prefix'],' 0','f',['x'],task['examples'])
        q=independent_quality({'evaluation':ev,'completion':' 0','stop_reason':'eog'},task,task['prefix'])
        self.assertEqual(q['flags'],['fail']);self.assertFalse(q['functional_and_EOG'])
        self.assertFalse(report_equal({'passed':True},{'passed':False}))

    def test_audit_rejects_code_not_observed_in_native_text(self):
        task={'name':'f','arguments':['x'],'prefix':'def f(x):\n    return','examples':[{'arguments':[0],'expected':0}],'stress_examples':[]}
        ev=evaluate_python_cases(task['prefix'],' x','f',['x'],task['examples'])
        with self.assertRaises(AssertionError):independent_quality({'evaluation':ev,'completion':' 7','stop_reason':'eog'},task,task['prefix'])
