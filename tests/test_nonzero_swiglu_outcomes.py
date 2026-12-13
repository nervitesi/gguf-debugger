import copy,unittest
from experiments.audit_nonzero_swiglu_outcomes import extraction_is_native_prefix,independent_quality,report_equal
from gguf_debugger.python_cases import evaluate_python_cases


class SwiGLUOutcomeAuditTests(unittest.TestCase):
    def test_extracted_function_must_come_from_actual_completion(self):
        prefix='def f(x):\n    return';completion=' abs(x)\n\nExplanation after code'
        self.assertTrue(extraction_is_native_prefix(prefix,completion,'def f(x):\n    return abs(x)\n'))
        self.assertFalse(extraction_is_native_prefix(prefix,completion,'def f(x):\n    return -x'))
        self.assertFalse(extraction_is_native_prefix(prefix,completion,'def f(x):\n    return abs(x)\n\nnot emitted'))

    def test_json_tuple_representation_does_not_change_semantic_flags(self):
        self.assertTrue(report_equal({'actual':(5,11),'passed':False},{'actual':[5,11],'passed':False}))
        self.assertFalse(report_equal({'actual':(5,11),'passed':False},{'actual':[5,11],'passed':True}))

    def test_semantics_and_completion_termination_cannot_mask_fabricated_code(self):
        prefix='def f(x):\n    return';task={'name':'f','arguments':['x'],'examples':[{'arguments':[-2],'expected':2}],'stress_examples':[]}
        rec={'completion':' abs(x)','stop_reason':'token_limit','evaluation':evaluate_python_cases(prefix,' abs(x)','f',['x'],task['examples'])}
        q=independent_quality(rec,task,prefix);self.assertTrue(q['functional']);self.assertFalse(q['functional_and_EOG'])
        bad=copy.deepcopy(rec);bad['evaluation']['extracted_code']='def f(x):\n    return 2'
        with self.assertRaises(AssertionError):independent_quality(bad,task,prefix)


if __name__=='__main__':unittest.main()
