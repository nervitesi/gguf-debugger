"""Paired semantic evidence for declared examples, never global model promotion."""
from .python_cases import evaluate_python_cases


def compare_python_cases(prefix, before_completion, after_completion, function_name, arguments, examples):
    # Validate the complete input and retain whole-function classifications.
    before = evaluate_python_cases(prefix, before_completion, function_name, arguments, examples)
    after = evaluate_python_cases(prefix, after_completion, function_name, arguments, examples)
    records = []
    for index, example in enumerate(examples):
        pair = []
        for completion in (before_completion, after_completion):
            # Unsupported evaluation of one input must not erase known outcomes
            # on other inputs. The whole-program status remains available above.
            result = evaluate_python_cases(prefix, completion, function_name, arguments, [example])
            state = ('unknown' if result['status'] == 'unsupported' else
                     'pass' if result['passed'] else 'fail')
            pair.append({'state': state, 'evaluation': result})
        a, b = (v['state'] for v in pair)
        transition = ('unknown' if 'unknown' in (a, b) else
                      'regression' if a == 'pass' and b == 'fail' else
                      'improvement' if a == 'fail' and b == 'pass' else
                      'preserved_pass' if a == b == 'pass' else 'still_failing')
        records.append({'index': index, **example, 'before': pair[0], 'after': pair[1], 'transition': transition})
    counts = {key: sum(r['transition'] == key for r in records)
              for key in ('regression', 'improvement', 'preserved_pass', 'still_failing', 'unknown')}
    return {'schema': 1, 'before': before, 'after': after, 'examples': records, 'counts': counts,
            'declared_examples_gate_passed': counts['regression'] == counts['still_failing'] == counts['unknown'] == 0,
            'all_pairs_comparable': counts['unknown'] == 0,
            'known_passing_examples_preserved': all(r['after']['state'] == 'pass' for r in records if r['before']['state'] == 'pass'),
            'scope': 'Only declared extracted-function examples. Unknown is not failure or preservation. '
                     'Invalid Python is an operational failure of the supplied completion, not evidence about a longer generation. '
                     'No global model-promotion, complete-output formatting, native execution or weight changes.'}
