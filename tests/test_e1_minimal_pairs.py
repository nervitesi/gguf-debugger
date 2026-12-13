"""E1 tests: authored variants and the pre-registered decision rule on synthetic worlds.

No model, tokenizer or trace is used here.
"""
import os
from pathlib import Path
import unittest

import numpy as np

from experiments import e1_analysis as A
from experiments import e1_minimal_pairs as P


class VariantTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.variants, cls.folds = P.build_variants()

    def test_counts_folds_and_pairs(self):
        self.assertEqual(len(self.variants), 80)
        self.assertEqual(sorted(self.folds['A'] + self.folds['B']), list(range(8)))
        self.assertEqual(len(self.folds['A']), 4)
        pairs = [v for v in self.variants if v['pair_id']]
        self.assertEqual(len(pairs), 64)
        self.assertEqual(sum(1 for v in self.variants if v['rule'] == 'ceil'), 16)

    def test_minimal_pairs_differ_only_in_the_rule_words(self):
        by_id = {v['id']: v for v in self.variants}
        for v in self.variants:
            if v['pair_id']:
                w = by_id[v['pair_id']]
                self.assertEqual(v['prefix'], w['prefix'])
                self.assertEqual(v['half'], w['half'])
                self.assertEqual(v['prompt'].replace(v['spec'], ''), w['prompt'].replace(w['spec'], ''))
                self.assertNotEqual(v['spec'], w['spec'])

    def test_no_historical_names_for_these_rules(self):
        historical = {('n', 'd'), ('top', 'bottom'), ('a', 'b'), ('p', 'q'), ('x', 'y'), ('first', 'second')}
        self.assertFalse({tuple(v['arguments']) for v in self.variants} & historical)

    def test_oracles(self):
        self.assertEqual([P.oracle_div('trunc', a, b) for a, b in ((7, 2), (-7, 2), (7, -2), (-7, -2))], [3, -3, -3, 3])
        self.assertEqual([P.oracle_div('floor', a, b) for a, b in ((7, 2), (-7, 2), (7, -2))], [3, -4, -4])
        self.assertEqual([P.oracle_div('ceil', a, b) for a, b in ((7, 2), (-7, 2), (7, -2))], [4, -3, -3])
        self.assertEqual(P.oracle_tie('tie_first', 5, -5), 5)
        self.assertEqual(P.oracle_tie('tie_second', 5, -5), -5)
        self.assertEqual(P.oracle_tie('tie_first', -3, 4), -3)

    def test_references_pass_oracles_and_pairs_discriminate(self):
        report = P.check_variants(self.variants)
        self.assertEqual(report['references_pass_own_oracle'], 80)
        self.assertEqual(report['pairs_discriminative'], 32)
        self.assertEqual(report['failures'], [])

    def test_in_context_donor_from_other_half(self):
        by_id = {v['id']: v for v in self.variants}
        for v in self.variants:
            donor = by_id[v['in_context_donor']]
            self.assertNotEqual(donor['half'], v['half'])
            self.assertEqual((donor['family'], donor['rule'], donor['phrasing']), (v['family'], v['rule'], v['phrasing']))


def unit(x):
    return x / np.linalg.norm(x)


def synthetic_world(alpha, pair_noise=0.01, seed=0, d=64, V=40, n_names=8):
    """Decision state h = context + s*alpha*r (+ pair noise); base head ignores r and prefers token B by 0.5."""
    rng = np.random.default_rng(seed)
    m = unit(rng.standard_normal(d))
    r = rng.standard_normal(d); r = unit(r - (r @ m) * m)
    e = rng.standard_normal(d); e = unit(e - (e @ m) * m - (e @ r) * r)
    perp = lambda x: x - (x @ r) * r - (x @ e) * e
    W = rng.standard_normal((V, d)) * 0.05
    TA, TB, TE = 5, 6, 1
    W[TA] = 6.0 * m
    W[TB] = 6.5 * m
    W[TE] = 6.0 * e
    halves = {'A': [1, 2, 5, 6], 'B': [0, 3, 4, 7]}
    half_of = {i: h for h, ms in halves.items() for i in ms}
    variants, captures = [], {}
    for idx in range(n_names):
        c = m + 0.2 * perp(rng.standard_normal(d)) / np.sqrt(d)
        for ph in ('P1', 'P2'):
            ctx = c + 0.05 * perp(rng.standard_normal(d)) / np.sqrt(d)
            for rule, role, s, lab in (('first', 'target', 1, TA), ('second', 'control', -1, TB)):
                vid = f'S{idx}{ph}-{rule}'
                other = f'S{idx}{ph}-' + ('second' if rule == 'first' else 'first')
                h0 = ctx + s * alpha * r + pair_noise * rng.standard_normal(d)
                h1 = e + 0.05 * rng.standard_normal(d) / np.sqrt(d)
                variants.append({'id': vid, 'family': 'S', 'rule': rule, 'role': role, 'half': half_of[idx],
                                 'pair_id': other, 'pair_fork_index': 0, 'name_set': idx})
                captures[vid] = (np.vstack([h0, h1]), np.array([lab, TE]))
            vid = f'S{idx}{ph}-ceil'
            variants.append({'id': vid, 'family': 'S', 'rule': 'ceil', 'role': 'test_only_control', 'half': half_of[idx],
                             'pair_id': None, 'pair_fork_index': None})
            captures[vid] = (np.vstack([ctx - alpha * r, e]), np.array([TB, TE]))
    protected = np.vstack([unit(rng.standard_normal(d)) for _ in range(6)])
    return A.Head(W), variants, captures, protected


class DecisionTests(unittest.TestCase):
    def test_mcnemar_exact_values(self):
        self.assertAlmostEqual(A.mcnemar_one_sided(5, 0), 1 / 32)
        self.assertAlmostEqual(A.mcnemar_one_sided(4, 0), 1 / 16)
        self.assertAlmostEqual(A.mcnemar_one_sided(9, 1), 11 / 1024)
        self.assertEqual(A.mcnemar_one_sided(0, 0), 1.0)

    def test_rule_direction_present_gives_rule_evidence(self):
        head, variants, captures, protected = synthetic_world(alpha=0.3)
        report = A.run_analysis(head, variants, captures, protected)
        v = report['verdict']
        self.assertEqual(v['verdict'], 'rule_evidence', v)
        self.assertEqual(v['base_consistent'], 0)
        self.assertGreaterEqual(v['mcnemar_b'], 5)
        self.assertEqual(report['ceil_controls_broken']['edit_TC'], 0)

    def test_target_only_edit_breaks_controls(self):
        head, variants, captures, protected = synthetic_world(alpha=0.3)
        report = A.run_analysis(head, variants, captures, protected)
        self.assertGreater(report['verdict']['edit_T_break_rate'], 0.5)

    def test_no_rule_direction_and_tiny_pair_noise_is_infeasible(self):
        head, variants, captures, protected = synthetic_world(alpha=0.0, pair_noise=0.01)
        report = A.run_analysis(head, variants, captures, protected)
        self.assertEqual(report['verdict']['verdict'], 'infeasible_contrast_fit')

    def test_no_rule_direction_with_separable_noise_breaks_controls(self):
        head, variants, captures, protected = synthetic_world(alpha=0.0, pair_noise=0.3)
        report = A.run_analysis(head, variants, captures, protected)
        self.assertTrue(report['fits']['edit_TC_on_A']['accepted'] and report['fits']['edit_TC_on_B']['accepted'])
        self.assertEqual(report['verdict']['verdict'], 'control_regression', report['verdict'])

    def test_placebo_is_invisible_on_constraints_and_norm_matched(self):
        head, variants, captures, protected = synthetic_world(alpha=0.3)
        train = [v for v in variants if v['half'] == 'A' and v['rule'] != 'ceil']
        H = np.vstack([captures[v['id']][0] for v in train])
        lab = np.concatenate([captures[v['id']][1] for v in train])
        fit = A.fit_arm(head, H, lab, protected)
        self.assertTrue(fit['accepted'])
        for seed in A.PLACEBO_SEEDS:
            d = A.placebo(fit, seed)
            self.assertLess(np.max(np.abs(fit['Hc'] @ d)), 1e-9)
            np.testing.assert_allclose(np.linalg.norm(d, axis=0), fit['row_norms'], rtol=1e-9, atol=1e-12)

    def test_evaluate_path_margin_uses_second_best_unselected(self):
        W = np.eye(4) * np.array([[3.0], [2.0], [1.0], [0.0]])
        head = A.Head(W)
        H = np.array([[1.0, 1.0, 1.0, 1.0]])
        scan = head.scan(H, keep_rows=[0, 1, 2, 3])
        out = A.evaluate_path(scan, H, [0])
        self.assertTrue(out[0]['correct'])
        self.assertAlmostEqual(out[0]['margin'], 1.0)


DATA_ROOT = Path(os.environ.get('GGUF_DEBUG_DATA_ROOT', Path(__file__).resolve().parents[1]))
V150 = DATA_ROOT / 'traces/multiprompt-source/research-v150-source'


class CaptureRuleTests(unittest.TestCase):
    def test_capture_flags_match_v150_capture(self):
        from experiments import e1_capture as C
        cmd = C.capture_cmd('BIN', 'MODEL', 'PROMPT', [320, 8], 'OUT')
        self.assertEqual(cmd[:2], ['BIN', '--model'])
        self.assertEqual(cmd[cmd.index('--n-predict') + 1], '0')
        self.assertEqual(cmd[cmd.index('--gpu-layers') + 1], '0')
        self.assertEqual(cmd[cmd.index('--filter') + 1], 'result_norm')
        self.assertEqual([cmd[i + 1] for i, x in enumerate(cmd) if x == '--replay-token'], ['320', '8'])
        self.assertEqual(cmd[-1], '--save-tensor-data')

    @unittest.skipUnless((V150 / 'trunc-CPU-ON.jsonl').exists(), 'V150 traces not available')
    def test_frame_state_rule_reproduces_v150_rows(self):
        from experiments import e1_capture as C
        head, H = C.frame_states(V150 / 'trunc-CPU-ON.jsonl')
        with np.load(V150 / 'inputs.npz') as z:
            ref = z['result_norm'][335:364]
        self.assertEqual(H.shape, (29, 896))
        self.assertEqual(H.astype('<f4').tobytes(), ref.astype('<f4').tobytes())


if __name__ == '__main__':
    unittest.main()
