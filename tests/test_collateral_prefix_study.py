import math
import unittest
from experiments.collateral_prefix_study import distribution_metrics


class CollateralMetricsTests(unittest.TestCase):
    def test_identical_and_shifted_logits_have_same_distribution(self):
        result=distribution_metrics([0.,1.,2.],[0.,1.,2.])
        self.assertEqual(result["kl_original_to_candidate"],0)
        self.assertEqual(result["total_variation"],0)
        shifted=distribution_metrics([0.,1.,2.],[10.,11.,12.])
        self.assertAlmostEqual(shifted["kl_original_to_candidate"],0,places=13)
        self.assertAlmostEqual(shifted["total_variation"],0,places=13)
        self.assertEqual(shifted["max_abs"],10)

    def test_known_kl_and_total_variation_and_nonfinite_rejection(self):
        r=distribution_metrics([math.log(.8),math.log(.2)],[math.log(.5),math.log(.5)])
        self.assertAlmostEqual(r["kl_original_to_candidate"],.8*math.log(1.6)+.2*math.log(.4),places=13)
        self.assertAlmostEqual(r["total_variation"],.3,places=13)
        for a,b in (([],[]),([0],[0,1]),([0,float('nan')],[0,1])):
            with self.assertRaises(ValueError):distribution_metrics(a,b)
