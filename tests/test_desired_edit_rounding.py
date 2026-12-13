from copy import deepcopy
import math
import unittest
from experiments.desired_edit_rounding import physical_equivalence


class DesiredEditRoundingTests(unittest.TestCase):
    def test_small_ULP_roundoff_requires_and_proves_every_stored_cell_unchanged(self):
        old=1.;current=math.nextafter(math.nextafter(old,0.),0.);factors=[{'target':2651,'boost':current,'direction':[.5,1.],'solution':[.25,.125]},{'target':366,'boost':3.,'direction':[1.,.25],'solution':[.5,.75]}];original=deepcopy(factors)
        cells,restored,proof=physical_equivalence([[.1,.2],[.3,.4]],[0,1],factors,2651,old)
        self.assertEqual(proof['ULP_distance'],2);self.assertEqual(proof['F32_bit_differences'],0);self.assertEqual(proof['selected_cells_compared'],4);self.assertEqual(factors,original);self.assertEqual(next(f for f in restored if f['target']==2651)['boost'],old)

    def test_one_ULP_at_a_F32_rounding_tie_is_rejected(self):
        factors=[{'target':2651,'boost':1.,'direction':[1.],'solution':[1.+2**-24]}]
        with self.assertRaisesRegex(ValueError,'changes1 stored'):physical_equivalence([[0.]],[0],factors,2651,math.nextafter(1.,math.inf))

    def test_larger_constant_drift_refused_even_if_it_might_round_away(self):
        different=1.
        for _ in range(5):different=math.nextafter(different,math.inf)
        with self.assertRaisesRegex(ValueError,'more than4ULP'):physical_equivalence([[0.]],[0],[{'target':2651,'boost':1.,'direction':[1.],'solution':[.1]}],2651,different)
