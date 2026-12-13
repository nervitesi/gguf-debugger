import math
from pathlib import Path
import struct
import tempfile
import unittest

from gguf_debugger.fp_dense import geometry,coefficient_offset,encode_coefficient,products


class DenseFloatTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.addCleanup(self.tmp.cleanup);self.root=Path(self.tmp.name)

    def matrix(self,dtype,rows):
        size=2 if dtype=='F16' else 4;fmt='e' if size==2 else 'f'
        path=self.root/(dtype+'.bin');path.write_bytes(b'header!!'+struct.pack('<'+str(sum(map(len,rows)))+fmt,*[v for row in rows for v in row]))
        t={'type':dtype,'dimensions':[len(rows[0]),len(rows)],'nbytes':sum(map(len,rows))*size,'file_offset':8}
        return path,t

    def test_f16_f32_products_and_byte_offsets_use_declared_type(self):
        for dtype in ('F16','F32'):
            p,t=self.matrix(dtype,[[.5,-2,3],[4,5,-.25]])
            values,io=products(p,t,[[2,1,-1],[0,0,4]])
            self.assertEqual(values,[[-4.,13.25],[12.,-1.]])
            self.assertEqual(coefficient_offset(t,1,2),8+5*(2 if dtype=='F16' else 4))
            self.assertTrue(io['all_rows_evaluated']);self.assertLessEqual(io['max_read_block_bytes'],65536)

    def test_f16_rounding_is_explicit_and_overflow_rejected(self):
        raw,stored=encode_coefficient(1.0003,'F16');self.assertEqual(len(raw),2);self.assertEqual(stored,1.)
        for value,dtype in [(float('nan'),'F16'),(float('inf'),'F32'),(70000,'F16'),(1e100,'F32'),(True,'F32'),(1,'Q4_0')]:
            with self.assertRaises(ValueError):encode_coefficient(value,dtype)

    def test_noncontiguous_selected_rows_cross_read_blocks(self):
        p,t=self.matrix('F16',[[i,-i] for i in range(150)])
        rows=list(range(0,150,2));values,io=products(p,t,[[2,3]],rows=rows)
        self.assertEqual(values,[[-i for i in rows]]);self.assertEqual(io['raw_bytes_read'],len(rows)*4)
        self.assertFalse(io['all_rows_evaluated'])

    def test_nonfinite_and_truncated_coefficients_rejected(self):
        p,t=self.matrix('F16',[[1,float('nan')]])
        with self.assertRaisesRegex(ValueError,'Nonfinite'):products(p,t,[[1,1]])
        p.write_bytes(p.read_bytes()[:-1])
        with self.assertRaisesRegex(ValueError,'Truncated'):products(p,t,[[1,1]])

    def test_invalid_layout_inputs_selection_and_work_bound_rejected(self):
        p,t=self.matrix('F32',[[1,2],[3,4]])
        for rows in ([1,0],[0,0],[-1],[2],range(1,-1,-1)):
            with self.assertRaises(ValueError):products(p,t,[[1,1]],rows=rows)
        with self.assertRaises(ValueError):products(p,t,[[float('nan'),1]])
        with self.assertRaises(ValueError):geometry(t|{'type':'Q8_0'})
        with self.assertRaises(ValueError):geometry(t|{'nbytes':1})
        with self.assertRaises(ValueError):coefficient_offset(t,True,0)
        large={'type':'F16','dimensions':[8192,2000],'nbytes':8192*2000*2,'file_offset':0}
        with self.assertRaisesRegex(ValueError,'Python work bound'):products(p,large,[[1.]*8192])
