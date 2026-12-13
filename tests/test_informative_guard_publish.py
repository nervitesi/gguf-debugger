import tempfile
from pathlib import Path
import unittest
from experiments.publish_informative_guard_model import physical


class InformativeGuardPhysicalIsolationTests(unittest.TestCase):
    def test_every_byte_and_adjacent_cell_boundary(self):
        with tempfile.TemporaryDirectory() as tmp:
            source=Path(tmp)/'source';candidate=Path(tmp)/'candidate';data=bytearray(range(48));source.write_bytes(data)
            down={'file_offset':8,'nbytes':32,'dimensions':[4,2]}
            changed=data.copy();changed[12]^=1;changed[39]^=1;candidate.write_bytes(changed)
            result=physical(source,candidate,down,[1,3]);self.assertEqual(result['all_file_bytes_compared'],48);self.assertEqual(result['changed_physical_bytes'],2)
            for index in (0,8,11,16,19,24,27,32,35,40,47):
                with self.subTest(index=index):
                    bad=data.copy();bad[index]^=1;candidate.write_bytes(bad)
                    with self.assertRaises(AssertionError):physical(source,candidate,down,[1,3])

    def test_length_change_refused(self):
        with tempfile.TemporaryDirectory() as tmp:
            source=Path(tmp)/'source';candidate=Path(tmp)/'candidate';source.write_bytes(b'1234');candidate.write_bytes(b'12345')
            with self.assertRaises(AssertionError):physical(source,candidate,{'file_offset':0,'nbytes':4,'dimensions':[1,1]},[0])
