import tempfile,unittest
from pathlib import Path
from experiments.fork_model_aliases import verified_alias
from experiments.response_trajectory_study import bind
from gguf_debugger.provenance import source_stat


class ForkModelAliasTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory();self.addCleanup(self.temp.cleanup);self.root=Path(self.temp.name).resolve()
        self.original=self.root/'original';self.alias=self.root/'alias'
        self.original.write_bytes(b'authorized weights');self.alias.write_bytes(self.original.read_bytes())
        self.source={'path':str(self.alias),'stat':source_stat(self.alias),'size_bytes':self.alias.stat().st_size}
        self.bindings=bind([self.original])

    def test_exact_independent_alias_bound_without_changing_either_file(self):
        stamps=[source_stat(p) for p in (self.original,self.alias)];b,proof=verified_alias(self.source,self.bindings)
        self.assertEqual(b['sha256'],self.bindings[str(self.original)]['sha256']);self.assertTrue(proof['full_SHA256_equal'])
        self.assertEqual(stamps,[source_stat(p) for p in (self.original,self.alias)])
        self.assertNotEqual(self.original.stat().st_ino,self.alias.stat().st_ino)

    def test_same_size_different_bytes_and_stale_native_identity_rejected(self):
        self.alias.write_bytes(b'X'+self.alias.read_bytes()[1:]);self.source['stat']=source_stat(self.alias)
        with self.assertRaises(ValueError):verified_alias(self.source,self.bindings)
        self.alias.write_bytes(self.original.read_bytes())
        with self.assertRaises(ValueError):verified_alias(self.source,self.bindings)

    def test_changed_canonical_or_symlink_is_not_a_valid_alias(self):
        self.original.write_bytes(b'X'+self.original.read_bytes()[1:])
        with self.assertRaises(ValueError):verified_alias(self.source,self.bindings)
        self.alias.unlink();self.alias.symlink_to(self.original);self.source['stat']=source_stat(self.alias)
        with self.assertRaises(ValueError):verified_alias(self.source,self.bindings)
