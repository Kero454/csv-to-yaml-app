import importlib.util
import os
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BUILDER = os.environ.get('XAPP_BUILDER') or os.path.normpath(
    os.path.join(ROOT, '..', 'oran-ric', 'nonrtric', 'xapp-builder', 'build_xapp.py'))


@unittest.skipUnless(os.path.exists(BUILDER), 'build_xapp.py not found (set XAPP_BUILDER)')
class ReregistrationTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(tmp.cleanup)
        subprocess.run([sys.executable, BUILDER, '--name', 'smoke-lstm', '--version', '1.0.0',
                        '--type', 'lstm', '--output-dir', tmp.name, '--no-build', '--demo'],
                       check=True, capture_output=True)
        spec = importlib.util.spec_from_file_location('xapp_main_rereg', os.path.join(tmp.name, 'xapp_main.py'))
        cls.mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(cls.mod)

    def check(self, xapps, registered=True):
        runner = object.__new__(self.mod.MLModelRunner)
        runner.registered = registered
        runner.running = True
        runner._http_json = mock.Mock(side_effect=xapps if isinstance(xapps, Exception) else None,
                                      return_value=(200, xapps))
        runner.register_with_appmgr = mock.Mock()
        with mock.patch.dict(os.environ, {'HOSTNAME': 'smoke-lstm'}):
            runner.ensure_registered()
        return runner.register_with_appmgr.call_count

    def test_registers_again_when_missing(self):
        self.assertEqual(self.check(None), 1)
        self.assertEqual(self.check([{'name': 'other', 'instances': [{'name': 'other'}]}]), 1)

    def test_leaves_existing_registration_alone(self):
        self.assertEqual(self.check([{'name': 'smoke-lstm', 'instances': [{'name': 'smoke-lstm'}]}]), 0)

    def test_does_nothing_when_state_is_unknown(self):
        self.assertEqual(self.check(OSError('appmgr down')), 0)
        self.assertEqual(self.check(None, registered=False), 0)


if __name__ == '__main__':
    unittest.main()
