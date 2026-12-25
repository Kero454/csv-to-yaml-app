import importlib.util
import json
import os
import subprocess
import sys
import tempfile
import threading
import unittest
import urllib.request
from collections import deque
from types import SimpleNamespace
from unittest import mock

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BUILDER = os.environ.get('XAPP_BUILDER') or os.path.normpath(
    os.path.join(ROOT, '..', 'oran-ric', 'nonrtric', 'xapp-builder', 'build_xapp.py'))


class FakeSession:
    """Forecasts last value + 1 and last value + 2 from three past values."""

    def get_inputs(self):
        return [SimpleNamespace(name='past', shape=[1, 3])]

    def run(self, _, feeds):
        last = feeds['past'][:, -1:]
        return [np.concatenate([last + 1, last + 2], axis=1)]


@unittest.skipUnless(os.path.exists(BUILDER), 'build_xapp.py not found (set XAPP_BUILDER)')
class InferenceTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(tmp.cleanup)
        subprocess.run([sys.executable, BUILDER, '--name', 'smoke-lstm', '--version', '1.0.0',
                        '--type', 'lstm', '--output-dir', tmp.name, '--no-build', '--demo'],
                       check=True, capture_output=True)
        spec = importlib.util.spec_from_file_location('xapp_main_infer', os.path.join(tmp.name, 'xapp_main.py'))
        cls.mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(cls.mod)

    def runner(self, session=None):
        r = object.__new__(self.mod.MLModelRunner)
        r.model, r.model_type, r.hyperparameters = {}, 'lstm', {}
        r.session, r.past_steps = session, 3 if session else 0
        r.history, r.pending = deque(maxlen=3), []
        r.scores, r.latencies_ms = deque(maxlen=100), deque(maxlen=100)
        r.stats = {'predictions_made': 0, 'errors': 0, 'e2_indications_received': 0}
        r.active_policies, r.sdl, r.rmr = {}, mock.Mock(), mock.Mock()
        return r

    def test_no_trained_model_means_no_prediction(self):
        r = self.runner()
        self.assertEqual(r.predict({'y': [1, 2, 3]})['status'], 'FAIL')
        self.assertEqual(r.observe(1.0)['status'], 'FAIL')
        r.handle_e2_indication('{"indicationMessage": {"y": [1, 2, 3]}}')
        r.rmr.send.assert_not_called()
        self.assertEqual(r.stats['predictions_made'], 0)

    def test_prediction_comes_from_the_model(self):
        r = self.runner(FakeSession())
        self.assertEqual(r.predict({'y': [9, 1, 2, 3]})['prediction']['values'], [4.0, 5.0])
        self.assertEqual(r.predict({'y': [1, 2]})['status'], 'FAIL')
        self.assertEqual(r.predict({'y': [1, 2, float('nan')]})['status'], 'FAIL')
        self.assertEqual(r.stats['predictions_made'], 1)

    def test_live_error_is_measured_against_later_values(self):
        r = self.runner(FakeSession())
        for v in (1.0, 2.0):
            self.assertEqual(r.observe(v)['status'], 'WAITING')
        for v in (3.0, 4.0, 5.0):
            self.assertEqual(r.observe(v)['status'], 'SUCCESS')
        perf = r.get_model_performance()
        self.assertEqual(perf['scored_values'], 3)
        self.assertAlmostEqual(perf['mae'], 0.0)
        self.assertAlmostEqual(perf['mae_repeat_last'], 4 / 3)

    def test_missing_value_resets_history(self):
        r = self.runner(FakeSession())
        for v in (1.0, 2.0, 3.0):
            r.observe(v)
        r.observe(None)
        self.assertEqual(r.observe(50.0)['status'], 'WAITING')
        self.assertEqual(r.get_model_performance()['scored_values'], 0)

    def test_reset_request_starts_a_clean_score_window(self):
        r = self.runner(FakeSession())
        for v in (1.0, 2.0, 3.0, 4.0):
            r.observe(v)
        self.assertGreater(r.get_model_performance()['scored_values'], 0)
        server = self.mod.HTTPServer(('127.0.0.1', 0), self.mod.HealthHandler)
        self.addCleanup(server.server_close)
        server.xapp_ref = r
        thread = threading.Thread(target=server.handle_request)
        thread.start()
        url = f'http://127.0.0.1:{server.server_address[1]}/reset'
        with urllib.request.urlopen(url, data=b'{}', timeout=5) as response:
            self.assertEqual(json.loads(response.read()), {'status': 'RESET'})
        thread.join()
        perf = r.get_model_performance()
        self.assertEqual((perf['scored_values'], perf['latency_ms_mean']), (0, None))
        self.assertEqual(r.observe(5.0)['status'], 'WAITING')


if __name__ == '__main__':
    unittest.main()
