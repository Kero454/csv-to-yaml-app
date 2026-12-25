import os
import sys
import tempfile
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, 'scripts'))

import update_manager as um  # noqa: E402

GOOD = {'live_mode': True, 'deployed': True, 'pod_healthy': True, 'pkl_verification': {'match': True}}


class FakeWeb:
    """Publishes whatever is in the weights file; fails deployment of one version."""

    def __init__(self, weights, broken=None):
        self.weights, self.broken, self.versions = weights, broken, []

    def call(self, path, payload):
        if path == '/api/publish_to_ric':
            self.versions.append(payload['version'])
            return {'weights': {'sha256': um.sha256(self.weights)}}
        if path == '/api/package_xapp':
            return {'image_built': True}
        return {'deployment': {**GOOD, 'pod_healthy': self.versions[-1] != self.broken}}


class UpdateManagerTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.current = os.path.join(tmp.name, 'model.onnx')
        self.candidate = os.path.join(tmp.name, 'candidate.onnx')
        for path, content in ((self.current, b'old'), (self.candidate, b'new')):
            with open(path, 'wb') as f:
                f.write(content)

    def run_update(self, web, **kwargs):
        timings = {}
        result = um.update(web, 'thesis', 'ker-thesis-lstm', '1.0.0', '1.0.1',
                           self.current, self.candidate, timings, **kwargs)
        with open(self.current, 'rb') as f:
            return result, f.read(), timings

    def test_next_version(self):
        self.assertEqual(um.next_version(['1.0.9', '1.0.10']), '1.0.11')

    def test_successful_update_keeps_the_new_model(self):
        web = FakeWeb(self.current)
        result, content, timings = self.run_update(web)
        self.assertEqual((result['result'], content), ('updated', b'new'))
        self.assertEqual(web.versions, ['1.0.1'])
        self.assertEqual(set(timings), {'publish_s', 'package_s', 'deploy_s'})

    def test_failed_update_restores_and_redeploys_the_old_model(self):
        web = FakeWeb(self.current, broken='1.0.1')
        result, content, _ = self.run_update(web)
        self.assertEqual((result['result'], result['rollback'], content), ('failed', 'ok', b'old'))
        self.assertEqual(web.versions, ['1.0.1', '1.0.0'])

    def test_simulated_failure_deploys_then_rolls_back(self):
        web = FakeWeb(self.current)
        result, content, _ = self.run_update(web, simulate_failure=True)
        self.assertEqual((result['result'], result['rollback'], content), ('failed', 'ok', b'old'))
        self.assertIn('simulated', result['error'])
        self.assertEqual(web.versions, ['1.0.1', '1.0.0'])

    def test_outages_run_from_last_to_next_answer(self):
        samples = [(0, True), (1, False), (4, False), (5, True), (6, True), (7, False), (9, True)]
        self.assertEqual(um.outages(samples), [5, 3])
        self.assertEqual(um.outages([(0, True), (1, False)]), [])
        self.assertEqual(um.outages([(0, False), (1, True)]), [])

    def test_monitor_waits_until_the_xapp_answers_again(self):
        answers = iter([True, False, False, False])
        monitor = um.DowntimeMonitor(lambda: next(answers, True), interval=0.01)
        monitor.start()
        result = monitor.finish(timeout=5)
        self.assertTrue(result['reachable_before'] and result['recovered'])
        self.assertEqual(len(result['outages_s']), 1)

    def test_step7_success_flag_is_not_trusted(self):
        um.check_deployment(GOOD)
        for bad in ({'deployed': False}, {'live_mode': False}, {'pod_healthy': False},
                    {'pkl_verification': {'match': False}}, {'pkl_verification': None}):
            with self.assertRaises(RuntimeError):
                um.check_deployment({**GOOD, **bad})


if __name__ == '__main__':
    unittest.main()
