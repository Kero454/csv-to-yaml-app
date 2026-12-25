import json
import os
import subprocess
import sys
import tempfile
import unittest
from types import SimpleNamespace
from unittest import mock

from flask import Flask

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from app import routes  # noqa: E402


class LiveMessagesTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        artifacts = os.path.join(tmp.name, 'Users', 'ker', 'test', 'ric_artifacts')
        os.makedirs(artifacts)
        with open(os.path.join(artifacts, 'ker-test-crossformer_publish_state.json'), 'w') as f:
            json.dump({'model_name': 'ker-test-crossformer', 'packaged': True}, f)
        self.app = Flask(__name__)
        self.app.config['UPLOAD_FOLDER'] = tmp.name

    def call(self, experiment, run):
        with self.app.test_request_context('/?experiment_name=' + experiment), \
                mock.patch.object(routes, 'current_user', SimpleNamespace(username='ker')), \
                mock.patch.object(subprocess, 'run', run):
            return self.app.make_response(routes.xapp_live_messages.__wrapped__())

    def test_returns_live_counts_with_minikube_fallback(self):
        metrics = {'rmr_messages': {'rx': {'RIC_INDICATION': 13}, 'tx': {}},
                   'rmr_declared': {'rxMessages': ['A1_POLICY_REQ']},
                   'e2_subscription': {'state': 'subscribed'}}
        run = mock.Mock(side_effect=[FileNotFoundError('kubectl'),
                                     SimpleNamespace(returncode=0, stdout=json.dumps(metrics), stderr='')])
        data = self.call('test', run).get_json()
        self.assertEqual(data['rx'], {'RIC_INDICATION': 13})
        self.assertEqual(data['tx'], {})
        self.assertEqual(data['subscription'], 'subscribed')
        self.assertIn('deploy/ricxapp-ker-test-crossformer', run.call_args[0][0])

    def test_unreachable_xapp_is_an_error_not_zero(self):
        run = mock.Mock(return_value=SimpleNamespace(returncode=1, stdout='', stderr='not found'))
        self.assertEqual(self.call('test', run).status_code, 502)

    def test_unknown_experiment_does_not_run_kubectl(self):
        run = mock.Mock()
        self.assertEqual(self.call('missing', run).status_code, 404)
        run.assert_not_called()


if __name__ == '__main__':
    unittest.main()
