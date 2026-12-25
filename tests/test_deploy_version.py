import json
import os
import subprocess
import sys
import tempfile
import unittest
from types import SimpleNamespace
from unittest import mock

import requests
from flask import Flask

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from app import routes  # noqa: E402

NAME = 'ker-thesis-lstm'


class DeployVersionTest(unittest.TestCase):
    def test_step7_deploys_the_published_version_after_the_old_pod_is_gone(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        artifacts = os.path.join(tmp.name, 'Users', 'ker', 'thesis', 'ric_artifacts')
        os.makedirs(artifacts)
        descriptor = os.path.join(artifacts, 'config-file.json')
        schema = os.path.join(artifacts, 'schema.json')
        for path in (descriptor, schema):
            with open(path, 'w') as f:
                json.dump({}, f)
        with open(os.path.join(artifacts, f'{NAME}_publish_state.json'), 'w') as f:
            json.dump({'model_name': NAME, 'version': '1.0.0', 'packaged': True, 'image_built': True,
                       'descriptor_path': descriptor, 'controls_schema_path': schema}, f)
        app = Flask(__name__)
        app.config['UPLOAD_FOLDER'] = tmp.name

        calls = []

        def xappctl(args, **kwargs):
            calls.append(args)
            return {'success': args[0] != 'deploy', 'command': ' '.join(args), 'http_code': 200}

        def run(cmd, **kwargs):
            if '--for=delete' in cmd:
                self.assertIn(f'release={NAME}', cmd)
                calls.append(['wait'])
            return SimpleNamespace(returncode=0, stdout='', stderr='')

        with app.test_request_context('/', method='POST', json={'experiment_name': 'thesis'}), \
                mock.patch.object(routes, 'current_user', SimpleNamespace(username='ker')), \
                mock.patch.object(routes, '_detect_ric_service', return_value={'found': True}), \
                mock.patch.object(routes, '_cluster_reachable_catalog_url', return_value=(None, [])), \
                mock.patch.object(routes, '_xappctl', xappctl), \
                mock.patch.object(requests, 'get', side_effect=requests.ConnectionError), \
                mock.patch.object(subprocess, 'run', run):
            routes.deploy_to_ric.__wrapped__()

        deploy = next(c for c in calls if c[0] == 'deploy')
        self.assertEqual(deploy[deploy.index('--version') + 1], '1.0.0')
        order = [c[0] for c in calls if c[0] in ('undeploy', 'wait', 'deploy')]
        self.assertEqual(order, ['undeploy', 'wait', 'deploy'])


if __name__ == '__main__':
    unittest.main()
