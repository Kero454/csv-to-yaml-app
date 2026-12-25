"""
Regression test: the inline fallback xApp runtime (_generate_xapp_inline) must
register with appmgr using the whole xApp descriptor. appmgr derives an
instance's rxMessages/txMessages from the registered config (top-level 'rmr'
block, else messaging.ports), so a controls-only config leaves them null.
"""
import importlib.util
import json
import os
import re
import shutil
import signal
import sys
import tempfile
import threading
import unittest
from http.server import BaseHTTPRequestHandler, HTTPServer
from unittest import mock

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from app.routes import _generate_xapp_inline  # noqa: E402

APPMGR_RESTFUL = os.path.join(ROOT, 'ric-platform', 'ric-plt-appmgr', 'pkg', 'restful', 'restful.go')


def _allowed_rmr_messages():
    if not os.path.exists(APPMGR_RESTFUL):
        return None
    with open(APPMGR_RESTFUL, encoding='utf-8') as f:
        src = f.read()
    block = src.split('var AllowedRmrMessages = map[string]bool{', 1)[1].split('\n}', 1)[0]
    return set(re.findall(r'"([A-Z0-9_]+)":\s*true', block))


def _appmgr_parse_config(config, allowed):
    """Mirror of appmgr parseConfig(): (rx, tx), or None when the xApp is rejected."""
    v = json.loads(config)
    if 'rmr' in v:
        sources = [v['rmr']]
    else:
        sources = (v.get('messaging') or {}).get('ports') or []
    rx, tx = [], []
    for src in sources:
        for key, out in (('txMessages', tx), ('rxMessages', rx)):
            for msg in src.get(key) or []:
                if allowed is not None and msg not in allowed:
                    return None
                out.append(msg)
    return rx, tx


class _AppmgrStub(BaseHTTPRequestHandler):
    def do_POST(self):
        body = self.rfile.read(int(self.headers.get('Content-Length', 0)))
        self.server.requests.append((self.path, json.loads(body)))
        self.send_response(201)
        self.send_header('Content-Type', 'application/json')
        self.end_headers()
        self.wfile.write(b'{}')

    def log_message(self, format, *args):
        pass


class InlineRuntimeRegistrationTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)
        _generate_xapp_inline(self.tmp, 'smoke-lstm', 'lstm', '1.0.0', '')

        self.appmgr = HTTPServer(('127.0.0.1', 0), _AppmgrStub)
        self.appmgr.requests = []
        threading.Thread(target=self.appmgr.serve_forever, daemon=True).start()
        self.addCleanup(self.appmgr.server_close)
        self.addCleanup(self.appmgr.shutdown)

        env = mock.patch.dict(os.environ, {
            'XAPP_DESCRIPTOR_PATH': self.tmp,
            'APPMGR_URL': 'http://127.0.0.1:%d' % self.appmgr.server_address[1],
            'XAPP_REGISTER': 'true',
            'HEALTH_PORT': '0',
            'POD_IP': '10.0.0.5',
            'HOSTNAME': 'smoke-lstm-pod',
            'NO_PROXY': '127.0.0.1',
        })
        env.start()
        self.addCleanup(env.stop)
        for sig in (signal.SIGTERM, signal.SIGINT):
            self.addCleanup(signal.signal, sig, signal.getsignal(sig))

        spec = importlib.util.spec_from_file_location('xapp_main_inline',
                                                      os.path.join(self.tmp, 'xapp_main.py'))
        self.mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(self.mod)
        self.runner = self.mod.MLModelRunner()
        self.addCleanup(setattr, self.runner, 'running', False)

    def test_registration_config_carries_rmr_messages(self):
        self.runner.register_with_appmgr()
        self.assertTrue(self.runner.registered)
        path, payload = self.appmgr.requests[-1]
        self.assertEqual(path, '/ric/v1/register')
        parsed = _appmgr_parse_config(payload['config'], _allowed_rmr_messages())
        self.assertIsNotNone(parsed, 'appmgr would reject this registration (invalid RMR message type)')
        rx, tx = parsed
        self.assertEqual(rx, ['RIC_HEALTH_CHECK_REQ', 'A1_POLICY_REQ', 'RIC_SUB_RESP', 'RIC_INDICATION'])
        self.assertEqual(tx, ['RIC_HEALTH_CHECK_RESP', 'A1_POLICY_RESP', 'RIC_SUB_REQ', 'TS_QOE_PREDICTION'])


if __name__ == '__main__':
    unittest.main()
