"""
Model update manager: monitor, retrain, decide by policy, package, deploy, log.

Runs on the server next to the web app and uses its Step 5-7 endpoints.
The web app password is read from UPDATE_MANAGER_PASSWORD.
Each decision is appended to <experiment>/ric_artifacts/update_log.jsonl.
"""
import argparse
import hashlib
import json
import os
import random
import re
import shutil
import subprocess
import sys
import threading
import time
from datetime import datetime, timedelta

import requests
from werkzeug.utils import secure_filename

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from app.update_policies import POLICIES, PolicyConfig, UpdateState, should_update  # noqa: E402

TRAIN_IMAGE = os.environ.get('TRAIN_IMAGE', 'dsipts-train:1')
MINIKUBE_PROFILE = os.environ.get('MINIKUBE_PROFILE', 'kero-ric')


def next_version(versions):
    major, minor, patch = max(tuple(int(n) for n in v.split('.')) for v in versions)
    return f'{major}.{minor}.{patch + 1}'


def sha256(path):
    with open(path, 'rb') as f:
        return hashlib.sha256(f.read()).hexdigest()


def read_log(path):
    if not os.path.exists(path):
        return []
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def node_load(seconds=1.0):
    """CPU and memory use of this Linux host in percent."""
    def cpu():
        with open('/proc/stat') as f:
            v = [int(n) for n in f.readline().split()[1:9]]
        return sum(v), v[3] + v[4]
    total0, idle0 = cpu()
    time.sleep(seconds)
    total1, idle1 = cpu()
    with open('/proc/meminfo') as f:
        mem = {k: int(v.split()[0]) for k, v in (line.split(':') for line in f)}
    return (100 * (1 - (idle1 - idle0) / max(total1 - total0, 1)),
            100 * (1 - mem['MemAvailable'] / mem['MemTotal']))


def live_performance(name):
    fetch = ('import urllib.request as u;'
             'print(u.urlopen("http://localhost:8080/metrics", timeout=5).read().decode())')
    error = ''
    for kubectl in (['kubectl'], ['minikube', '-p', MINIKUBE_PROFILE, 'kubectl', '--']):
        try:
            r = subprocess.run(kubectl + ['exec', '-n', 'ricxapp', f'deploy/ricxapp-{name}', '--',
                                          'python3', '-c', fetch],
                               capture_output=True, text=True, timeout=30)
            if r.returncode == 0:
                return json.loads(r.stdout)['model_performance']
            error = r.stderr.strip()[-300:]
        except (OSError, subprocess.SubprocessError) as e:
            error = str(e)
    raise RuntimeError(f'cannot read metrics of {name}: {error}')


def service_reachable(name):
    """True if the xApp answers /health through its Kubernetes service."""
    path = f'/api/v1/namespaces/ricxapp/services/service-ricxapp-{name}-rmr:8080/proxy/health'
    for kubectl in (['kubectl'], ['minikube', '-p', MINIKUBE_PROFILE, 'kubectl', '--']):
        try:
            return subprocess.run(kubectl + ['get', '--raw', path],
                                  capture_output=True, timeout=5).returncode == 0
        except FileNotFoundError:
            continue
        except (OSError, subprocess.SubprocessError):
            return False
    return False


def outages(samples):
    """Seconds from the last answer before each outage to the first answer after it."""
    result, last_ok, down = [], None, False
    for t, ok in samples:
        if ok:
            if down and last_ok is not None:
                result.append(round(t - last_ok, 1))
            last_ok = t
        down = not ok
    return result


class DowntimeMonitor:
    def __init__(self, probe, interval=0.5):
        self.probe, self.interval = probe, interval
        self.samples = []
        self.stopped = threading.Event()
        self.thread = threading.Thread(target=self._run, daemon=True)

    def _sample(self):
        ok = self.probe()
        self.samples.append((time.monotonic(), ok))
        return ok

    def _run(self):
        while not self.stopped.is_set():
            self._sample()
            self.stopped.wait(self.interval)

    def start(self):
        self.reachable_before = self._sample()
        self.thread.start()

    def finish(self, timeout=120):
        """Keep probing until the xApp answers again, then summarise."""
        self.stopped.set()
        self.thread.join()
        deadline = time.monotonic() + timeout
        recovered = self._sample()
        while not recovered and time.monotonic() < deadline:
            time.sleep(self.interval)
            recovered = self._sample()
        return {'reachable_before': self.reachable_before, 'recovered': recovered,
                'outages_s': outages(self.samples), 'probes': len(self.samples)}


def run_in_image(mounts, args):
    cmd = ['docker', 'run', '--rm', '--network', 'none', '--user', f'{os.getuid()}:{os.getgid()}',
           '-e', 'HOME=/tmp', '-e', 'PYTHONPATH=/DSIPTS-P', '-e', 'PYTHONUNBUFFERED=1',
           '-v', f'{ROOT}/scripts:/s:ro']
    for source, target in mounts:
        cmd += ['-v', f'{os.path.abspath(source)}:{target}']
    r = subprocess.run(cmd + ['--entrypoint', 'python', TRAIN_IMAGE] + args,
                       stdout=subprocess.PIPE, text=True)
    if r.returncode:
        raise RuntimeError(f'{args[0]} failed with exit code {r.returncode}')
    return r.stdout


def train(data, out, epochs):
    os.makedirs(out, exist_ok=True)
    run_in_image([(data, f'/data/{os.path.basename(data)}:ro'), (out, '/out')],
                 ['/s/train_forecaster.py', '--data', f'/data/{os.path.basename(data)}',
                  '--out', '/out', '--epochs', str(epochs)])


def evaluate(current, candidate, data):
    out = run_in_image([(current, '/current.onnx:ro'), (candidate, '/candidate.onnx:ro'),
                        (data, '/eval.csv:ro')],
                       ['/s/evaluate_models.py', '--data', '/eval.csv',
                        '/current.onnx', '/candidate.onnx'])
    errors = json.loads(out.strip().splitlines()[-1])
    return errors['/current.onnx'], errors['/candidate.onnx']


class WebApp:
    def __init__(self, url, username, password):
        self.url = url
        self.http = requests.Session()
        page = self.http.get(url + '/auth/login', timeout=10).text
        tag = re.search(r'<input[^>]*name="csrf_token"[^>]*>', page)
        token = re.search(r'value="([^"]+)"', tag.group(0)) if tag else None
        r = self.http.post(url + '/auth/login', timeout=10, allow_redirects=False, data={
            'username': username, 'password': password,
            'csrf_token': token.group(1) if token else ''})
        if r.status_code != 302 or '/auth/login' in r.headers.get('Location', ''):
            raise RuntimeError('web app login failed')

    def call(self, path, payload):
        r = self.http.post(self.url + path, json=payload, timeout=1800, allow_redirects=False)
        try:
            body = r.json()
        except ValueError:
            raise RuntimeError(f'{path}: HTTP {r.status_code}')
        if r.status_code != 200 or not body.get('success'):
            raise RuntimeError(f"{path}: {body.get('error') or body.get('message') or r.status_code}")
        return body


def check_deployment(deployment):
    """Step 7 answers success even when the rollout failed, so check the details."""
    if not (deployment.get('live_mode') and deployment.get('deployed')):
        raise RuntimeError(f"not deployed: {deployment.get('error') or 'see web app log'}")
    if not deployment.get('pod_healthy'):
        detail = next((s.get('detail') for s in deployment.get('steps', [])
                       if s.get('name') == 'Test xApp pod health'), None)
        raise RuntimeError(f"pod is not healthy: {detail}; pods: {deployment.get('pod_status')}")
    if not (deployment.get('pkl_verification') or {}).get('match'):
        raise RuntimeError('deployed model does not match the packaged model')


def release(web, experiment, name, version, weights_sha, timings):
    def step(label, path, payload):
        started = time.time()
        try:
            return web.call(path, payload)
        finally:
            timings[label] = round(time.time() - started, 1)

    published = step('publish_s', '/api/publish_to_ric',
                     {'experiment_name': experiment, 'version': version})
    if published.get('demo_mode'):
        raise RuntimeError('model catalog is offline')
    if (published.get('weights') or {}).get('sha256') != weights_sha:
        raise RuntimeError('Step 5 picked up different weights')
    target = {'experiment_name': experiment, 'model_name': name}
    if not step('package_s', '/api/package_xapp', target).get('image_built'):
        raise RuntimeError('image was not built')
    check_deployment(step('deploy_s', '/api/deploy_to_ric', target)['deployment'])


def update(web, experiment, name, old_version, new_version, current, candidate, timings,
           simulate_failure=False):
    """Release the candidate; on failure put the previous model back and release it again."""
    backup = current + '.previous'
    shutil.copyfile(current, backup)
    try:
        shutil.copyfile(candidate, current)
        release(web, experiment, name, new_version, sha256(candidate), timings)
        if simulate_failure:
            raise RuntimeError('simulated failure after deployment')
        return {'result': 'updated'}
    except Exception as e:
        outcome = {'result': 'failed', 'error': str(e)}
        shutil.copyfile(backup, current)
        try:
            release(web, experiment, name, old_version, sha256(current), {})
            outcome['rollback'] = 'ok'
        except Exception as e2:
            outcome['rollback'] = f'failed: {e2}'
        return outcome


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--user', required=True)
    p.add_argument('--experiment', required=True)
    p.add_argument('--model-type', default='lstm')
    p.add_argument('--policy', required=True, choices=sorted(POLICIES))
    p.add_argument('--candidate', required=True, help='folder with model.onnx, or target with --train-data')
    p.add_argument('--train-data', help='train the candidate on this file first')
    p.add_argument('--epochs', type=int, default=10)
    p.add_argument('--retrain-above', type=float,
                   help='only continue if live MAE / repeat-last MAE is above this value')
    p.add_argument('--eval-csv', required=True, help='unseen data used to score both versions')
    p.add_argument('--every', type=float, help='ask the policy again after this many seconds')
    p.add_argument('--interval-minutes', type=float, default=60)
    p.add_argument('--min-improvement', type=float, default=0.02)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--url', default='http://localhost:5000')
    p.add_argument('--dry-run', action='store_true', help='decide and log, but do not deploy')
    p.add_argument('--simulate-failure', action='store_true',
                   help='deploy the candidate, then treat it as failed to test the rollback')
    args = p.parse_args()

    safe_user, safe_exp = secure_filename(args.user), secure_filename(args.experiment)
    exp = os.path.join(ROOT, 'instance', 'uploads', 'Users', safe_user, safe_exp)
    artifacts = os.path.join(exp, 'ric_artifacts')
    name = f'{safe_user}-{safe_exp}-{args.model_type}'.lower()
    current = os.path.join(exp, args.model_type, 'model.onnx')
    candidate = os.path.join(args.candidate, 'model.onnx')
    if not args.train_data and not os.path.isfile(candidate):
        raise SystemExit(f'candidate model not found: {candidate}')
    log_path = os.path.join(artifacts, 'update_log.jsonl')
    with open(os.path.join(artifacts, f'{name}_publish_state.json')) as f:
        state = json.load(f)
    web = None
    if not args.dry_run:
        web = WebApp(args.url, args.user, os.environ['UPDATE_MANAGER_PASSWORD'])

    live = live_performance(name)
    print('live:', json.dumps(live), flush=True)
    if args.retrain_above is not None:
        if not live['scored_values']:
            raise SystemExit('no live scores yet')
        ratio = live['mae'] / live['mae_repeat_last'] if live['mae_repeat_last'] else 0.0
        if ratio <= args.retrain_above:
            print(f'live error ratio {ratio:.3f} is fine, nothing to do')
            return

    timings = {}
    if args.train_data:
        started = time.time()
        train(args.train_data, args.candidate, args.epochs)
        timings['train_s'] = round(time.time() - started, 1)
    started = time.time()
    current_error, candidate_error = evaluate(current, candidate, args.eval_csv)
    timings['evaluate_s'] = round(time.time() - started, 1)

    cfg = PolicyConfig(interval=timedelta(minutes=args.interval_minutes),
                       min_improvement=args.min_improvement)
    rng = random.Random(args.seed)
    history = read_log(log_path)
    done = [h for h in history if h['result'] == 'updated']
    last_update = datetime.fromisoformat(
        done[-1]['finished_at'] if done else state['deployed_at'].rstrip('Z'))
    old_version = state['version']
    new_version = next_version([old_version] + [h['new_version'] for h in history if h['result'] != 'kept'])

    while True:
        now = datetime.utcnow()
        cpu, memory = node_load()
        accepted, reason = should_update(args.policy, UpdateState(
            now=now, last_update=last_update, current_error=current_error,
            candidate_error=candidate_error, cpu_percent=cpu, memory_percent=memory), cfg, rng)
        entry = {
            'decided_at': now.isoformat(), 'policy': args.policy, 'accepted': accepted,
            'reason': reason, 'old_version': old_version, 'new_version': new_version,
            'current_error': current_error, 'candidate_error': candidate_error,
            'cpu_percent': round(cpu, 1), 'memory_percent': round(memory, 1),
            'live': live, 'timings': timings, 'result': 'kept',
        }
        if accepted and args.dry_run:
            entry['dry_run'] = True
        elif accepted:
            if args.simulate_failure:
                entry['simulated_failure'] = True
            monitor = DowntimeMonitor(lambda: service_reachable(name))
            monitor.start()
            entry.update(update(web, args.experiment, name, old_version, new_version,
                                current, candidate, timings, args.simulate_failure))
            entry['downtime'] = monitor.finish()
        entry['finished_at'] = datetime.utcnow().isoformat()
        with open(log_path, 'a') as f:
            f.write(json.dumps(entry) + '\n')
        print(json.dumps(entry, indent=2), flush=True)
        if accepted or not args.every:
            break
        time.sleep(args.every)
    if entry['result'] == 'failed':
        raise SystemExit(1)


if __name__ == '__main__':
    main()
