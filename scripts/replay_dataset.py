"""
Replay a time,y CSV to a running xApp and report its live forecast error.

Values are sent one by one to POST /observe. Missing values and time gaps reset
the xApp's history. --drift-factor scales values from --drift-start onwards to
simulate concept drift.
"""
import argparse
import csv
import json
import math
import time
import urllib.request
from collections import Counter
from datetime import datetime


def load_values(path, limit=None):
    """Values in order, with None for missing values and time gaps."""
    rows = []
    with open(path, newline='') as f:
        for row in csv.DictReader(f):
            y = float(row['y']) if row['y'] else math.nan
            rows.append((datetime.fromisoformat(row['time']), None if math.isnan(y) else y))
            if limit and len(rows) >= limit:
                break
    steps = Counter(b[0] - a[0] for a, b in zip(rows, rows[1:]))
    step = steps.most_common(1)[0][0] if steps else None
    values = []
    for i, (t, y) in enumerate(rows):
        if i and t - rows[i - 1][0] != step:
            values.append(None)
        values.append(y)
    return values


def apply_drift(values, start, factor):
    first = int(len(values) * start)
    return [v if v is None or i < first else v * factor for i, v in enumerate(values)]


def call(url, payload=None):
    data = None if payload is None else json.dumps(payload).encode()
    req = urllib.request.Request(url, data=data, headers={'Content-Type': 'application/json'})
    with urllib.request.urlopen(req, timeout=10) as r:
        return json.loads(r.read())


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--csv', required=True)
    p.add_argument('--url', default='http://localhost:8080')
    p.add_argument('--limit', type=int)
    p.add_argument('--interval', type=float, default=0.0, help='seconds between values')
    p.add_argument('--drift-start', type=float, default=0.5, help='fraction of the data')
    p.add_argument('--drift-factor', type=float, default=1.0)
    p.add_argument('--report-every', type=int, default=1000)
    p.add_argument('--reset', action='store_true', help='clear earlier live scores first')
    args = p.parse_args()

    values = apply_drift(load_values(args.csv, args.limit), args.drift_start, args.drift_factor)
    if args.reset:
        call(args.url + '/reset', {})
    for i, v in enumerate(values, 1):
        result = call(args.url + '/observe', {'value': v})
        if result.get('status') == 'FAIL':
            raise SystemExit(f"xApp cannot predict: {result.get('error')}")
        if i % args.report_every == 0 or i == len(values):
            perf = call(args.url + '/metrics')['model_performance']
            print(f'{i}/{len(values)}', json.dumps(perf), flush=True)
        if args.interval:
            time.sleep(args.interval)


if __name__ == '__main__':
    main()
