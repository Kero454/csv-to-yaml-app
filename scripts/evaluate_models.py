"""
Score ONNX forecasters on the same time,y data. Runs inside the training image.

Prints one JSON line: {"<model path>": <MAE>, ...}
"""
import argparse
import json

import numpy as np
import onnxruntime as ort

from train_forecaster import load_series, make_windows


def score(path, df):
    session = ort.InferenceSession(path, providers=['CPUExecutionProvider'])
    past = session.get_inputs()[0]
    future = session.get_outputs()[0].shape[1]
    x, y = make_windows(df, past.shape[1], future)
    errors = [np.abs(session.run(None, {past.name: a[None]})[0][0] - b).mean()
              for a, b in zip(x.numpy(), y.numpy())]
    return float(np.mean(errors))


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--data', required=True)
    p.add_argument('models', nargs='+')
    args = p.parse_args()
    df = load_series(args.data)
    print(json.dumps({m: score(m, df) for m in args.models}))


if __name__ == '__main__':
    main()
