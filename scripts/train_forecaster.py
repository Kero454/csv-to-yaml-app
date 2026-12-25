"""
Train a DSIPTS RNN forecaster and export it for the xApp.

Runs inside the DSIPTS image with the `onnx` package added. Writes to --out:
  model.onnx     input (1, past_steps) -> output (1, future_steps), original units
  metadata.json  settings and errors, including the repeat-last-value baseline
  test.csv       unseen test split for replay
"""
import argparse
import copy
import io
import json
import os
import pickle
import time

import numpy as np
import pandas as pd
import torch


def load_series(path):
    if path.endswith('.pkl'):
        torch.storage._load_from_bytes = lambda b: torch.load(
            io.BytesIO(b), map_location='cpu', weights_only=False)
        with open(path, 'rb') as f:
            df = pickle.load(f)['dataset']
    else:
        df = pd.read_csv(path)
    df = df[['time', 'y']].copy()
    df['time'] = pd.to_datetime(df['time'])
    return df.sort_values('time').reset_index(drop=True)


def window_starts(df, length):
    """Start rows of windows without missing values or time gaps."""
    if len(df) < length:
        return np.array([], dtype=int)
    step = df['time'].diff()
    gap = (step != step.median()).to_numpy()
    missing = df['y'].isna().to_numpy()
    gaps = np.concatenate([[0], np.cumsum(gap)])
    holes = np.concatenate([[0], np.cumsum(missing)])
    s = np.arange(len(df) - length + 1)
    ok = (holes[s + length] == holes[s]) & (gaps[s + length] == gaps[s + 1])
    return s[ok]


def make_windows(df, past, future):
    starts = window_starts(df, past + future)
    if not len(starts):
        raise SystemExit('no complete windows in one of the splits')
    values = df['y'].to_numpy('float32')
    w = torch.from_numpy(values[starts[:, None] + np.arange(past + future)])
    return w[:, :past], w[:, past:]


class Forecaster(torch.nn.Module):
    """Predicts the change from the last value; takes and returns original units."""

    def __init__(self, rnn, scale):
        super().__init__()
        self.rnn = rnn
        self.register_buffer('scale', torch.tensor(float(scale)))

    def forward(self, x):
        last = x[:, -1:]
        z = (x - last) / self.scale
        out = self.rnn({'x_num_past': z.unsqueeze(-1)})
        return out[:, :, 0, 0] * self.scale + last


def mae(model, x, y, batch_size=2048):
    model.eval()
    total = 0.0
    with torch.no_grad():
        for a, b in zip(x.split(batch_size), y.split(batch_size)):
            total += (model(a) - b).abs().sum().item()
    return total / y.numel()


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--data', required=True, help='CSV with time,y or a DSIPTS model.pkl')
    p.add_argument('--out', required=True)
    p.add_argument('--past-steps', type=int, default=64)
    p.add_argument('--future-steps', type=int, default=10)
    p.add_argument('--hidden', type=int, default=64)
    p.add_argument('--layers', type=int, default=1)
    p.add_argument('--epochs', type=int, default=10)
    p.add_argument('--patience', type=int, default=3)
    p.add_argument('--batch-size', type=int, default=512)
    p.add_argument('--lr', type=float, default=1e-3)
    p.add_argument('--seed', type=int, default=42)
    args = p.parse_args()

    from dsipts import RNN

    torch.manual_seed(args.seed)
    started = time.time()
    df = load_series(args.data)
    a, b = int(len(df) * 0.70), int(len(df) * 0.85)
    parts = {'train': df[:a], 'val': df[a:b], 'test': df[b:]}
    data = {k: make_windows(v.reset_index(drop=True), args.past_steps, args.future_steps)
            for k, v in parts.items()}
    print('windows:', {k: len(v[0]) for k, v in data.items()}, flush=True)

    scale = float(parts['train']['y'].std())
    if not scale > 0:
        raise SystemExit('training data is constant')
    rnn = RNN(past_steps=args.past_steps, future_steps=args.future_steps, past_channels=1,
              future_channels=0, embs=[], cat_emb_dim=8, hidden_RNN=args.hidden,
              num_layers_RNN=args.layers, kind='lstm', kernel_size=5, sum_emb=True,
              out_channels=1, remove_last=False, use_bn=False, quantiles=[], verbose=False)
    model = Forecaster(rnn, scale)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)

    x, y = data['train']
    best, best_state, stale = float('inf'), None, 0
    for epoch in range(1, args.epochs + 1):
        t0 = time.time()
        model.train()
        for idx in torch.randperm(len(x)).split(args.batch_size):
            optimizer.zero_grad()
            loss = (model(x[idx]) - y[idx]).abs().mean() / scale
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
        val = mae(model, *data['val'])
        print(f'epoch {epoch}: val MAE {val:.3f} ({time.time() - t0:.0f}s)', flush=True)
        if val < best:
            best, best_state, stale = val, copy.deepcopy(model.state_dict()), 0
        else:
            stale += 1
            if stale >= args.patience:
                break
    if best_state is None:
        raise SystemExit('training produced no valid model')
    model.load_state_dict(best_state)

    tx, ty = data['test']
    baseline = (tx[:, -1:] - ty).abs().mean().item()
    meta = {
        'model_type': 'lstm', 'past_steps': args.past_steps, 'future_steps': args.future_steps,
        'step_seconds': df['time'].diff().median().total_seconds(),
        'val_mae': best, 'test_mae': mae(model, tx, ty), 'test_mae_repeat_last': baseline,
        'training_seconds': round(time.time() - started, 1), 'args': vars(args),
    }

    os.makedirs(args.out, exist_ok=True)
    model.eval()
    torch.onnx.export(model, (tx[:1],), os.path.join(args.out, 'model.onnx'),
                      input_names=['past'], output_names=['forecast'], opset_version=17)
    parts['test'].to_csv(os.path.join(args.out, 'test.csv'), index=False)
    with torch.no_grad():
        meta['check'] = {'past': tx[0].tolist(), 'forecast': model(tx[:1])[0].tolist()}
    with open(os.path.join(args.out, 'metadata.json'), 'w') as f:
        json.dump(meta, f, indent=2)
    print(json.dumps({k: v for k, v in meta.items() if k != 'check'}, indent=2))


if __name__ == '__main__':
    main()
