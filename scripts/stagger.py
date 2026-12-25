"""
stagger.py
==========
Staggered windows (Section 3.5): a cheaper way to run a trained network online. The exact window restarts the LSTM from a zero
state at every new sample and reads `lag` samples. Here a copy of the LSTM state starts from zero every K samples, and each new
sample advances all the copies by one step (about lag / K + 1 steps per sample). The estimate at sample t uses the copy that
started most recently among those that have read at least `lag` samples: its window is between lag and lag + K - 1 samples
long. K = 1 is the exact window.

    python scripts/stagger.py [--strides 1 5 10 20 40]     errors on the test set -> results/<set>/stagger.csv (Table 4)
    python scripts/stagger.py --carry                      one LSTM state that is never restarted, against the exact window
    python scripts/stagger.py --time                       ms per estimate on one CPU core -> results/measured/pc_stagger.csv
"""
import argparse
import os
import sys
import time

import numpy as np
import pandas as pd
import torch

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), os.pardir))
sys.path.insert(0, ROOT)
from srcs import data, metrics  # noqa: E402
from srcs.observer import Observer  # noqa: E402

ERRORS = ['rmse_cn', 'rmse_cp', 'rmse_ce', 'soc']


@torch.no_grad()
def staggered(obs, d, stride, device='cpu', batch=2048):
    """Scaled coefficients of observer obs over trajectory d with staggered windows of the given stride."""
    lag, n = obs.lag, len(d['t'])
    W = data.Windows([obs.scaler(d)], lag + stride - 1, device, [obs.scaler.rest(d)])
    t = np.arange(n)
    r = (t - lag + 1) % stride                      # extra samples at the start of the window of sample t
    y = np.zeros((n, sum(obs.sizes)), np.float32)
    obs.net.to(device).eval()
    for k in range(stride):
        for j in np.array_split(np.flatnonzero(r == k), max(1, n // stride // batch + 1)):
            if len(j):
                x = W(torch.as_tensor(j, device=device))[:, stride - 1 - k:]             # the last lag + k samples
                y[j] = obs.net(x).cpu().numpy()
    return y


@torch.no_grad()
def step_times(obs, d, strides, n=300):
    """ms per estimate on one core, one value per stride: K = 1 is one pass over the exact window, K > 1 one LSTM step of all
    the copies together and one pass of the decoder."""
    torch.set_num_threads(1)
    net = obs.net.to('cpu').eval()
    w, j, out = obs.windows([d], 'cpu'), torch.arange(500, 500 + n), {}
    for s in strides:
        if s == 1:
            t0 = time.perf_counter()
            for k in range(n):
                net(w(j[k:k + 1]))
        else:
            x = w(j[:steps(obs, s)])[:, -1:]        # one new sample for every copy
            h, state = net.lstm(x)
            t0 = time.perf_counter()
            for k in range(n):
                h, state = net.lstm(x, state)
                net.decoder(h[-1:, -1])
        out[s] = 1e3 * (time.perf_counter() - t0) / n
    return out


def steps(obs, stride):
    """LSTM steps per sample, the number of copies."""
    return int(np.ceil((obs.lag + stride - 1) / stride))


@torch.no_grad()
def carried(obs, d):
    """Scaled coefficients with one LSTM state never restarted: the cell at rest for lag - 1 samples, then the trajectory."""
    x = np.concatenate([np.repeat(obs.scaler.rest(d)[None], obs.lag - 1, 0), obs.scaler(d)])
    return obs.net.to('cpu').eval().stream(torch.as_tensor(x)[None])[0][0].numpy()[obs.lag - 1:]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--name', default='OKane2022')
    ap.add_argument('--model', default='rom_L300_s42')
    ap.add_argument('--strides', type=int, nargs='+', default=[1, 5, 10, 20, 40])
    ap.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    ap.add_argument('--time', action='store_true', help='only the time of one estimate, with the machine idle')
    ap.add_argument('--carry', action='store_true', help='one LSTM state never restarted')
    a = ap.parse_args()
    obs = Observer.load(os.path.join(ROOT, 'results', a.name, a.model + '.pt'))
    if a.time:
        d = data.read(data.file(a.name, 'test', 'udds_25C'))
        R = pd.DataFrame([step_times(obs, d, a.strides) for _ in range(21)][1:])         # the first round warms up
        S = pd.DataFrame(dict(steps=[steps(obs, s) for s in R], median=R.median())).rename_axis('stride')
        S.to_csv(os.path.join(ROOT, 'results', 'measured', 'pc_stagger.csv'), float_format='%.4g')
        print('ms per estimate, one core\n%s' % S.round(3).to_string())
        return
    test = data.load(a.name, 'test')
    if a.carry:
        E = pd.DataFrame([[metrics.errors(d, obs.fields(y, d))[k] for y in (obs.predict(d, a.device)[0], carried(obs, d))
                           for k in ERRORS] for d in test]).mean().values.reshape(2, -1)
        print(pd.DataFrame(E, index=['exact window', 'never restarted'], columns=ERRORS).round(3).to_string())
        return
    rows = []
    for s in a.strides:
        for d in test:
            e = metrics.errors(d, obs.fields(staggered(obs, d, s, a.device), d))
            rows.append(dict(id=d['id'], stride=s, steps=steps(obs, s), **{k: e[k] for k in ERRORS}))
        print('K = %d done' % s, flush=True)
    pd.DataFrame(rows).to_csv(os.path.join(ROOT, 'results', a.name, 'stagger.csv'), index=False, float_format='%.4g')


if __name__ == '__main__':
    main()
