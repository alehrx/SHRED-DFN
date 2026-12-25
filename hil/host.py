"""
host.py
=======
Hardware in the loop: the PC plays the cell and the board runs the observer. The PC replays a simulated test
trajectory (data/<set>/test) and sends current, voltage and temperature sample by sample;
the board answers with the POD coefficients of every member, the state of charge of the ensemble with its variance
and the time each estimate took. The PC waits for every answer, so a slow board gives a long latency, not a failed
run.

    python hil/host.py OKane2022 --port COM5 [--prefix rom] [--lag 300] [--seeds 42 44 45] [--where psram]
                       [--trajectory dst_25C] [--samples 0] [--every 1] [--stride 1]
    python hil/host.py OKane2022 --port native ...       # the same C code on the PC, no board

--where   psram, ram: the models are sent to the board; flash: they are the ones compiled into the firmware with
          `python hil/export.py <set> --prefix ... --lag ... --flash <the same seeds, in the same order>`
--samples first samples of the trajectory to replay (0: all)
--every   estimate once every so many samples (the others only enter the window)
--stride  staggered windows (see hil/firmware/shred.h and scripts/stagger.py); 1, the default, is the exact window

The signals are those of the test set: 10 s means of noisy 1 s readings (scripts/simulate.py).
The estimates are compared with the same observers run by PyTorch on the PC and with the simulated state of charge.
Writes results/<set>/hil/<prefix>_L<lag>_<device>_<where>[_K<stride>]_<trajectory>.csv, one row per estimate
(SOC as a fraction, times in ms), and prints the summary.
"""
import argparse
import os
import sys

import numpy as np
import pandas as pd

HIL = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HIL, os.pardir))
sys.path.insert(0, ROOT)
sys.path.insert(0, HIL)
sys.path.insert(0, os.path.join(ROOT, 'scripts'))
import export  # noqa: E402
from link import Device  # noqa: E402
from srcs import data, metrics, protocols, uncertainty  # noqa: E402
from srcs.observer import Observer  # noqa: E402
from stagger import staggered  # noqa: E402


def head(d, n):
    """The first n samples of trajectory d."""
    m = len(d['t'])
    return {k: v[:n] if isinstance(v, np.ndarray) and v.ndim and len(v) == m else v for k, v in d.items()}


def outputs(o, d, stride=1):
    """Network outputs of observer o over trajectory d in PyTorch, as the device returns them: the scaled
    coefficients, then their log-variance when there is a variance head. stride > 1: staggered windows."""
    if stride > 1 and o.lag:
        return staggered(o, d, stride, 'cpu')
    y, v = o.predict(d)
    return y if v is None else np.concatenate([y, np.log(v)], axis=1)


def ensemble_soc(observers, d, stride=1):
    """uncertainty.soc of the observers in PyTorch, with staggered windows when stride > 1: {'n': (mean,
    aleatoric variance, epistemic variance), 'p': ...}."""
    if stride == 1:
        return uncertainty.soc(observers, d)
    means, variances = {'n': [], 'p': []}, {'n': [], 'p': []}
    for o in observers:
        y, n = outputs(o, d, stride), sum(o.sizes)
        for e, (g, c) in uncertainty.soc_map(o, d).items():
            means[e].append(y[:, :n] @ g + c)
            variances[e].append(np.exp(y[:, n:]) @ g ** 2 if o.net.variance else np.zeros(len(y)))
    return {e: (np.mean(means[e], 0), np.mean(variances[e], 0), np.var(means[e], 0)) for e in means}


def replay(dev, d, every=1, progress=None):
    """Send trajectory d to the device. Returns the samples with an estimate, the members' outputs (members,
    estimates, outputs) and times [s] (members, estimates), and the ensemble (dict of (estimates, electrodes))."""
    U = data.signals(d).astype(np.float32)
    dev.reset()
    js, ys, ts, ens = [], [], [], {'soc': [], 'aleatoric': [], 'epistemic': []}
    for j, u in enumerate(U):
        members, e = dev.sample(u, estimate=j % every == 0)
        if not members:
            continue
        js.append(j)
        ys.append([m['y'] for m in members])
        ts.append([m['seconds'] for m in members])
        for k in ens:
            ens[k].append(e[k])
        if progress:
            progress(j, len(U), ts[-1])
    return (np.array(js), np.array(ys).transpose(1, 0, 2), np.array(ts).T, {k: np.array(v) for k, v in ens.items()})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('name')
    ap.add_argument('--port', required=True, help="serial port of the board (COM5, /dev/ttyACM0) or 'native'")
    ap.add_argument('--prefix', default='rom')
    ap.add_argument('--lag', type=int, default=300)
    ap.add_argument('--seeds', type=int, nargs='+', default=[42, 44, 45])
    ap.add_argument('--where', default='psram', choices=('psram', 'ram', 'flash'))
    ap.add_argument('--trajectory', default='dst_25C')
    ap.add_argument('--samples', type=int, default=0)
    ap.add_argument('--every', type=int, default=1)
    ap.add_argument('--stride', type=int, default=1, help='staggered windows (1: the exact window)')
    a = ap.parse_args()
    model = '%s_%s' % (a.prefix, 'stream' if a.lag == 0 else 'L%d' % a.lag)

    d = data.read(data.file(a.name, 'test', a.trajectory))
    if a.samples:
        d = head(d, a.samples)
    obs = [Observer.load(export.path(a.name, a.prefix, a.lag, s)) for s in a.seeds]
    blobs = [export.blob(o, d) for o in obs]

    dev = Device(a.port)
    print('device: %d slots, %d models compiled into the flash' % (dev.info['slots'], dev.info['flash']))
    for i, (s, b) in enumerate(zip(a.seeds, blobs)):
        m = dev.load(i, b, a.where, index=i)
        print('seed %d in %s: %s; %d weights, working memory %.1f kB, loaded in %.1f s'
              % (s, a.where, export.describe(b), m['weights'], m['state_floats'] * 4 / 1024, m['seconds']), flush=True)

    floats = dev.stride(a.stride)                # also resets a stride left by an earlier run
    if a.stride > 1:
        print('windows staggered by %d samples: working memory %.1f kB in all' % (a.stride, floats * 4 / 1024))

    def progress(j, n, t):
        if j % (50 * a.every) == 0:
            print('sample %5d / %d   %s ms' % (j, n, ' '.join('%.0f' % (1e3 * x) for x in t)), flush=True)

    js, y, seconds, ens = replay(dev, d, a.every, progress)
    dev.close()

    # the same observers in PyTorch, and the simulated state of charge
    ref_y = np.stack([outputs(o, d, a.stride) for o in obs])[:, js]
    ref = ensemble_soc(obs, d, a.stride)
    true = dict(zip('np', metrics.soc(d)))

    out = {'sample': js, 't': d['t'][js]}
    for i, e in enumerate('np'):
        out['soc_%s_true' % e] = true[e][js]
        out['soc_%s' % e] = ens['soc'][:, i]
        out['sigma_%s' % e] = np.sqrt(ens['aleatoric'][:, i] + ens['epistemic'][:, i])
        out['soc_%s_pytorch' % e] = ref[e][0][js]
        out['sigma_%s_pytorch' % e] = np.sqrt(ref[e][1][js] + ref[e][2][js])
    out['coef_diff'] = np.abs(y - ref_y).max(axis=(0, 2))
    for s, t in zip(a.seeds, seconds):
        out['ms_s%d' % s] = 1e3 * t
    out = pd.DataFrame(out)
    path = os.path.join(ROOT, 'results', a.name, 'hil', '%s_%s_%s%s_%s.csv'
                        % (model, 'native' if a.port == 'native' else 'board', a.where,
                           '_K%d' % a.stride if a.stride > 1 else '', a.trajectory))
    os.makedirs(os.path.dirname(path), exist_ok=True)
    out.to_csv(path, index=False, float_format='%.7g')

    total = seconds.sum(0)
    print('\n%s, %s: %d estimates over %d samples' % (model, a.trajectory, len(js), len(d['t'])))
    print('device against PyTorch: largest difference %.2e on the scaled coefficients, %.2e on the SOC, %.2e on its sigma'
          % (out['coef_diff'].max(), max(np.abs(out['soc_%s' % e] - out['soc_%s_pytorch' % e]).max() for e in 'np'),
             max(np.abs(out['sigma_%s' % e] - out['sigma_%s_pytorch' % e]).max() for e in 'np')))
    for e, label in zip('np', ('negative', 'positive')):
        print('SOC from the %s electrode, RMS error: device %.3f %%, PyTorch %.3f %%'
              % ((label,) + tuple(100 * np.sqrt(np.mean((out['soc_%s%s' % (e, q)] - out['soc_%s_true' % e]) ** 2))
                                  for q in ('', '_pytorch'))))
    print('time per estimate, one member: median %.1f ms, largest %.1f ms; the %d members together: median %.1f ms, '
          'largest %.1f ms (sampling period %.0f s)'
          % (1e3 * np.median(seconds), 1e3 * seconds.max(), len(a.seeds), 1e3 * np.median(total), 1e3 * total.max(),
             protocols.DT))
    print('wrote', os.path.relpath(path, ROOT))


if __name__ == '__main__':
    main()
