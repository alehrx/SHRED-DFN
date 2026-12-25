"""
simulate.py
===========
The data set of the paper (Table 1, srcs/protocols.py), simulated in parallel with PyBaMM: data/<set>/<split>/<protocol>_<T>C.npz.
Trajectories that exist already are skipped.

    python scripts/simulate.py [--splits train validation] [--workers 16]

train, validation    simulated and sampled at 10 s, without noise
test, calibration,
example              as a battery management system reads them: the cell simulated at 1 s, the current, voltage and temperature
                     read every second with Gaussian noise (5 mA, 5 mV, 0.5 K) and averaged over 10 s. The noise comes from a
                     generator seeded by the name of the trajectory, so the files are reproducible. Besides the noisy 10 s
                     means I, V, T and the exact state every 10 s (the reference), a file holds
    I_now, T_now     exact current and temperature at the sample time (the reference potentials)
    I_meas, V_meas   current and voltage read at the sample time (the potentials from the reconstructed fields)
"""
import argparse
import os
import sys
import time
import zlib
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), os.pardir))
sys.path.insert(0, ROOT)
from srcs import data, protocols, sensors  # noqa: E402

STEP = int(protocols.DT)                                # samples at 1 s per sample of the observer
NOISE = dict(sigma_V=5e-3, sigma_I=5e-3, sigma_T=0.5)   # standard deviations of the sensors [V, A, C]
SPLITS = ('train', 'validation', 'test', 'calibration', 'example')
SEEDS = {'udds_fc1_10C': 'fastcharge_1_10'}             # the name that seeds the noise, where it is not that of the file


def bms(d, key):
    """A 1 s simulation as the observer reads it; the noise is drawn from a generator seeded by `key`."""
    n = (len(d['t']) - 1) // STEP + 1
    at = np.arange(n) * STEP
    noisy = sensors.perturb({k: d[k] for k in 'IVT'}, NOISE, np.random.default_rng(zlib.crc32(key.encode())))
    mean = lambda x: np.r_[x[0], x[1:1 + (n - 1) * STEP].reshape(n - 1, STEP).mean(1)]
    out = {k: v[at] if isinstance(v, np.ndarray) and v.ndim and len(v) == len(d['t']) else v for k, v in d.items()}
    return dict(out, **{k: mean(noisy[k]) for k in 'IVT'}, I_now=d['I'][at], T_now=d['T'][at], I_meas=noisy['I'][at],
                V_meas=noisy['V'][at])


def one(name, split, protocol, T):
    from srcs import simulate
    t0, id_ = time.time(), '%s_%dC' % (protocol, T)
    tested = split not in ('train', 'validation')
    try:
        d = simulate.run(name, protocol, T, dt=1.0 if tested else protocols.DT)
    except Exception as e:                                             # report and go on with the others
        return '%-11s %-18s FAILED: %s' % (split, id_, str(e).splitlines()[0][:150])
    f = data.file(name, split, id_)
    if tested:
        data.save(f, bms(d, SEEDS.get(id_, id_)))
    else:
        os.makedirs(os.path.dirname(f), exist_ok=True)
        np.savez_compressed(f, **d)
    return '%-11s %-18s %5.1f h  %5.0f s' % (split, id_, d['t'][-1] / 3600, time.time() - t0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--name', default='OKane2022')
    ap.add_argument('--splits', nargs='+', default=SPLITS, choices=SPLITS)
    ap.add_argument('--workers', type=int, default=16)
    a = ap.parse_args()
    todo = [c for c in protocols.conditions()
            if c[0] in a.splits and not os.path.exists(data.file(a.name, c[0], '%s_%dC' % c[1:]))]
    print('%s: %d simulations' % (a.name, len(todo)), flush=True)
    with ProcessPoolExecutor(a.workers) as ex:
        for f in as_completed([ex.submit(one, a.name, *c) for c in todo]):
            print(f.result(), flush=True)


if __name__ == '__main__':
    main()
