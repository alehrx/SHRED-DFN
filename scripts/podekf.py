"""
podekf.py
=========
The Kalman filters on the 26 POD coefficients (srcs/podekf.py), extended and unscented (--ukf), on the test trajectories: the
same noisy signals as the network, one sample every 10 s. The filters start with the cell at rest at its true SOC, or at
98 % when it is full.

    python scripts/podekf.py [--ukf] [--workers 14]      -> results/measured/ekf.csv, ukf.csv (Table 6, Fig. 11a)
    python scripts/podekf.py --time                      -> results/measured/pc_filters.csv (Fig. 11b)

The extended filter is sensitive to roundings of the signals (32 against 64 bits): the errors of single trajectories can double,
their mean moves by about a tenth (the LDP by a fifth).

One row per trajectory: RMS errors of the fields and of the SOC as in scripts/evaluate.py, and of the LDP on the charge samples
(ldp_mV, against the DFN one of scripts/ldp.py). The unscented filter takes hours on many cores.

--time: ms per estimate of the network (exact window, and staggered windows with K = 10) and of the two filters on UDDS at
25 C, on one core and with the machine idle; the solve for the LDP is left out.
"""
import os

for _v in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS'):
    os.environ.setdefault(_v, '1')

import argparse
import sys
import warnings
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np
import pandas as pd

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(SCRIPT_DIR, os.pardir))
sys.path[:0] = [ROOT, SCRIPT_DIR]
OUT = os.path.join(ROOT, 'results', 'measured')
SET, MODEL = 'OKane2022', 'rom_L300'
Q = 1000.0                          # scale of the process noise
CHARGE = -0.05                      # C-rate below which a sample counts as charge


def run(i, ukf):
    """The filter over the trajectory i: the trajectory, the ROM and the results of the filter."""
    warnings.filterwarnings('ignore')
    from srcs import data, metrics, podekf, podrom
    d = data.read(data.file(SET, 'test', i))
    rom = podrom.PODROM(SET, float(i.rsplit('_', 1)[1][:-1]),
                        podrom.load_pods(os.path.join(ROOT, 'results', SET, MODEL + '_s42.pt')), d)
    F = podekf.PODUKF(rom, q_scale=Q) if ukf else podekf.PODEKF(rom, q_scale=Q, fallback=True)
    soc = np.mean(metrics.soc(d), 0)
    return d, rom, soc, F.run(d, F.equilibrium(d, float(np.clip(soc[0], 0.02, 0.98))), None)


def one(i, ukf):
    from srcs import metrics
    d, rom, soc, r = run(i, ukf)
    e = metrics.errors(d, rom.decode(r['x'][:, :rom.n_a], d))
    ref = np.load(os.path.join(ROOT, 'results', SET, MODEL + '_ldp.npz'))[i + '|true']
    m = (d['I'] / d['capacity'] < CHARGE) & np.isfinite(r['ldp']) & np.isfinite(ref)
    protocol, T = i.rsplit('_', 1)
    return dict(protocol=protocol, T=int(T[:-1]), **{k: e[k] for k in ('rmse_cn', 'rmse_cp', 'rmse_ce')},
                soc=100 * np.sqrt(np.mean((r['soc'] - soc) ** 2)),
                ldp_mV=1e3 * np.sqrt(np.mean((r['ldp'][m] - ref[m]) ** 2)) if m.any() else np.nan)


def times():
    from srcs.observer import Observer
    from stagger import step_times
    rows = {}
    for name, ukf in (('POD-EKF', False), ('POD-UKF', True)):
        d, _, _, r = run('udds_25C', ukf)
        rows[name] = 1e3 * (r['wall'] - r['t_ldp'])[1:].mean()
    obs = Observer.load(os.path.join(ROOT, 'results', SET, MODEL + '_s42.pt'))
    t = pd.DataFrame([step_times(obs, d, (1, 10)) for _ in range(11)][1:]).median()
    R = pd.Series({'SHRED-ROM, K=1': t[1], 'SHRED-ROM, K=10': t[10], **rows}, name='ms').rename_axis('method')
    R.to_csv(os.path.join(OUT, 'pc_filters.csv'), float_format='%.4g')
    print(R.to_string())


def main():
    from srcs import protocols
    ap = argparse.ArgumentParser()
    ap.add_argument('--ukf', action='store_true', help='the unscented filter instead of the extended one')
    ap.add_argument('--time', action='store_true', help='only the times of one estimate')
    ap.add_argument('--ids', nargs='*', help='only these trajectories, printed and not written')
    ap.add_argument('--workers', type=int, default=14)
    a = ap.parse_args()
    if a.time:
        return times()
    ids, rows = a.ids or ['%s_%dC' % (p, T) for T in protocols.TEMPERATURES for p in protocols.TEST], []
    with ProcessPoolExecutor(a.workers) as ex:
        for f in as_completed([ex.submit(one, i, a.ukf) for i in ids]):
            rows.append(f.result())
            print({k: v if isinstance(v, (str, int)) else round(v, 3) for k, v in rows[-1].items()}, flush=True)
    if not a.ids:
        pd.DataFrame(rows).sort_values(['T', 'protocol']).to_csv(
            os.path.join(OUT, 'ukf.csv' if a.ukf else 'ekf.csv'), index=False, float_format='%.4g')


if __name__ == '__main__':
    main()
