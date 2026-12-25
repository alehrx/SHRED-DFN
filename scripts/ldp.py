"""
ldp.py
======
Lithium deposition potential (LDP) from the reconstructed fields: the potentials of the DFN model follow from the
concentrations through its algebraic equations (srcs/potentials.py), so the LDP is computed on every node of the anode from
the DFN fields and from the fields of every network of the ensemble. It is lowest next to the separator during a charge: the
errors and the band refer to that node and to the charge samples (C-rate below -0.05).

    python scripts/ldp.py [--workers 8]

The band has the form of the SOC band (scripts/band.py) and is fitted on the charge samples of the calibration set. The
algebraic solve can fail on the fields of one network (a value not finite or outside VALID): that network is then left out of
the ensemble at that sample.

Writes results/<set>/<model>_ldp.npz (the series of every trajectory: 'true' and 'members' next to the separator; 'true_x' and
'mean_x' on the anode nodes 'x', DFN and ensemble), <model>_ldp.json (the factors of the band) and <model>_ldp.csv, one row per
test trajectory: n_charge the number of charge samples, rms_mV the RMS error of the ensemble mean, member_mV that of the first
network, min_true_mV and min_net_mV the lowest LDP, cov the share of the samples in the band. Table 6 and Fig. 8.
"""
import argparse
import json
import os
import sys
import warnings
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(SCRIPT_DIR, os.pardir))
sys.path[:0] = [ROOT, SCRIPT_DIR]
CHARGE = -0.05          # C-rate below which a sample counts as charge
VALID = (-1.0, 2.0)     # [V] LDP of a member outside this range (or not finite) = failed algebraic solve


def stats(m, bad):
    """Mean and standard deviation over the members whose solve did not fail, sample by sample."""
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        w = np.where(bad.reshape(bad.shape + (1,) * (m.ndim - 2)), np.nan, m)
        return np.nanmean(w, 0), np.nanstd(w, 0)


def one(name, model, seeds, split, id_):
    warnings.filterwarnings('ignore')
    from srcs import data, potentials
    from srcs.observer import Observer
    d = data.read(data.file(name, split, id_))
    obs = [Observer.load(os.path.join(ROOT, 'results', name, '%s_s%d.pt' % (model, s))) for s in seeds]
    P = potentials.Potentials(name, float(id_.rsplit('_', 1)[1][:-1]))
    true = P(d, current=d['I_now'], temperature=d['T_now'])                 # (samples, anode x nodes)
    sol = [P(d, potentials.admissible(o.reconstruct(d)), current=d['I_meas'], voltage=True) for o in obs]
    members, volts = np.array([s[0] for s in sol]), np.array([s[1] for s in sol])
    with np.errstate(invalid='ignore'):
        bad = (~np.isfinite(members) | (members < VALID[0]) | (members > VALID[1])).any(-1)
    return split, id_, dict(
        t=d['t'], I=d['I'] / d['capacity'], x=d['x'][:d['n_x'][0]], V_meas=d['V_meas'], v=np.where(bad, np.nan, volts),
        failed=bad, true=potentials.ldp(true), members=np.array([potentials.ldp(m) for m in members]),
        true_x=true.astype(np.float32), mean_x=stats(members, bad)[0].astype(np.float32))


def terms(o):
    """Error, spread and voltage residual [mV] of the ensemble mean next to the separator."""
    m, s = stats(o['members'], o['failed'])
    r = o['V_meas'] - stats(o['v'], o['failed'])[0]
    return 1e3 * (m - o['true']), 1e3 * s, np.nan_to_num(np.abs(1e3 * r))


def sigma(p, o):
    """Standard deviation [mV] of the ensemble mean of trajectory o, p the factors of the band."""
    import band
    return band.sigma(p, *terms(o)[1:])


def main():
    import band
    from srcs import protocols
    ap = argparse.ArgumentParser()
    ap.add_argument('--name', default='OKane2022')
    ap.add_argument('--model', default='rom_L300')
    ap.add_argument('--seeds', type=int, nargs='+', default=[42, 44, 45])
    ap.add_argument('--workers', type=int, default=8)
    a = ap.parse_args()
    jobs = [(a.name, a.model, a.seeds, s, '%s_%dC' % (p, T)) for s, p, T in protocols.conditions()
            if s in ('calibration', 'test', 'example')]
    with ProcessPoolExecutor(a.workers) as ex:
        series = {(s, i): o for s, i, o in ex.map(one, *zip(*jobs))}
    base = os.path.join(ROOT, 'results', a.name, a.model + '_ldp')
    np.savez_compressed(base + '.npz', **{'%s|%s' % (i, k): v for (_, i), o in series.items() for k, v in o.items()})

    def charge(o):
        e, s, r = terms(o)
        m = (o['I'] < CHARGE) & np.isfinite(e)
        return m, e[m], s[m], r[m]

    p = band.fit(*[np.concatenate(v) for v in zip(*[charge(o)[1:] for (s, _), o in series.items() if s == 'calibration'])])
    with open(base + '.json', 'w') as f:
        json.dump(p, f)
    rows = []
    for (s, i), o in series.items():
        m, e, sd, r = charge(o)
        if s != 'test' or not m.any():
            continue
        first = 1e3 * (o['members'][0] - o['true'])[(o['I'] < CHARGE) & np.isfinite(o['members'][0])]
        rows.append(dict(id=i, T=int(i.rsplit('_', 1)[1][:-1]), n_charge=int(m.sum()), rms_mV=np.sqrt(np.mean(e ** 2)),
                         member_mV=np.sqrt(np.mean(first ** 2)), min_true_mV=1e3 * o['true'][m].min(),
                         min_net_mV=1e3 * stats(o['members'], o['failed'])[0][m].min(),
                         cov=float(np.mean(np.abs(e) <= band.Z * band.sigma(p, sd, r)))))
    R = pd.DataFrame(rows)
    R.to_csv(base + '.csv', index=False, float_format='%.5g')
    print('LDP next to the separator, charge samples of the test set: RMS error %.1f mV, %.0f %% of the samples in the band'
          % (np.sqrt(np.average(R.rms_mV ** 2, weights=R.n_charge)), 100 * np.average(R['cov'], weights=R.n_charge)))


if __name__ == '__main__':
    main()
