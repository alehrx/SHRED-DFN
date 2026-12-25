"""
band.py
=======
95 % band of the state of charge from two signs of a wrong reconstruction: the spread of the ensemble and the voltage
residual. The reconstructed fields, with the measured current and temperature, imply a terminal voltage through the
algebraic equations of the DFN model (srcs/potentials.py); its difference from the measured voltage flags the errors
that the members share, which the spread cannot see. Variance of the ensemble mean at sample k:

    s_k^2 = lambda^2 sigma_k^2 + kappa max(rho_k^2 - rho_0^2, 0) + s_0^2

sigma the spread of the members, rho the voltage residual, rho_0 the noise of the voltage sensor. lambda, kappa and s_0
maximise the Gaussian likelihood of the errors on the calibration trajectories (the WLTP drive cycle, absent from training
and test), then one factor scales them so that the band holds 95 % of those samples.

    python scripts/band.py [--workers 6]

Writes results/<set>/<model>_band.npz (per trajectory: SOC, true SOC, spread, voltages) and <model>_band.json (the factors,
the coverage and the errors). Table 3 and Fig. 7.
"""
import argparse
import json
import os
import sys
import warnings
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from scipy.optimize import minimize
from scipy.stats import norm

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), os.pardir))
sys.path.insert(0, ROOT)
from srcs import protocols  # noqa: E402

NOISE = 5.0                                   # [mV] standard deviation of the voltage sensor
LEVEL = 0.95
Z = norm.ppf(0.5 + LEVEL / 2)


def one(name, model, seeds, split, id_):
    warnings.filterwarnings('ignore')
    from srcs import data, metrics, potentials, uncertainty
    from srcs.observer import Observer
    d = data.read(data.file(name, split, id_))
    obs = [Observer.load(os.path.join(ROOT, 'results', name, '%s_s%d.pt' % (model, s))) for s in seeds]
    P = potentials.Potentials(name, float(id_.rsplit('_', 1)[1][:-1]))
    v = [P(d, potentials.admissible(o.reconstruct(d)), current=d['I_meas'], voltage=True)[1] for o in obs]
    m, _, var = uncertainty.soc(obs, d)['a']
    return split, id_, dict(soc=m, soc_true=np.mean(metrics.soc(d), 0), spread=np.sqrt(var), V=d['V_meas'], v=np.array(v))


def terms(o):
    """Error and spread [% SOC] and voltage residual [mV] of one trajectory."""
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        r = 1e3 * np.abs(o['V'] - np.nanmean(o['v'], 0))
    return 100 * (o['soc'] - o['soc_true']), 100 * o['spread'], np.nan_to_num(r)


def sigma(p, s, r):
    """Standard deviation of the ensemble mean, p = dict(lambda, kappa, s0)."""
    return np.sqrt(p['lambda'] ** 2 * s ** 2 + p['kappa'] * np.maximum(r ** 2 - NOISE ** 2, 0) + p['s0'] ** 2)


def fit(e, s, r):
    def nll(q):
        v = np.exp(q[0]) * s ** 2 + np.exp(q[1]) * np.maximum(r ** 2 - NOISE ** 2, 0) + np.exp(q[2])
        return np.mean(np.log(v) + e ** 2 / v)
    q = minimize(nll, [0, -8, -4], method='Nelder-Mead', options=dict(maxiter=8000, xatol=1e-6, fatol=1e-9)).x
    p = {'lambda': np.exp(q[0] / 2), 'kappa': np.exp(q[1]), 's0': np.exp(q[2] / 2)}
    f = np.quantile(np.abs(e) / sigma(p, s, r), LEVEL) / Z
    return {'lambda': float(f * p['lambda']), 'kappa': float(f ** 2 * p['kappa']), 's0': float(f * p['s0'])}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--name', default='OKane2022')
    ap.add_argument('--model', default='rom_L300')
    ap.add_argument('--seeds', type=int, nargs='+', default=[42, 44, 45])
    ap.add_argument('--workers', type=int, default=6)
    a = ap.parse_args()
    jobs = [(a.name, a.model, a.seeds, s, '%s_%dC' % (p, T)) for s, p, T in protocols.conditions() if s in ('calibration', 'test')]
    X, out = {'calibration': {}, 'test': {}}, {}
    with ProcessPoolExecutor(a.workers) as ex:
        for split, id_, o in ex.map(one, *zip(*jobs)):
            out.update({'%s|%s' % (id_, k): v for k, v in o.items()})
            X[split][id_] = terms(o)
    base = os.path.join(ROOT, 'results', a.name, a.model + '_band')
    np.savez_compressed(base + '.npz', **out)

    pool = lambda g: [np.concatenate([x[j] for x in g.values()]) for j in range(3)]
    p = fit(*pool(X['calibration']))
    inside = lambda e, s, r: float(np.mean(np.abs(e) <= Z * sigma(p, s, r)))
    with open(base + '.json', 'w') as f:
        json.dump(dict(p, coverage=inside(*pool(X['test'])), coverage_by_trajectory={i: inside(*x) for i, x in X['test'].items()},
                       rms_by_trajectory={i: float(np.sqrt(np.mean(x[0] ** 2))) for i, x in X['test'].items()}), f, indent=1)
    print('band: %s; %.1f %% of the test samples inside; mean RMS error of the SOC %.3f %%'
          % ({k: round(v, 4) for k, v in p.items()}, 100 * inside(*pool(X['test'])),
             np.mean([np.sqrt(np.mean(x[0] ** 2)) for x in X['test'].values()])))


if __name__ == '__main__':
    main()
