"""
uncertainty.py
==============
Confidence of the reconstructed state, from an ensemble of observers: trained with the squared error (the default),
or with a variance head (train.py --nll).

Every member gives, at every sample, a Gaussian over the scaled POD coefficients: a mean and a diagonal variance
(zero for the members trained with the squared error). The ensemble is read as an equal mixture of its members:

    mean      mean of the member means
    variance  aleatoric + epistemic:
              aleatoric = mean of the member variances (what the signals leave undetermined, as learned on the
                          training conditions; zero without a variance head);
              epistemic = variance of the member means (disagreement of the members, which grows away from the
                          training conditions)

The state of charge of each electrode is linear in the coefficients, soc = y . g + c, so its mean and variance follow
exactly from those of the coefficients (diagonal covariance assumed). The variance is then multiplied by k^2: one
factor per electrode, chosen on the validation trajectories so that a fraction `level` of their samples falls in
the interval of that level (split conformal calibration of the normalised error |error| / sigma).
"""
import numpy as np
from scipy.stats import norm

from . import data


def soc_map(obs, d):
    """(g, c) of each electrode, 'n' and 'p': soc = y @ g + c for scaled coefficients y (samples, outputs)."""
    x0, x100, y100, y0 = d['window']
    blocks = np.split(np.arange(sum(obs.sizes)), np.cumsum(obs.sizes)[:-1])
    out = {}
    for e, f, edges, lo, span in (('n', 'cn', d['r_edges_n'], x0, x100 - x0),
                                  ('p', 'cp', d['r_edges_p'], y0, y100 - y0)):
        w = np.diff(edges ** 3)
        n_x = d[f].shape[1]
        wv = np.tile(w, n_x) / (n_x * w.sum())                     # electrode mean of the flattened (x, r) field
        pod, b = obs.pods[f], blocks[data.FIELDS.index(f)]
        g = np.zeros(sum(obs.sizes))
        g[b] = pod.modes.T @ wv * obs.scale[b] / span
        out[e] = g, (pod.mean @ wv - lo) / span
    return out


def coefficients(observers, d):
    """Ensemble mean, aleatoric and epistemic variance of the scaled coefficients, each (samples, outputs)."""
    for o in observers[1:]:
        for f in data.FIELDS:
            if not np.allclose(o.pods[f].modes, observers[0].pods[f].modes, atol=1e-8):
                raise ValueError('members with different POD bases: coefficients cannot be averaged')
    preds = [o.predict(d) for o in observers]
    mu = np.stack([p[0] for p in preds])
    var = np.stack([np.zeros_like(p[0]) if p[1] is None else p[1] for p in preds])
    return mu.mean(0), var.mean(0), mu.var(0)


def soc(observers, d):
    """{'n': (mean, aleatoric variance, epistemic variance), 'p': ..., 'a': ...} of the state of charge, each
    (samples,): from the negative electrode, from the positive one, and their average 'a', the SOC of the paper."""
    means, variances = {'n': [], 'p': [], 'a': []}, {'n': [], 'p': [], 'a': []}
    for o in observers:
        y, v = o.predict(d)
        maps = soc_map(o, d)
        maps['a'] = (0.5 * (maps['n'][0] + maps['p'][0]), 0.5 * (maps['n'][1] + maps['p'][1]))   # linear as well
        for e, (g, c) in maps.items():
            means[e].append(y @ g + c)
            variances[e].append(np.zeros(len(y)) if v is None else v @ g ** 2)
    return {e: (np.mean(means[e], 0), np.mean(variances[e], 0), np.var(means[e], 0)) for e in means}


def calibration(z, level=0.95):
    """Factor k such that a fraction `level` of the normalised errors z = error / sigma has |z| <= k * z_level."""
    z = np.sort(np.abs(np.asarray(z)))
    q = z[min(int(np.ceil((len(z) + 1) * level)) - 1, len(z) - 1)]
    return q / norm.ppf(0.5 + level / 2)


def coverage(error, sigma, k=1.0, level=0.95):
    """Fraction of samples whose error lies in the interval +- k * z_level * sigma."""
    return float(np.mean(np.abs(error) <= k * norm.ppf(0.5 + level / 2) * sigma))
