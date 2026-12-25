"""
metrics.py
==========
Errors of a reconstructed trajectory against the simulated one.

    rmse_<field>   rms error over samples and nodes, in percent: of the maximum concentration for the
                   particles, of c_e0 for the electrolyte
    rel_<field>    ||u - u_hat|| / ||u|| over the whole trajectory, as in SHRED-ROM
    soc_n, soc_p   rms error of the state of charge from each electrode's mean stoichiometry [%]
"""
import numpy as np


def mean_stoichiometry(c, r_edges):
    """Electrode-averaged stoichiometry of particle fields (samples, x, r): uniform in x, volume-weighted in r."""
    w = np.diff(r_edges ** 3)
    return (c * w).sum(-1).mean(-1) / w.sum()


def soc(d, fields=None):
    """State of charge from the anode and from the cathode, of the simulated (or reconstructed) fields."""
    f = fields or d
    x0, x100, y100, y0 = d['window']
    x = mean_stoichiometry(f['cn'], d['r_edges_n'])
    y = mean_stoichiometry(f['cp'], d['r_edges_p'])
    return (x - x0) / (x100 - x0), (y0 - y) / (y0 - y100)


def errors(d, fields, start=0):
    """Dict of the errors over the samples from `start` on."""
    out = {}
    for f in ('cn', 'cp', 'ce'):
        u, e = d[f][start:], fields[f][start:] - d[f][start:]
        out['rmse_' + f] = 100 * float(np.sqrt(np.mean(e ** 2)))
        out['rel_' + f] = float(np.linalg.norm(e) / np.linalg.norm(u))
    true, est = soc(d), soc(d, fields)
    out['soc_n'] = 100 * float(np.sqrt(np.mean((est[0] - true[0])[start:] ** 2)))
    out['soc_p'] = 100 * float(np.sqrt(np.mean((est[1] - true[1])[start:] ** 2)))
    out['soc'] = 100 * float(np.sqrt(np.mean((np.mean(est, 0) - np.mean(true, 0))[start:] ** 2)))   # the SOC: average
    return out
