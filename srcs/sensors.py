"""
sensors.py
==========
Measurement errors of the battery management system, added to the signals of a simulated trajectory: white noise
and a constant offset on current, voltage and temperature. The simulated data are noise-free; these errors are only
added at test time (scripts/simulate.py).

    Errors   dict with any of
                 sigma_V [V], sigma_I [A], sigma_T [C]          standard deviation of Gaussian white noise, per sample
                 offset_V [V], offset_I [A], offset_T [C]       constant offset
"""
import numpy as np

KEYS = ('sigma_V', 'sigma_I', 'sigma_T', 'offset_V', 'offset_I', 'offset_T')


def perturb(d, errors, rng, keys=('I', 'V', 'T')):
    """Copy of trajectory d with measurement errors on its signals; `keys` names the current, voltage and temperature
    arrays (for 1 s signals stored under other names)."""
    out = dict(d)
    for name, k in zip('IVT', keys):
        x = np.asarray(d[k], dtype=float)
        s, o = errors.get('sigma_' + name, 0.0), errors.get('offset_' + name, 0.0)
        out[k] = x + o + (s * rng.standard_normal(len(x)) if s else 0.0)
    return out
