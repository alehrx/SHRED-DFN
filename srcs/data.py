"""
data.py
=======
Simulated trajectories, the network inputs and the lagged windows.

The network reads, at every sample, the three signals (current in C-rate, voltage, temperature), standardised, over
the last `lag` samples, so the state is reconstructed from the very first sample on. Before the start of a trajectory
the window holds a cell at rest: zero current, the first voltage and temperature held, as for a battery that rested until
the system was switched on.
"""
import glob
import os
import zipfile

import numpy as np
import torch

from . import protocols

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), os.pardir))
FIELDS = ('cn', 'cp', 'ce')


LEVELS = 20000                                       # levels per unit of the particle fields in the compact files
EXACT = 19600                                        # from this level up (98 % of the maximum) the value is kept as it is


def exact(q):
    """Where a compact file also keeps the exact value of a particle field, from its levels q."""
    keep = q >= EXACT
    keep[0] = True
    return keep


def save(path, d):
    """Trajectory in a compact file: the particle fields as 16-bit integers (LEVELS per unit, an error below 0.0025 % of the
    maximum concentration), the electrolyte exact, both as differences in time with their bytes apart; LZMA. The
    exact values of the particles are kept where the potentials diverge, close to saturation, and at the first sample, the
    start of the Kalman filters, which are sensitive to roundings; the signals are not touched."""
    out = {}
    for k, v in d.items():
        v = np.asarray(v)
        if k in FIELDS:
            if k == 'ce':
                q = v.astype('<f4').view('<u4')
            else:
                q = np.rint(v * float(LEVELS)).astype('<u2')
                out[k + '_exact'] = v[exact(q)].astype(np.float32)
            q = np.concatenate([q[:1], q[1:] - q[:-1]])                           # modulo 2^16 or 2^32
            out[k + '_q'] = np.moveaxis(q[..., None].view(np.uint8), -1, 0)
        else:
            out[k] = v
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with zipfile.ZipFile(path, 'w', zipfile.ZIP_LZMA) as z:
        for k, v in out.items():
            with z.open(k + '.npy', 'w') as f:
                np.lib.format.write_array(f, np.ascontiguousarray(v))


def read(path):
    """One trajectory: a dict of arrays and its 'id' (protocol_T)."""
    with np.load(path) as z:
        d = {k: z[k] for k in z.files}
    for f in FIELDS:
        if f + '_q' in d:
            q = np.ascontiguousarray(np.moveaxis(d.pop(f + '_q'), 0, -1))
            q = q.view('<u%d' % q.shape[-1])[..., 0]
            q = np.cumsum(q, axis=0, dtype=q.dtype)
            if f == 'ce':
                d[f] = q.view('<f4')
            else:
                d[f] = q.astype(np.float32) / LEVELS
                d[f][exact(q)] = d.pop(f + '_exact')
    d['id'] = os.path.basename(path)[:-4]
    return d


def file(name, split, id_):
    return os.path.join(ROOT, 'data', name, split, id_ + '.npz')


def load(name, split, dynamic=True):
    """Trajectories of a set and split. dynamic=False leaves out the partial and the short-step cycles
    (protocols.DYNAMIC): the data of the hyper-parameter search, of the POD bases and of the window study of the paper,
    which came before those cycles were added."""
    out = []
    for f in sorted(glob.glob(file(name, split, '*'))):
        if not dynamic and os.path.basename(f)[:-4].rsplit('_', 1)[0] in protocols.DYNAMIC:
            continue
        d = read(f)
        if split in ('train', 'validation'):        # 10 s simulations: the network reads the mean temperature over the
            T = np.asarray(d['T'], float)           # last period, as in the tests (the cell temperature is smooth,
            d['T_in'] = np.r_[T[:1], 0.5 * (T[:-1] + T[1:])]            # so the trapezoid)
        out.append(d)
    return out


def signals(d):
    """(samples, 3): current [C-rate], voltage [V], temperature [C]; the temperature read by the network is 'T_in'
    where present (mean over the last period, see load), else 'T'."""
    return np.column_stack([d['I'] / d['capacity'], d['V'], d.get('T_in', d['T'])])


def field(d, f):
    """(samples, nodes) of field f, flattened."""
    return d[f].reshape(len(d['t']), -1)


class Scaler:
    """Standardisation of the signals, from the training trajectories."""

    def __init__(self, trajectories=None, state=None):
        if state is None:
            u = np.concatenate([signals(d) for d in trajectories])
            state = dict(mean=u.mean(0), std=u.std(0))
        self.mean, self.std = state['mean'], state['std']

    def state(self):
        return dict(mean=self.mean, std=self.std)

    def __call__(self, d):
        return ((signals(d) - self.mean) / self.std).astype(np.float32)

    def rest(self, d):
        """Standardised signals of the cell at rest before trajectory d: zero current, its first voltage and
        temperature."""
        return ((np.array([0.0, d['V'][0], d['T'][0]]) - self.mean) / self.std).astype(np.float32)


class Windows:
    """Lagged input windows of a list of trajectories, gathered on demand on a device. Before the start of a
    trajectory the window holds its `rest` vector (one per trajectory, standardised), or zeros when rest is None."""

    def __init__(self, inputs, lag, device, rest=None):
        self.u = torch.as_tensor(np.concatenate(inputs), device=device)
        lengths = [len(u) for u in inputs]
        self.start = torch.as_tensor(np.repeat(np.cumsum([0] + lengths[:-1]), lengths), device=device)
        self.rest = None if rest is None else torch.as_tensor(
            np.repeat(np.asarray(rest, dtype=np.float32), lengths, axis=0), device=device)
        self.offsets = torch.arange(-lag + 1, 1, device=device)
        self.n = len(self.u)

    def __call__(self, j):
        """Windows (len(j), lag, 3) ending at the global samples j."""
        idx = j[:, None] + self.offsets
        x = self.u[idx.clamp(min=0)]
        before = (idx < self.start[j][:, None])[..., None]
        if self.rest is None:
            return x.masked_fill(before, 0.0)
        return torch.where(before, self.rest[j][:, None, :], x)
