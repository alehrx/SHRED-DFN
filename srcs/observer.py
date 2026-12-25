"""
observer.py
===========
The trained observer: signal standardisation, the POD of each field and the network, saved and loaded together.

The network output is the POD coefficients of every field divided by rms * sqrt(nodes) of that field, so that the
sum of its squared errors is the sum over the fields of (mean squared field error / field variance): each field
counts the same in the loss, whatever its units and number of nodes.

lag > 0: the network reads windows of the last `lag` samples; lag = 0: it streams over the whole trajectory.
pad: what the window holds before the first sample, 'rest' (new observers: the cell at rest, zero current and the
first voltage and temperature) or 'zero' (observers saved without it). See data.py.
With a variance head (net_kw variance=True) the network also gives the variance of every scaled coefficient.
"""
import numpy as np
import torch

from . import data
from .network import SHRED, predict
from .pod import POD


class Observer:
    def __init__(self, scaler, pods, lag, net_kw=None, net_state=None, pad='rest'):
        self.scaler, self.pods, self.lag, self.pad = scaler, pods, lag, pad
        self.net_kw = net_kw or {}
        self.sizes = [pods[f].r for f in data.FIELDS]
        self.scale = np.concatenate([np.full(p.r, p.rms * np.sqrt(len(p.mean))) for p in (pods[f] for f in data.FIELDS)])
        self.net = SHRED(3, sum(self.sizes), **self.net_kw)
        if net_state is not None:
            self.net.load_state_dict(net_state)

    @classmethod
    def build(cls, train, lag, tol=1e-3, **net_kw):
        pods = {f: POD(np.concatenate([data.field(d, f) for d in train]), tol=tol) for f in data.FIELDS}
        return cls(data.Scaler(train), pods, lag, net_kw)

    def targets(self, d):
        """Scaled POD coefficients of a trajectory, (samples, outputs)."""
        a = np.concatenate([self.pods[f].encode(data.field(d, f)) for f in data.FIELDS], axis=1)
        return (a / self.scale).astype(np.float32)

    def windows(self, trajectories, device):
        rest = [self.scaler.rest(d) for d in trajectories] if self.pad == 'rest' else None
        return data.Windows([self.scaler(d) for d in trajectories], self.lag, device, rest)

    def fields(self, y, d=None):
        """Fields from scaled coefficients y; reshaped like trajectory d when given."""
        a = np.split(y * self.scale, np.cumsum(self.sizes)[:-1], axis=1)
        out = {f: self.pods[f].decode(ai) for f, ai in zip(data.FIELDS, a)}
        if d is not None:
            out = {f: v.reshape(d[f].shape) for f, v in out.items()}
        return out

    def predict(self, d, device='cpu'):
        """Scaled coefficients over a whole trajectory, from its signals only, and their variance (None without a
        variance head)."""
        self.net.to(device)
        if self.lag == 0:
            self.net.eval()
            with torch.no_grad():
                y = self.net.stream(torch.as_tensor(self.scaler(d), device=device)[None])[0][0].cpu().numpy()
        else:
            y = predict(self.net, self.windows([d], device))
        n = sum(self.sizes)
        return (y[:, :n], np.exp(y[:, n:])) if self.net.variance else (y, None)

    def reconstruct(self, d, device='cpu'):
        """Fields reconstructed by the network over a whole trajectory, from its signals only."""
        return self.fields(self.predict(d, device)[0], d)

    def save(self, path, **extra):
        torch.save(dict(scaler=self.scaler.state(), pods={f: p.state() for f, p in self.pods.items()},
                        lag=self.lag, pad=self.pad, net_kw=self.net_kw, net=self.net.state_dict(), **extra), path)

    @classmethod
    def load(cls, path):
        s = torch.load(path, map_location='cpu', weights_only=False)
        obs = cls(data.Scaler(state=s['scaler']), {f: POD(state=v) for f, v in s['pods'].items()}, s['lag'],
                  s['net_kw'], s['net'], s.get('pad', 'zero'))
        obs.info = {k: v for k, v in s.items() if k not in ('scaler', 'pods', 'lag', 'pad', 'net_kw', 'net')}
        return obs
