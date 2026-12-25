"""
pod.py
======
Proper orthogonal decomposition of a field: mean plus the first r modes of the training snapshots.

r is the smallest number of modes whose projection error on the training snapshots is below `tol` (rms, in the
units of the field: stoichiometry for the particles, c_e / c_e0 for the electrolyte).
"""
import numpy as np


class POD:
    def __init__(self, snapshots=None, tol=1e-3, r_max=40, state=None):
        if state is None:
            X = snapshots.astype(np.float64)
            mean = X.mean(0)
            lam, U = np.linalg.eigh(np.cov(X - mean, rowvar=False, bias=True))
            lam, U = lam[::-1].clip(min=0), U[:, ::-1]
            left = np.sqrt((lam.sum() - np.cumsum(lam)).clip(min=0) / X.shape[1])   # rms error with 1, 2, ... modes
            r = min(int(np.argmax(left <= tol)) + 1 if (left <= tol).any() else r_max, r_max)
            state = dict(mean=mean, modes=U[:, :r], energy=lam, rms=np.sqrt(lam.sum() / X.shape[1]))
        self.mean, self.modes = state['mean'], state['modes']
        self.energy, self.rms = state['energy'], float(state['rms'])
        self.r = self.modes.shape[1]

    def state(self):
        return dict(mean=self.mean, modes=self.modes, energy=self.energy, rms=self.rms)

    def encode(self, X):
        return (X - self.mean) @ self.modes

    def decode(self, A):
        return A @ self.modes.T + self.mean
