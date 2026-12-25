"""
potentials.py
=============
The potentials of the DFN model from its concentrations and the applied current.

In the DFN model only the concentrations evolve in time; the solid and electrolyte potentials follow at every instant
from the algebraic equations (charge conservation and Butler-Volmer kinetics) once the concentrations and the current
are given. So the potentials, and any quantity built on them, follow from the reconstructed concentrations: this
module solves the algebraic part of the discretised PyBaMM model, sample by sample, with the concentrations held at the
given values (Newton iterations, warm-started from the previous sample; where they diverge, a damped iteration with
a line search, and as a last resort a continuation in the current from the cell at rest).

The lithium deposition potential (LDP) is the potential of the anode surface against lithium metal,
phi_s - phi_e, on the anode node next to the separator, where it is lowest during charge: lithium plating becomes
possible when it falls below 0 V.
"""
import casadi
import numpy as np
import pybamm

from . import cells

pybamm.set_logging_level('ERROR')
POROSITY = ('Negative electrode porosity', 'Separator porosity', 'Positive electrode porosity')
TOL = 1e-6           # largest residual of the (scaled) algebraic equations accepted as a solution


class Potentials:
    """Algebraic solver of the DFN model of the set `name` at T_C."""

    def __init__(self, name, T_C):
        p = cells.parameters(name, T_C)
        p['Current function [A]'] = '[input]'
        sim = pybamm.Simulation(cells.model(), parameter_values=p)
        sim.build(initial_soc=0.5)
        m = sim.built_model
        self.info = cells.info(name)
        self.n_diff = m.concatenated_rhs.size
        n_alg = m.concatenated_algebraic.size
        self.slices = {v.name: v_sl[0] for v, v_sl in m.y_slices.items()}
        # the state vector holds (value - reference) / scale of every variable
        num = lambda q: float(q.evaluate()) if isinstance(q, pybamm.Symbol) else float(q)
        self.scaling = {v.name: (num(v.reference), num(v.scale)) for v in m.y_slices}
        t, I = casadi.MX.sym('t'), casadi.MX.sym('I')
        yd, ya = casadi.MX.sym('yd', self.n_diff), casadi.MX.sym('ya', n_alg)
        y = casadi.vertcat(yd, ya)
        inputs = {'Current function [A]': I}
        g = m.concatenated_algebraic.to_casadi(t, y, inputs=inputs)
        self.residual = casadi.Function('g', [ya, casadi.vertcat(t, yd, I)], [g])
        self.solve = casadi.rootfinder('alg', 'newton', self.residual,
                                       {'abstol': 1e-10, 'max_iter': 100, 'error_on_fail': False})
        self.jacobian = casadi.Function('J', [ya, casadi.vertcat(t, yd, I)], [casadi.jacobian(g, ya)])
        dv = m.variables['Negative electrode surface potential difference [V]'].to_casadi(t, y, inputs=inputs)
        self.surface = casadi.Function('dv', [ya, casadi.vertcat(t, yd, I)], [dv])
        v = m.variables['Voltage [V]'].to_casadi(t, y, inputs=inputs)
        self.terminal = casadi.Function('v', [ya, casadi.vertcat(t, yd, I)], [v])
        # consistent potentials at rest at half charge: the first guess of every trajectory
        rest = sim.solve([0, 1], inputs={'Current function [A]': 0.0})
        self.ya0 = np.asarray(rest.y[:, 0]).ravel()[self.n_diff:]
        eps = [float(p[k]) for k in POROSITY]
        self.eps = eps

    def differential(self, cn, cp, ce, n_x, T=None):
        """State vector of one sample from the dimensionless fields (x, r), (x, r) and (x,), and with a thermal model
        the cell temperature T [C], which is a state of that model and is measured."""
        yd = np.zeros(self.n_diff)
        name = 'Volume-averaged cell temperature [K]'
        if name in self.slices:
            ref, scale = self.scaling[name]
            yd[self.slices[name]] = (T + 273.15 - ref) / scale
        eps = np.repeat(self.eps, n_x)
        for name, value in (('Negative particle concentration [mol.m-3]', cn.ravel() * self.info['c_n_max']),
                            ('Positive particle concentration [mol.m-3]', cp.ravel() * self.info['c_p_max'])):
            ref, scale = self.scaling[name]
            yd[self.slices[name]] = (value - ref) / scale
        i = 0
        for e, name in enumerate(('Negative electrode porosity times concentration [mol.m-3]',
                                  'Separator porosity times concentration [mol.m-3]',
                                  'Positive electrode porosity times concentration [mol.m-3]')):
            ref, scale = self.scaling[name]
            sl = slice(i, i + n_x[e])
            yd[self.slices[name]] = (eps[sl] * ce[sl] * self.info['c_e0'] - ref) / scale
            i += n_x[e]
        return yd

    def converged(self, ya, arg):
        r = np.array(self.residual(ya, arg))
        return bool(np.all(np.isfinite(r)) and np.abs(r).max() <= TOL)

    def damped(self, ya, arg, iterations=80):
        """Newton iterations with a backtracking line search: a step is halved until it lowers the residual and stays
        where the model can be evaluated. It recovers the samples on which the plain iteration diverges, typically
        when the surface of some particles is close to full and the exchange current vanishes there. Returns None
        if it does not converge."""
        y = np.array(ya, dtype=float)
        r = np.array(self.residual(y, arg)).ravel()
        for _ in range(iterations):
            if not np.all(np.isfinite(r)):
                return None
            n = np.abs(r).max()
            if n <= 1e-9:
                break
            try:
                step = np.linalg.solve(self.jacobian(y, arg).full(), -r)
            except np.linalg.LinAlgError:
                return None
            if not np.all(np.isfinite(step)):
                return None
            a = 1.0
            while a > 1e-5:
                r1 = np.array(self.residual(y + a * step, arg)).ravel()
                if np.all(np.isfinite(r1)) and np.abs(r1).max() < (1 - 0.1 * a) * n:
                    break
                a /= 2
            else:
                return None
            y, r = y + a * step, r1
        return y if self.converged(y, arg) else None

    def continuation(self, arg, steps=10):
        """Last resort: from the cell at rest, the current is raised to its value in `steps` damped solves."""
        y = self.ya0.copy()
        for lam in np.linspace(0.0, 1.0, steps + 1):
            y = self.damped(y, np.r_[arg[:-1], lam * arg[-1]])
            if y is None:
                return None
        return y

    def potentials(self, ya, arg):
        """Algebraic variables of one sample, from the guess ya: plain Newton from the guess and from rest, then the
        damped iteration from both, then continuation in the current. None if nothing converges."""
        for guess in (ya, self.ya0):
            y = np.array(self.solve(guess, arg)).ravel()
            if self.converged(y, arg):
                return y
        for guess in (ya, self.ya0):
            y = self.damped(guess, arg)
            if y is not None:
                return y
        return self.continuation(arg)

    def __call__(self, d, fields=None, current=None, temperature=None, voltage=False):
        """Surface potential difference phi_s - phi_e of the anode nodes (samples, anode x nodes) of the trajectory d,
        from its own fields or from `fields` (e.g. reconstructed), with the current of d or `current` [A]. The
        algebraic equations hold at an instant, so the current must be that of the sample time: d['I'] is the mean
        over the last sample period, the same on the 10 s simulations, where the current is constant in each period,
        but not on the 1 s ones (scripts/simulate.py gives I_now and I_meas). The temperature [C] is that of d or
        `temperature` (with a thermal model; e.g. the exact T_now of scripts/simulate.py for the reference potentials,
        the measured d['T'] for the reconstructed ones). With voltage=True also the terminal voltage [V] that the
        fields imply (samples,): against the measured voltage, a residual of the reconstruction (an innovation)."""
        f = fields or d
        current = d['I'] if current is None else current
        temperature = d['T'] if temperature is None else temperature
        n_x = d['n_x']
        ya = self.ya0.copy()
        out, volts = [], []
        for k in range(len(d['t'])):
            arg = np.r_[d['t'][k], self.differential(f['cn'][k], f['cp'][k], f['ce'][k], n_x, temperature[k]), current[k]]
            y = self.potentials(ya, arg)
            if y is None:                                                       # no solution found: NaN, and the
                out.append(np.full(n_x[0], np.nan))                              # next sample starts from rest
                volts.append(np.nan)
                ya = self.ya0.copy()
                continue
            ya = y
            out.append(np.array(self.surface(ya, arg)).ravel())
            if voltage:
                volts.append(float(self.terminal(ya, arg)))
        return (np.array(out), np.array(volts)) if voltage else np.array(out)


def admissible(f, eps=1e-4, floor=1e-4):
    """Reconstructed fields brought back inside the domain of the model: stoichiometries in (0, 1), electrolyte
    concentration positive, and the same for the stoichiometry at the particle surface, which the model extrapolates
    linearly from the last two radial nodes (uniform radial mesh). A reconstruction can overshoot a full or an empty
    surface by a fraction of a percent; there the exchange current is not defined and the algebraic equations have
    no solution. The floor of the electrolyte (fraction of c_e0) must stay well below the concentrations the model
    reaches: in a fast charge at low temperature the electrolyte of the DFN model runs out locally, and a floor of 0.02
    moved the LDP of the DFN fields themselves by up to 13 mV; with 1e-4 the change is below 1 mV."""
    out = dict(cn=np.clip(f['cn'], eps, 1 - eps), cp=np.clip(f['cp'], eps, 1 - eps), ce=np.clip(f['ce'], floor, None))
    for k in ('cn', 'cp'):
        surface = 1.5 * out[k][..., -1] - 0.5 * out[k][..., -2]
        out[k][..., -1] = (np.clip(surface, eps, 1 - eps) + 0.5 * out[k][..., -2]) / 1.5
    return out


def ldp(surface):
    """Lithium deposition potential: the surface potential difference on the anode node next to the separator."""
    return surface[:, -1]
