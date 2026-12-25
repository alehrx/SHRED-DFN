"""
podrom.py
=========
POD-Galerkin reduced-order model of the DFN model: the state is the 26 POD coefficients of the three concentration
fields (anode and cathode particles c_s(x, r), electrolyte c_e(x)), with the bases of the networks (the POD of
the observer checkpoints, srcs/pod.py, tol 1e-3: 10 / 7 / 9 modes).

The equations are those of the discretised PyBaMM model (finite volumes, 20 nodes in x per region, 20 in r), projected
on the modes:

    particles     dc/dt = D(T) A c + B j(x)            linear diffusion (D independent of the stoichiometry in the
                                                       O'Kane 2022 set, Arrhenius in T), j the interfacial current
                                                       density of each x node, entering at the particle surface
                  da/dt = D(T) (K a + k) + Bt j       K = P A Psi, k = P A mean, Bt = P B, computed offline
    electrolyte   d(eps c_e)/dt = f_e(c_e, phi_e, j, T)   nonlinear (D_e(c_e), kappa_e(c_e), migration): evaluated with
                                                       the PyBaMM expression on the reconstructed nodes, then projected
    algebraic     0 = g(c, phi, I, T)                  charge conservation and Butler-Volmer kinetics on the 20 x
                                                       nodes of each electrode (collocation, no DEIM): the PyBaMM
                                                       algebraic equations evaluated at the reconstructed fields,
                                                       as in srcs/potentials.py

P is the projector on the modes. With projection='mass' (default) it is the Galerkin projection in the inner product
of the finite volumes, weighted by the volume of each cell (particles: shell volumes; electrolyte: porosity times
cell width, i.e. the lithium content), P = (Psi' W Psi)^-1 Psi' W: then P A Psi is similar to a symmetric negative
semi-definite matrix and the reduced particle diffusion cannot be unstable. projection='euclid' gives P = Psi'
(the inner product of the POD itself), with no such guarantee.

The cell temperature is an input (it is measured, as in the paper): it sets D(T) and enters the algebraic equations
and the electrolyte flux; the thermal equation of the model is not integrated.

Implementation: the nonlinear part is one casadi function of the full PyBaMM state y = (y_d, y_a) and the current,
o(y, I) = (g, f_e, j_n, j_p, V, LDP), with its sparse Jacobian (the finite-volume stencils are local, so it is cheap);
y_d = e0(T) + E a is affine in the coefficients, so every derivative with respect to a follows by the chain rule
with the constant matrix E. (The graphite OCP of the set is a B-spline interpolant, which casadi cannot expand into
scalar expressions: hence this split rather than one expanded function of a.) All derivatives are exact (algorithmic
differentiation), no finite differences.

Time stepping: implicit Euler on the reduced DAE, (a, y_a) solved together by Newton at every step, with the mean
current of the step; `substeps` steps per sample period.
"""
import time

import casadi
import numpy as np
import pybamm

from . import cells

pybamm.set_logging_level('ERROR')
FIELDS = ('cn', 'cp', 'ce')
F = 96485.33212
TOL = 1e-9                # largest residual of the step equations accepted (scaled units)
CE_FLOOR = 1e-4           # floor of the electrolyte concentration in the algebraic equations [c_e0]


def load_pods(path):
    """POD bases {field: POD} stored in an observer checkpoint (results/<set>/<model>_s<seed>.pt)."""
    import torch
    from .pod import POD
    s = torch.load(path, map_location='cpu', weights_only=False)
    return {f: POD(state=s['pods'][f]) for f in FIELDS}


def particle_operator(edges, radius):
    """Finite-volume operator of spherical diffusion with unit diffusivity on a radial mesh (edges in [0, 1]), and the
    surface input: dc/dt = D A c + b j, c the concentration of the cells, j [A/m2] the outward interfacial current
    density, b without the 1 / (F c_max) factor. Same discretisation as PyBaMM (fluxes on the faces, r^2 weights,
    cell volumes (r_+^3 - r_-^3) / 3; checked against its right-hand side to 1e-12). Returns A, b, cell volumes."""
    e = np.asarray(edges, float) * radius
    n = len(e) - 1
    nodes = 0.5 * (e[1:] + e[:-1])
    vol = (e[1:] ** 3 - e[:-1] ** 3) / 3.0
    A = np.zeros((n, n))
    for i in range(n - 1):                                   # interior face between cells i and i + 1
        g = e[i + 1] ** 2 / (nodes[i + 1] - nodes[i])
        A[i, i] -= g / vol[i]
        A[i, i + 1] += g / vol[i]
        A[i + 1, i + 1] -= g / vol[i + 1]
        A[i + 1, i] += g / vol[i + 1]
    b = np.zeros(n)
    b[-1] = -e[-1] ** 2 / vol[-1]                            # outward flux j / F at r = R
    return A, b, vol


def arrhenius(p, key):
    """D(T) [m2/s] of a solid diffusivity that does not depend on the stoichiometry: log D linear in 1/T, fitted on
    two evaluations of the PyBaMM function and checked on two more."""
    f = p[key]
    ev = lambda s, T: float(p.evaluate(f(pybamm.Scalar(s), pybamm.Scalar(T))))
    T1, T2 = 263.15, 333.15
    slope = (np.log(ev(0.5, T2)) - np.log(ev(0.5, T1))) / (1 / T2 - 1 / T1)
    D1 = ev(0.5, T1)
    D = lambda T: D1 * np.exp(slope * (1 / T - 1 / T1))
    for s, T in ((0.1, 298.15), (0.9, 283.15)):
        if abs(D(T) / ev(s, T) - 1) > 1e-9:
            raise ValueError('%s depends on the stoichiometry or is not Arrhenius: not a linear diffusion' % key)
    return D


class PODROM:
    """POD-Galerkin model of the DFN model of the set `name` at the ambient temperature T_C, with the POD bases
    `pods` ({'cn', 'cp', 'ce': POD}) and the mesh of a stored trajectory `d` (n_x, r_edges_n, r_edges_p).

    model, values: the function that builds the PyBaMM model and its parameter values (default: srcs/cells, the
    model of the paper); theta: names of parameters left as inputs (none in the paper), set with set_theta; every output
    then also has its exact derivative with respect to them (keys *_th of evaluate, and the step map)."""

    def __init__(self, name, T_C, pods, d, projection='mass', model=None, values=None, theta=()):
        p = (cells.parameters(name, T_C) if values is None else values).copy()
        self.theta_names = tuple(theta)
        self.theta = np.array([float(p[k]) for k in theta])          # current values (start: those of p)
        self.theta_ref = self.theta.copy()
        eps_s0 = {'n': float(p['Negative electrode active material volume fraction']),
                  'p': float(p['Positive electrode active material volume fraction'])}
        for k in theta:
            p[k] = '[input]'
        p['Current function [A]'] = '[input]'
        sim = pybamm.Simulation((model or cells.model)(), parameter_values=p)
        if theta:
            sim.build()
        else:
            sim.build(initial_soc=0.5)
        m = sim.built_model
        self.params = p
        self.info = info = cells.info(name)
        self.pods, self.projection = pods, projection
        self.n_x = n_x = np.asarray(d['n_x'])
        self.sizes = [pods[f].r for f in FIELDS]
        self.n_a = n_a = sum(self.sizes)
        self.blocks = np.split(np.arange(n_a), np.cumsum(self.sizes)[:-1])
        self.D = {'n': arrhenius(p, 'Negative particle diffusivity [m2.s-1]'),
                  'p': arrhenius(p, 'Positive particle diffusivity [m2.s-1]')}
        eps = np.repeat([float(p[k]) for k in ('Negative electrode porosity', 'Separator porosity',
                                               'Positive electrode porosity')], n_x)
        L = [float(p[k]) for k in ('Negative electrode thickness [m]', 'Separator thickness [m]',
                                   'Positive electrode thickness [m]')]
        self.eps, self.dx, self.L = eps, np.repeat(np.divide(L, n_x), n_x), L
        self.eps_s = eps_s0
        slices = {v.name: v_sl[0] for v, v_sl in m.y_slices.items()}
        num = lambda q: float(q.evaluate()) if isinstance(q, pybamm.Symbol) else float(q)
        scaling = {v.name: (num(v.reference), num(v.scale)) for v in m.y_slices}
        self.n_diff, self.n_alg = nd, na = m.concatenated_rhs.size, m.concatenated_algebraic.size

        # --- offline: projectors and the reduced particle operators -------------------------------------------
        self.P, self.W, self.K, self.k, self.Bt = {}, {}, {}, {}, {}
        for e, f, edges, R in (('n', 'cn', d['r_edges_n'], float(p['Negative particle radius [m]'])),
                               ('p', 'cp', d['r_edges_p'], float(p['Positive particle radius [m]']))):
            A, b, vol = particle_operator(edges, R)
            nx = n_x[0] if e == 'n' else n_x[2]
            Afull = np.kron(np.eye(nx), A)
            Bfull = np.kron(np.eye(nx), b[:, None]) / (F * info['c_%s_max' % e])     # (nx * nr, nx)
            self.W[f] = np.tile(vol, nx)
            self.P[f] = self.projector(pods[f].modes, self.W[f] if projection == 'mass' else None)
            self.K[e] = self.P[f] @ Afull @ pods[f].modes
            self.k[e] = self.P[f] @ Afull @ pods[f].mean
            self.Bt[e] = self.P[f] @ Bfull
            setattr(self, 'A_' + e, Afull)
            setattr(self, 'B_' + e, Bfull)
        self.W['ce'] = eps * self.dx
        self.P['ce'] = self.projector(pods['ce'].modes, self.W['ce'] if projection == 'mass' else None)

        # --- affine map y_d = e0 + E a + eT T_K ------------------------------------------------------------------
        self.E, self.e0, self.eT = np.zeros((nd, n_a)), np.zeros(nd), np.zeros(nd)
        for f, b, name, unit in (('cn', self.blocks[0], 'Negative particle concentration [mol.m-3]',
                                  np.full(len(pods['cn'].mean), info['c_n_max'])),
                                 ('cp', self.blocks[1], 'Positive particle concentration [mol.m-3]',
                                  np.full(len(pods['cp'].mean), info['c_p_max'])),
                                 ('ce', self.blocks[2], 'Porosity times concentration [mol.m-3]', eps * info['c_e0'])):
            sl, (ref, scale) = slices[name], scaling[name]
            self.E[sl, b[0]:b[-1] + 1] = (unit / scale)[:, None] * pods[f].modes
            self.e0[sl] = (unit * pods[f].mean - ref) / scale
        sl, (ref, scale) = slices['Volume-averaged cell temperature [K]'], scaling['Volume-averaged cell temperature [K]']
        self.eT[sl], self.e0[sl] = 1.0 / scale, -ref / scale
        s_e, (_, scale_e) = slices['Porosity times concentration [mol.m-3]'], scaling['Porosity times concentration [mol.m-3]']
        self.s_e = s_e
        self.e_floor = CE_FLOOR * eps * info['c_e0'] / scale_e
        Pe = self.P['ce'] * (scale_e / (eps * info['c_e0']))[None, :]          # projection of d(y_e)/dt on the modes

        # --- the nonlinear part: o(y, I) and its sparse Jacobian -----------------------------------------------------
        y = casadi.MX.sym('y', nd + na)
        I, t = casadi.MX.sym('I'), casadi.MX.sym('t')
        th = casadi.MX.sym('th', len(theta))
        inputs = {'Current function [A]': I, **{k: th[j] for j, k in enumerate(theta)}}
        rhs = m.concatenated_rhs.to_casadi(t, y, inputs=inputs)
        var = lambda k: m.variables[k].to_casadi(t, y, inputs=inputs)
        o = casadi.vertcat(m.concatenated_algebraic.to_casadi(t, y, inputs=inputs),            # 0 .. na
                           rhs[s_e.start:s_e.stop],                                                # f_e (scaled)
                           var('Negative electrode interfacial current density [A.m-2]'),
                           var('Positive electrode interfacial current density [A.m-2]'),
                           var('Voltage [V]'),
                           var('Negative electrode surface potential difference [V]')[-1])
        o = casadi.substitute(o, t, casadi.DM(0.0))
        self.n_e = s_e.stop - s_e.start
        self.idx = dict(g=slice(0, na), fe=slice(na, na + self.n_e),
                        jn=slice(na + self.n_e, na + self.n_e + n_x[0]),
                        jp=slice(na + self.n_e + n_x[0], na + self.n_e + n_x[0] + n_x[2]),
                        V=na + self.n_e + n_x[0] + n_x[2], ldp=na + self.n_e + n_x[0] + n_x[2] + 1)
        self.out = casadi.Function('o', [y, I, th], [o])
        self.out_jac = casadi.Function('Jo', [y, I, th], [o, casadi.jacobian(o, casadi.vertcat(y, th))])
        self.full_rhs = casadi.Function('f', [y, I, th], [casadi.substitute(rhs, t, casadi.DM(0.0))])
        self.Pe = Pe
        # the reduced right-hand side is linear in (a, j_n, j_p, f_e): fa = Dn (K a_n + k_n) + Bt_n j_n, ...
        m.events = []                    # the initial state only gives a first guess of the potentials
        rest = sim.solve([0, 1], inputs={'Current function [A]': 0.0,
                                         **{k: v for k, v in zip(theta, self.theta)}})
        self.ya_rest = np.asarray(rest.y[:, 0]).ravel()[nd:]
        self.stats = dict(steps=0, iterations=0, fallback=0, failed=0, t_model=0.0, t_linalg=0.0)

    def set_theta(self, values):
        """Values of the parameters left as inputs (order of theta)."""
        self.theta = np.asarray(values, float)

    @staticmethod
    def projector(modes, w):
        """Galerkin projector on the modes: (Psi' W Psi)^-1 Psi' W, or Psi' when w is None."""
        return modes.T.copy() if w is None else np.linalg.solve(modes.T @ (w[:, None] * modes), modes.T * w)

    # --- inputs, fields --------------------------------------------------------------------------------------------
    def inputs(self, T_C, I):
        """Input vector of an instant: temperature [K], current [A], D_n(T), D_p(T)."""
        TK = T_C + 273.15
        return np.array([TK, I, self.D['n'](TK), self.D['p'](TK)])

    def encode(self, d, k):
        """POD coefficients of sample k of a trajectory (its DFN fields)."""
        return np.concatenate([self.pods[f].encode(np.asarray(d[f][k], float).ravel()) for f in FIELDS])

    def decode(self, A, like=None):
        """Fields {'cn', 'cp', 'ce'} from coefficients (samples, n_a); shaped like trajectory `like` when given."""
        A = np.atleast_2d(A)
        out = {f: self.pods[f].decode(A[:, b]) for f, b in zip(FIELDS, self.blocks)}
        if like is not None:
            out = {f: v.reshape((len(A),) + like[f].shape[1:]) for f, v in out.items()}
        return out

    def ystate(self, a, ya, u):
        """Full PyBaMM state; the electrolyte is floored at CE_FLOOR c_e0 (as srcs/potentials.admissible): in a
        discharge at 2C and -10 C the DFN electrolyte runs out locally (c_e ~ 1e-9 c_e0), which nine modes cannot
        follow, and below zero the kinetics are not defined."""
        yd = self.e0 + self.E @ a + self.eT * u[0]
        e = yd[self.s_e]
        self._floored = e < self.e_floor
        yd[self.s_e] = np.maximum(e, self.e_floor)
        return np.r_[yd, ya]

    # --- model evaluations -----------------------------------------------------------------------------------------
    def evaluate(self, a, ya, u, jac=True):
        """Outputs o and, with jac, their derivatives with respect to a and y_a. Returns dict with
        g, fa (reduced rhs), V, ldp and, with jac, g_a, g_y, fa_a, fa_y, V_a, V_y, ldp_a, ldp_y."""
        t0 = time.perf_counter()
        y = self.ystate(a, ya, u)
        if jac:
            o, J = self.out_jac(y, u[1], self.theta)
            o, J = np.array(o).ravel(), J.sparse()
            n_th = len(self.theta)
            Jth = J[:, J.shape[1] - n_th:].toarray() if n_th else np.zeros((J.shape[0], 0))
            J = J[:, :J.shape[1] - n_th]
        else:
            o, J = np.array(self.out(y, u[1], self.theta)).ravel(), None
        self.stats['t_model'] += time.perf_counter() - t0
        ix, nd = self.idx, self.n_diff
        bn, bp = self.blocks[0], self.blocks[1]
        fa = np.concatenate([u[2] * (self.K['n'] @ a[bn] + self.k['n']) + self.Bt['n'] @ o[ix['jn']],
                             u[3] * (self.K['p'] @ a[bp] + self.k['p']) + self.Bt['p'] @ o[ix['jp']],
                             self.Pe @ o[ix['fe']]])
        out = dict(g=o[ix['g']], fa=fa, V=o[ix['V']], ldp=o[ix['ldp']])
        if jac:
            Ef = self.E
            if self._floored.any():                        # floored nodes do not move with a
                Ef = self.E.copy()
                Ef[np.flatnonzero(self._floored) + self.s_e.start] = 0.0
            Jd = (J[:, :nd] @ Ef)                          # d o / d a (dense, rows of o)
            Jy = J[:, nd:].toarray()
            Jd = np.asarray(Jd)
            M = np.zeros((self.n_a, J.shape[0]))           # fa = M o + diffusion
            M[bn[0]:bn[-1] + 1, ix['jn']] = self.Bt['n']
            M[bp[0]:bp[-1] + 1, ix['jp']] = self.Bt['p']
            M[self.blocks[2][0]:, ix['fe']] = self.Pe
            fa_a = M @ Jd
            fa_a[np.ix_(bn, bn)] += u[2] * self.K['n']
            fa_a[np.ix_(bp, bp)] += u[3] * self.K['p']
            out.update(g_a=Jd[ix['g']], g_y=Jy[ix['g']], fa_a=fa_a, fa_y=M @ Jy,
                       V_a=Jd[ix['V']], V_y=Jy[ix['V']], ldp_a=Jd[ix['ldp']], ldp_y=Jy[ix['ldp']],
                       g_th=Jth[ix['g']], fa_th=M @ Jth, V_th=Jth[ix['V']], ldp_th=Jth[ix['ldp']])
        return out

    def consistent(self, a, u, guess=None, iterations=50):
        """Algebraic variables (potentials) consistent with the coefficients a at the inputs u: Newton from the guess,
        then from the cell at rest, with a backtracking line search. None if it does not converge."""
        for g0 in ((guess,) if guess is not None else ()) + (self.ya_rest,):
            ya = np.array(g0, float)
            ok = False
            for _ in range(iterations):
                ev = self.evaluate(a, ya, u)
                r = ev['g']
                if not np.all(np.isfinite(r)):
                    break
                n = np.abs(r).max()
                if n <= TOL:
                    ok = True
                    break
                try:
                    dy = np.linalg.solve(ev['g_y'], -r)
                except np.linalg.LinAlgError:
                    break
                s = 1.0
                while s > 1e-6:
                    r1 = self.evaluate(a, ya + s * dy, u, jac=False)['g']
                    if np.all(np.isfinite(r1)) and np.abs(r1).max() < (1 - 0.1 * s) * n:
                        break
                    s /= 2
                else:
                    break
                ya = ya + s * dy
            if ok:
                return ya
        return None

    def step(self, a0, ya0, u1, dt, iterations=30, theta=1.0):
        """One step of the theta method from (a0, ya0) over dt with the inputs u1 (constant over the step):
        R(a1, y1) = (a1 - a0 - dt (theta fa(a1, y1) + (1 - theta) fa(a0, y0')), g(a1, y1)) = 0, y0' the potentials
        consistent with a0 at u1; theta = 1 is implicit Euler, theta = 1/2 the trapezoidal rule (second order).
        Newton with a backtracking line search. Returns (a1, ya1, F) with F = d a1 / d a0, the derivative of the step
        map from the implicit function theorem (exact), or None."""
        n_a = self.n_a
        a, ya = np.array(a0, float), np.array(ya0, float)
        self.stats['steps'] += 1
        f0, F0, G0 = 0.0, 0.0, 0.0
        if theta < 1:
            y0 = self.consistent(a0, u1, ya0)
            if y0 is None:
                self.stats['failed'] += 1
                return None
            ev0 = self.evaluate(a0, y0, u1)
            f0 = ev0['fa']
            gy_inv = np.linalg.solve(ev0['g_y'], np.c_[ev0['g_a'], ev0['g_th']])
            F0 = ev0['fa_a'] - ev0['fa_y'] @ gy_inv[:, :n_a]           # d fa(a0, y0'(a0)) / d a0
            G0 = ev0['fa_th'] - ev0['fa_y'] @ gy_inv[:, n_a:]          # d fa(a0, y0'(a0, th), th) / d th
            ya = y0

        last = {}

        def residual(a, ya, jac=True):
            ev = self.evaluate(a, ya, u1, jac)
            r = np.r_[a - a0 - dt * (theta * ev['fa'] + (1 - theta) * f0), ev['g']]
            if not jac:
                return r, None
            last['ev'] = ev
            J = np.block([[np.eye(n_a) - dt * theta * ev['fa_a'], -dt * theta * ev['fa_y']], [ev['g_a'], ev['g_y']]])
            return r, J

        r, J = residual(a, ya)
        for it in range(iterations):
            if not np.all(np.isfinite(r)):
                break
            n = np.abs(r).max()
            if n <= TOL:
                self.stats['iterations'] += it
                ev = last['ev']
                rhs = np.vstack([np.c_[np.eye(n_a) + dt * (1 - theta) * F0,
                                       dt * (theta * ev['fa_th'] + (1 - theta) * G0)],
                                 np.c_[np.zeros((self.n_alg, n_a)), -ev['g_th']]])
                dz = np.linalg.solve(J, rhs)[:n_a]
                self.last_G = dz[:, n_a:]                                   # d a1 / d theta
                return a, ya, dz[:, :n_a]
            t0 = time.perf_counter()
            try:
                dz = np.linalg.solve(J, -r)
            except np.linalg.LinAlgError:
                break
            self.stats['t_linalg'] += time.perf_counter() - t0
            s = 1.0
            while s > 1e-6:
                r1, _ = residual(a + s * dz[:n_a], ya + s * dz[n_a:], jac=False)
                if np.all(np.isfinite(r1)) and np.abs(r1).max() < (1 - 0.1 * s) * n:
                    break
                s /= 2
            else:
                break
            if s < 1:
                self.stats['fallback'] += 1
            a, ya = a + s * dz[:n_a], ya + s * dz[n_a:]
            r, J = residual(a, ya)
        self.stats['failed'] += 1
        return None

    def fallback(self, a, T1, I, dt):
        """Step that cannot fail, for where the full one does (electrolyte run out): the particles with a uniform
        interfacial current (single-particle model, implicit Euler, exact charge balance), the electrolyte held.
        Returns (a1, F) with F = d a1 / d a."""
        TK = T1 + 273.15
        p = self.params
        area = float(p['Electrode height [m]']) * float(p['Electrode width [m]'])
        eps = dict(self.eps_s)
        for j, k in enumerate(self.theta_names):
            if k.startswith('Negative electrode active'):
                eps['n'] = self.theta[j]
            elif k.startswith('Positive electrode active'):
                eps['p'] = self.theta[j]
        a1, F = np.array(a, float), np.eye(self.n_a)
        for e, b, sign, R, L in (('n', self.blocks[0], 1.0, 'Negative particle radius [m]', self.L[0]),
                                 ('p', self.blocks[1], -1.0, 'Positive particle radius [m]', self.L[2])):
            j = sign * I / (area * 3 * eps[e] / float(p[R]) * L)              # [A/m2], uniform over the electrode
            M = np.eye(len(b)) - dt * self.D[e](TK) * self.K[e]
            a1[b] = np.linalg.solve(M, a[b] + dt * (self.D[e](TK) * self.k[e] + self.Bt[e] @ np.full(self.Bt[e].shape[1], j)))
            F[np.ix_(b, b)] = np.linalg.inv(M)
        return a1, F

    def advance(self, a, ya, T0, T1, I, dt, substeps=1, theta=1.0, halvings=5):
        """From (a, ya) at the temperature T0 over dt with the mean current I, the temperature going linearly to T1:
        `substeps` steps, each halved recursively (up to `halvings` times) where Newton fails. Returns (a, ya, F)
        with F the derivative of the whole map, or None."""
        F = np.eye(self.n_a)
        G = np.zeros((self.n_a, len(self.theta)))
        pieces = [(j * dt / substeps, dt / substeps, 0) for j in range(substeps)]
        stack = list(reversed(pieces))
        while stack:
            t0, h, depth = stack.pop()
            Ts = T0 + (T1 - T0) * (t0 + h) / dt
            out = self.step(a, ya, self.inputs(Ts, I), h, theta=theta)
            if out is None:
                if depth >= halvings:
                    return None
                self.stats['halved'] = self.stats.get('halved', 0) + 1
                stack += [(t0 + h / 2, h / 2, depth + 1), (t0, h / 2, depth + 1)]
                continue
            a, ya, Fs = out
            F = Fs @ F
            G = Fs @ G + self.last_G
        self.adv_G = G                                                     # d a / d theta of the whole map
        return a, ya, F

    def run(self, a0, I, T, dt=10.0, substeps=1, I_now=None, theta=1.0):
        """Open-loop run from the coefficients a0: I[k] the mean current over (t_{k-1}, t_k] [A], T[k] the cell
        temperature at t_k [C], linear in between. Returns a dict with the coefficients (K, n_a), the terminal voltage
        and the LDP next to the separator (at the current I_now[k] of the sample time if given, else I[k]), the wall
        time of each sample and the sample where the run broke down (None if it did not)."""
        K = len(I)
        A = np.full((K, self.n_a), np.nan)
        V, ldp = np.full(K, np.nan), np.full(K, np.nan)
        u = self.inputs(T[0], I[0] if I_now is None else I_now[0])
        a = np.array(a0, float)
        ya = self.consistent(a, u)
        A[0] = a
        if ya is not None:
            ev = self.evaluate(a, ya, u, jac=False)
            V[0], ldp[0] = ev['V'], ev['ldp']
        wall = np.zeros(K)
        diverged = None
        for k in range(1, K):
            t0 = time.perf_counter()
            out = self.advance(a, ya, T[k - 1], T[k], I[k], dt, substeps, theta)
            wall[k] = time.perf_counter() - t0
            if out is None or not np.all(np.isfinite(out[0])):
                diverged = k
                break
            a, ya, _ = out
            A[k] = a
            if I_now is None:
                ev = self.evaluate(a, ya, self.inputs(T[k], I[k]), jac=False)
            else:
                un = self.inputs(T[k], I_now[k])
                yv = self.consistent(a, un, ya)
                ev = None if yv is None else self.evaluate(a, yv, un, jac=False)
            if ev is not None:
                V[k], ldp[k] = ev['V'], ev['ldp']
        return dict(a=A, V=V, ldp=ldp, wall=wall, diverged=diverged)
