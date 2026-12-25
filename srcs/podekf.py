"""
podekf.py
=========
Extended Kalman filter whose state is the POD coefficients of the DFN concentration fields (srcs/podrom.py): the whole
DFN state described by 26 numbers, the potentials following from the algebraic equations on the x nodes.

    state         x = a (26 POD coefficients), optionally with a voltage bias b (random walk): x = (a, b)
    prediction    one implicit Euler step of the POD-Galerkin model with the mean current of the period and the
                  measured temperature; its Jacobian F = d a_k / d a_{k-1} from the implicit function theorem applied
                  to the step equations R(a_k, y_k; a_{k-1}) = 0: dz/da_{k-1} = J^-1 [I; 0], J = dR/dz (exact,
                  algorithmic differentiation of the PyBaMM expressions; no finite differences)
    measurement   the terminal voltage at the sample time, h(a) = V(a, y(a), I, T) with y(a) the potentials solving
                  g(a, y) = 0 at the measured current: H = dV/da - dV/dy (dg/dy)^-1 dg/da (implicit function theorem)
    pseudo-meas.  (stacked with the voltage in one update) the lithium in the particles and the salt in the electrolyte,
                  both conserved by the DFN model and linear in a (exact rows of H): measured equal to the values of the cell (from its parameters), with
                  a small relative standard deviation li_sigma. The Galerkin projection does not conserve them exactly
                  (the uniform field is not in the span of the modes); the constraint also keeps the voltage
                  corrections from creating lithium
    tuning        P0 = diag(lambda_l), the POD eigenvalues of the kept modes (the spread of the coefficients over the
                  training snapshots); Q = q_scale * dt / q_tau * diag(sum of the discarded eigenvalues of each field /
                  modes of that field); R = sigma_v^2 (5 mV)
    update        iterated EKF (Gauss-Newton on the voltage) when the innovation exceeds `gate` standard deviations,
                  a plain EKF update otherwise: the first corrections from a wrong initial state are large and one
                  linearisation overshoots
    guard         a correction that would take the reconstructed stoichiometries out of (0, 1) (surface included) or
                  the electrolyte below zero is shortened until it does not (the algebraic equations have no solution
                  there)

The SOC (average of the electrodes) and the LDP next to the separator come with a standard deviation from P: the SOC is
linear in a, the LDP is linearised through the algebraic equations (implicit function theorem again).
"""
import time

import numpy as np

from . import podrom

FIELDS = podrom.FIELDS


class PODEKF:
    def __init__(self, rom, sigma_v=5e-3, q_scale=1.0, q_tau=3600.0, li_sigma=1e-4, bias=False, bias_sigma0=0.02,
                 bias_rw=1e-4, p0_scale=1.0, guard=True, theta=0.6, iterations=6, gate=3.0,
                 fallback=False, fallback_inflation=0.01):
        self.rom = rom
        self.fallback, self.fallback_inflation = fallback, fallback_inflation
        self.theta, self.iterations, self.gate = theta, iterations, gate
        self.sigma_v, self.li_sigma, self.guard = sigma_v, li_sigma, guard
        self.bias = bias
        n_a = rom.n_a
        self.n = n_a + (1 if bias else 0)
        lam = [rom.pods[f].energy for f in FIELDS]
        r = rom.sizes
        self.p0 = np.concatenate([l[:k] for l, k in zip(lam, r)]) * p0_scale
        self.q_rate = q_scale / q_tau * np.concatenate([np.full(k, l[k:].sum() / k) for l, k in zip(lam, r)])  # per s
        if bias:
            self.p0 = np.r_[self.p0, bias_sigma0 ** 2]
            self.q_rate = np.r_[self.q_rate, bias_rw ** 2 / 3600.0]               # V^2 per s
        self.rows = self.lithium_rows()
        self.li_ref = np.array([r[2] for r in self.rows]) if li_sigma else np.zeros(0)
        self.R_li = (li_sigma * self.li_ref) ** 2 if li_sigma else np.zeros(0)
        self.g_soc, self.c_soc = None, None

    # --- linear functionals of the state -------------------------------------------------------------------------------
    def lithium_rows(self):
        """Rows (h, c, ref) with h @ a + c the lithium of the particles and the salt of the electrolyte [mol/m2] and
        ref their value for the cell (particles: from the stoichiometric window at full charge; electrolyte: c_e0)."""
        rom, info = self.rom, self.rom.info
        out = []
        h = np.zeros(rom.n_a)
        c = 0.0
        eps_s = rom.eps_s
        for e, f, b, nx, L in (('n', 'cn', rom.blocks[0], rom.n_x[0], rom.L[0]),
                               ('p', 'cp', rom.blocks[1], rom.n_x[2], rom.L[2])):
            vol = rom.W[f][:len(rom.W[f]) // nx]
            w = eps_s[e] * info['c_%s_max' % e] * np.kron(np.full(nx, L / nx), vol / vol.sum())
            he = np.zeros(rom.n_a)
            he[b] = rom.pods[f].modes.T @ w
            h += he
            c += w @ rom.pods[f].mean
        x0, x100, y100, y0 = info['window']
        ref = (eps_s['n'] * rom.L[0] * info['c_n_max'] * x100 + eps_s['p'] * rom.L[2] * info['c_p_max'] * y100)
        out.append((h, c, ref))
        w = rom.eps * rom.dx * info['c_e0']
        h = np.zeros(rom.n_a)
        h[rom.blocks[2]] = rom.pods['ce'].modes.T @ w
        out.append((h, w @ rom.pods['ce'].mean, w.sum()))
        return out

    def soc_map(self, d):
        """(g, c): SOC (average of the two electrodes) = g @ a + c, from the window and the radial mesh of d."""
        rom = self.rom
        x0, x100, y100, y0 = d['window']
        g = np.zeros(rom.n_a)
        c = 0.0
        for f, b, edges, lo, span in (('cn', rom.blocks[0], d['r_edges_n'], x0, x100 - x0),
                                      ('cp', rom.blocks[1], d['r_edges_p'], y0, y100 - y0)):
            w = np.diff(np.asarray(edges) ** 3)
            nx = d[f].shape[1]
            wv = np.tile(w, nx) / (nx * w.sum())
            g[b] = 0.5 * rom.pods[f].modes.T @ wv / span
            c += 0.5 * (rom.pods[f].mean @ wv - lo) / span
        return g, c

    def equilibrium(self, d, soc):
        """Coefficients of the cell at rest at the given SOC (uniform stoichiometries on the window, c_e = c_e0)."""
        x0, x100, y100, y0 = d['window']
        fields = dict(cn=np.full(d['cn'].shape[1:], x0 + soc * (x100 - x0)),
                      cp=np.full(d['cp'].shape[1:], y0 - soc * (y0 - y100)),
                      ce=np.ones(d['ce'].shape[1:]))
        return self.rom.encode(fields, slice(None))

    # --- guard -----------------------------------------------------------------------------------------------------------
    def admissible(self, a, eps=1e-4):
        f = self.rom.decode(a)
        for k, nrad in (('cn', len(self.rom.W['cn']) // self.rom.n_x[0]), ('cp', len(self.rom.W['cp']) // self.rom.n_x[2])):
            c = f[k].reshape(-1, nrad)
            surf = 1.5 * c[:, -1] - 0.5 * c[:, -2]
            if c.min() <= eps or c.max() >= 1 - eps or surf.min() <= eps or surf.max() >= 1 - eps:
                return False
        return f['ce'].min() > 1e-3

    # --- the filter ---------------------------------------------------------------------------------------------------
    def measure(self, x, ya, u):
        """Measurement vector (voltage, then the lithium of the particles and the salt of the electrolyte if
        li_sigma) and its Jacobian with respect to the state."""
        n_a = self.rom.n_a
        ev = self.rom.evaluate(x[:n_a], ya, u)
        H = np.zeros((1 + len(self.li_ref), self.n))
        H[0, :n_a] = self.output_gradient(ev, 'V')
        h = [ev['V']]
        if self.bias:
            H[0, n_a] = 1.0
            h[0] += x[n_a]
        for j, (hl, cl, _) in enumerate(self.rows[:len(self.li_ref)]):
            H[1 + j, :n_a] = hl
            h.append(hl @ x[:n_a] + cl)
        return np.array(h), H

    def output_gradient(self, ev, key):
        """d(output)/da through the algebraic equations: o_a - o_y g_y^-1 g_a."""
        return ev[key + '_a'] - ev[key + '_y'] @ np.linalg.solve(ev['g_y'], ev['g_a'])

    def run(self, d, x0, P0=None, dt=10.0, substeps=1, update=True):
        """Filter over a trajectory d (data/<set>/test layout: I, T the 10 s means, I_meas, V_meas at the sample
        time). x0: initial state (coefficients, plus the bias if any); P0: initial covariance (default diag(p0)).
        Returns a dict of series: x (posterior), soc, soc_sigma, ldp, ldp_sigma, V_pred (prior voltage), innov, nis,
        wall time per sample, and counters."""
        rom = self.rom
        n_a, n = rom.n_a, self.n
        K = len(d['t'])
        g_soc, c_soc = self.soc_map(d)
        x = np.array(x0, float)
        P = np.diag(self.p0) if P0 is None else np.array(P0, float)
        out = {k: np.full(K, np.nan) for k in ('soc', 'soc_sigma', 'ldp', 'ldp_sigma', 'V_pred', 'innov', 'nis', 'wall',
                                               'S')}
        out['t_model'], out['t_ldp'] = np.zeros(K), np.zeros(K)     # time of the model step and of the LDP [s]
        X = np.full((K, n), np.nan)
        PD = np.full((K, n), np.nan)
        stats = dict(predict_fail=0, measure_fail=0, guard=0, ldp_fail=0, iterated=0)
        I, T = np.asarray(d['I'], float), np.asarray(d['T'], float)
        Im, Vm = np.asarray(d['I_meas'], float), np.asarray(d['V_meas'], float)
        ya = rom.consistent(x[:n_a], rom.inputs(T[0], Im[0]))
        if ya is None:
            ya = rom.ya_rest.copy()
        for k in range(K):
            t0 = time.perf_counter()
            # ---- prediction -------------------------------------------------------------------------------------
            if k > 0:
                Fm = np.eye(n)
                tm = time.perf_counter()
                st = rom.advance(x[:n_a], ya, T[k - 1], T[k], I[k], dt, substeps, self.theta)
                out['t_model'][k] = time.perf_counter() - tm
                ok = st is not None
                if ok:
                    a, ya, Fm[:n_a, :n_a] = st
                if not ok and self.fallback:                   # electrolyte run out: charge-conserving step,
                    a, Fm[:n_a, :n_a] = rom.fallback(x[:n_a], T[k], I[k], dt)     # electrolyte held, its
                    be = rom.blocks[2]                                            # variance inflated
                    P[be, be] += self.p0[be] * self.fallback_inflation
                    ok = True
                    stats['predict_fail'] += 1
                if ok:
                    x = np.r_[a, x[n_a:]]
                    P = Fm @ P @ Fm.T
                else:
                    stats['predict_fail'] += 1                 # keep the state, only grow the covariance
                P = P + np.diag(self.q_rate * dt)
            # ---- voltage update -----------------------------------------------------------------------------------
            um = rom.inputs(T[k], Im[k])
            ym = rom.consistent(x[:n_a], um, ya)
            if ym is not None and update:
                xp, xi, yi = x.copy(), x.copy(), ym
                Rm = np.diag(np.r_[self.sigma_v ** 2, self.R_li])
                y_obs = np.r_[Vm[k], self.li_ref]
                for it in range(self.iterations):
                    hm, Hm = self.measure(xi, yi, um)
                    S = Hm @ P @ Hm.T + Rm
                    Kg = np.linalg.solve(S, Hm @ P).T                 # P H' S^-1 (S symmetric)
                    nu = y_obs - hm
                    if it == 0:
                        out['V_pred'][k], out['innov'][k] = hm[0], nu[0]
                        out['nis'][k], out['S'][k] = nu[0] ** 2 / S[0, 0], S[0, 0]
                    dx = Kg @ (nu - Hm @ (xp - xi))                  # iterated EKF (Gauss-Newton) correction
                    if self.guard:
                        s = 1.0
                        while s > 1e-3 and not self.admissible(xp[:n_a] + s * dx[:n_a]):
                            s /= 2
                        if s < 1:
                            stats['guard'] += 1
                        dx = s * dx
                    xn = xp + dx
                    if it == 0 and nu[0] ** 2 <= self.gate ** 2 * S[0, 0]:   # small innovation: plain EKF update
                        xi = xn
                        break
                    if np.abs(xn - xi).max() < 1e-6:
                        xi = xn
                        break
                    yn = rom.consistent(xn[:n_a], um, yi)
                    if yn is None:
                        break
                    stats['iterated'] += 1
                    xi, yi = xn, yn
                x = xi
                IKH = np.eye(n) - Kg @ Hm
                P = IKH @ P @ IKH.T + Kg @ Rm @ Kg.T
            elif ym is None:
                stats['measure_fail'] += 1
            P = 0.5 * (P + P.T)
            # ---- outputs -------------------------------------------------------------------------------------------
            tl = time.perf_counter()
            ya_post = rom.consistent(x[:n_a], um, ym if ym is not None else ya)
            if ya_post is not None:
                ya = ya_post
                ev = rom.evaluate(x[:n_a], ya_post, um)
                L = np.zeros(n)
                L[:n_a] = self.output_gradient(ev, 'ldp')
                out['ldp'][k] = ev['ldp']
                out['ldp_sigma'][k] = np.sqrt(max(L @ P @ L, 0.0))
            else:
                stats['ldp_fail'] += 1
            out['t_ldp'][k] = time.perf_counter() - tl
            out['soc'][k] = g_soc @ x[:n_a] + c_soc
            out['soc_sigma'][k] = np.sqrt(max(g_soc @ P[:n_a, :n_a] @ g_soc, 0.0))
            X[k] = x
            PD[k] = np.diag(P)
            out['wall'][k] = time.perf_counter() - t0
        out['x'], out['P_diag'] = X, PD
        out['P_end'] = P
        out.update(stats)
        return out


class PODUKF(PODEKF):
    """Unscented Kalman filter on the same state, model, noises and pseudo-measurements as PODEKF (no voltage
    bias). Scaled unscented transform with 2n+1 sigma points (n = 26): every sigma point is stepped
    with the POD-Galerkin model and gives its voltage through the algebraic equations, so no Jacobian is used.

    alpha: spread of the sigma points, alpha*sqrt(n) standard deviations from the mean (default 0.4: about 2).
    A pair of sigma points (+/- the same column) that would leave the admissible region, or for which the algebraic
    equations have no solution, is pulled towards the mean by halving (both points together, so the mean is kept);
    the count is in stats['shrunk']. A sigma point whose model step fails takes the charge-conserving fallback step."""

    def __init__(self, rom, alpha=0.4, beta=2.0, kappa=0.0, **kw):
        super().__init__(rom, bias=False, **kw)
        n = self.n
        self.lam = alpha ** 2 * (n + kappa) - n
        self.Wm = np.full(2 * n + 1, 0.5 / (n + self.lam))
        self.Wc = self.Wm.copy()
        self.Wm[0] = self.lam / (n + self.lam)
        self.Wc[0] = self.Wm[0] + 1 - alpha ** 2 + beta

    def sigma(self, x, P, u, ya, stats):
        """Sigma points of (x, P) and, if u is given, the consistent potentials of each (None: not needed)."""
        n = self.n
        try:
            Lc = np.linalg.cholesky((n + self.lam) * P)
        except np.linalg.LinAlgError:
            w, V = np.linalg.eigh(0.5 * (P + P.T))
            Lc = V * np.sqrt(np.clip(w, 0, None) * (n + self.lam))
        X = np.tile(x, (2 * n + 1, 1))
        Y = [ya] * (2 * n + 1)
        if u is not None:
            Y[0] = self.rom.consistent(x, u, ya)
        for j in range(n):
            s = 1.0
            for _ in range(8):
                ok = True
                pair = []
                for sgn in (1, -1):
                    xs = x + sgn * s * Lc[:, j]
                    ys = None
                    if not self.admissible(xs):
                        ok = False
                        break
                    if u is not None:
                        ys = self.rom.consistent(xs, u, ya)
                        if ys is None:
                            ok = False
                            break
                    pair.append((xs, ys))
                if ok:
                    break
                s /= 2
            if not ok:                                         # collapse the pair to the mean
                pair = [(x.copy(), Y[0]), (x.copy(), Y[0])]
            if s < 1 or not ok:
                stats['shrunk'] += 1
            (X[1 + j], Y[1 + j]), (X[1 + n + j], Y[1 + n + j]) = pair
        return X, Y

    def moments(self, Z, z=None):
        m = self.Wm @ Z if z is None else z
        D = Z - m
        return m, (self.Wc[:, None] * D).T @ D, D

    def run(self, d, x0, P0=None, dt=10.0, substeps=1, update=True):
        rom = self.rom
        n = self.n
        K = len(d['t'])
        g_soc, c_soc = self.soc_map(d)
        x = np.array(x0, float)
        P = np.diag(self.p0) if P0 is None else np.array(P0, float)
        out = {k: np.full(K, np.nan) for k in ('soc', 'soc_sigma', 'ldp', 'ldp_sigma', 'V_pred', 'innov', 'nis', 'wall',
                                               'S')}
        out['t_model'], out['t_ldp'] = np.zeros(K), np.zeros(K)     # time of the model step and of the LDP [s]
        X_out = np.full((K, n), np.nan)
        stats = dict(predict_fail=0, measure_fail=0, guard=0, ldp_fail=0, iterated=0, shrunk=0)
        I, T = np.asarray(d['I'], float), np.asarray(d['T'], float)
        Im, Vm = np.asarray(d['I_meas'], float), np.asarray(d['V_meas'], float)
        ya = rom.consistent(x, rom.inputs(T[0], Im[0]))
        if ya is None:
            ya = rom.ya_rest.copy()
        Rm = np.diag(np.r_[self.sigma_v ** 2, self.R_li])
        H_li = np.array([r[0] for r in self.rows])
        c_li = np.array([r[1] for r in self.rows])
        for k in range(K):
            t0 = time.perf_counter()
            # ---- prediction: every sigma point through the model step ---------------------------------------------
            if k > 0:
                Xs, Ys = self.sigma(x, P, None, ya, stats)
                tm = time.perf_counter()
                for i in range(len(Xs)):
                    st = rom.advance(Xs[i], ya, T[k - 1], T[k], I[k], dt, substeps, self.theta)
                    if st is None:
                        Xs[i] = rom.fallback(Xs[i], T[k], I[k], dt)[0]
                        stats['predict_fail'] += 1
                    else:
                        Xs[i] = st[0]
                        if i == 0:
                            ya = st[1]
                out['t_model'][k] = time.perf_counter() - tm
                x, P, _ = self.moments(Xs)
                P = P + np.diag(self.q_rate * dt)
            # ---- update: voltage of each sigma point through the algebraic equations -------------------------------
            um = rom.inputs(T[k], Im[k])
            Xs, Ys = self.sigma(x, P, um, ya, stats)
            if Ys[0] is not None and update:
                Z = np.array([np.r_[rom.evaluate(Xs[i], Ys[i], um, jac=False)['V'], H_li @ Xs[i] + c_li]
                              for i in range(len(Xs))])
                zm, S, Dz = self.moments(Z)
                S = S + Rm
                C = (self.Wc[:, None] * (Xs - x)).T @ Dz
                Kg = np.linalg.solve(S, C.T).T
                nu = np.r_[Vm[k], self.li_ref] - zm
                out['V_pred'][k], out['innov'][k] = zm[0], nu[0]
                out['nis'][k], out['S'][k] = nu[0] ** 2 / S[0, 0], S[0, 0]
                dx = Kg @ nu
                s = 1.0
                while s > 1e-3 and not self.admissible(x + s * dx):
                    s /= 2
                if s < 1:
                    stats['guard'] += 1
                x = x + s * dx
                P = P - Kg @ S @ Kg.T
                P = 0.5 * (P + P.T)
            elif Ys[0] is None:
                stats['measure_fail'] += 1
            # ---- outputs: SOC linear, LDP through the sigma points of the posterior --------------------------------
            tl = time.perf_counter()
            yp = rom.consistent(x, um, Ys[0] if Ys[0] is not None else ya)
            if yp is not None:
                ya = yp
                Xs, Ys = self.sigma(x, P, um, ya, stats)
                L = np.array([rom.evaluate(Xs[i], Ys[i], um, jac=False)['ldp'] for i in range(len(Xs))])
                out['ldp'][k] = rom.evaluate(x, yp, um, jac=False)['ldp']
                out['ldp_sigma'][k] = np.sqrt(max(self.moments(L[:, None], np.array([out['ldp'][k]]))[1][0, 0], 0.0))
            else:
                stats['ldp_fail'] += 1
            out['t_ldp'][k] = time.perf_counter() - tl
            out['soc'][k] = g_soc @ x + c_soc
            out['soc_sigma'][k] = np.sqrt(max(g_soc @ P @ g_soc, 0.0))
            X_out[k] = x
            out['wall'][k] = time.perf_counter() - t0
        out['x'], out['P_end'] = X_out, P
        out.update(stats)
        return out
