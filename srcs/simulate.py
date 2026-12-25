"""
simulate.py
===========
One simulation of the Doyle-Fuller-Newman model (PyBaMM, thermal model of srcs/cells.py), sampled on the DT grid.

At every sample k (time t_k = k DT) it stores
    the signals a battery management system measures:
        I[k]   mean current over (t_{k-1}, t_k] [A], positive on discharge (0 at k = 0)
        V[k]   terminal voltage at t_k [V]
        T[k]   cell temperature at t_k [C] (the ambient one with an isothermal model)
    and the internal state at t_k, in dimensionless form:
        cn[k]  anode particle stoichiometry c_s,n / c_n,max, shape (x nodes, r nodes)
        cp[k]  cathode particle stoichiometry, same layout
        ce[k]  electrolyte concentration c_e / c_e0 across the cell (x nodes)
"""
import numpy as np
import pybamm
from scipy.interpolate import interp1d

from . import cells, protocols

pybamm.set_logging_level('ERROR')


def run(name, protocol, T_C, dt=protocols.DT, experiment=None):
    """Simulate a protocol for the set `name` at the ambient temperature T_C; returns a dict of arrays (see the module
    docstring), sampled every dt seconds. `experiment`, a pair (PyBaMM experiment, initial
    SOC), replaces the one of the protocol."""
    cell = cells.info(name)
    exp, soc0 = experiment or protocols.experiment(protocol, cell, dt)
    p = cells.parameters(name, T_C)
    sim = pybamm.Simulation(cells.model(), parameter_values=p, experiment=exp)
    sol = sim.solve(initial_soc=soc0)
    if len(sol.cycles) < len(exp.cycles):           # the solver stopped before the end (it still returns the steps
        sim = pybamm.Simulation(cells.model(), parameter_values=p, experiment=exp,      # done): once more with tighter
                                solver=pybamm.IDAKLUSolver(rtol=1e-8, atol=1e-10))      # tolerances (the 3C charge
        sol = sim.solve(initial_soc=soc0)                                               # from empty at -10 C)
        if len(sol.cycles) < len(exp.cycles):
            raise RuntimeError('the solver stops after %d of %d steps' % (len(sol.cycles), len(exp.cycles)))

    t = sol.t
    k = np.arange(int(np.floor(t[-1] / dt)) + 1)
    tk = k * dt
    at = lambda v: interp1d(t, v, axis=-1, assume_sorted=True)(tk)

    q = at(sol['Discharge capacity [A.h]'].entries) * 3600.0            # charge delivered since the start [C]
    T = at(sol['Volume-averaged cell temperature [K]'].entries) - 273.15
    I = np.r_[0.0, np.diff(q) / dt]
    cn = at(sol['Negative particle concentration [mol.m-3]'].entries) / cell['c_n_max']   # (r, x, k)
    cp = at(sol['Positive particle concentration [mol.m-3]'].entries) / cell['c_p_max']
    ce = at(sol['Electrolyte concentration [mol.m-3]'].entries) / cell['c_e0']            # (x, k)

    mesh = sim.mesh
    edges = lambda d: mesh[d].edges / mesh[d].edges[-1]
    f32 = lambda a: np.ascontiguousarray(a, dtype=np.float32)
    return dict(
        t=tk, I=I, V=at(sol['Voltage [V]'].entries), T=T,
        cn=f32(cn.transpose(2, 1, 0)), cp=f32(cp.transpose(2, 1, 0)), ce=f32(ce.T),
        r_edges_n=edges('negative particle'), r_edges_p=edges('positive particle'),
        x=np.concatenate([mesh[d].nodes for d in ('negative electrode', 'separator', 'positive electrode')]),
        n_x=np.array([len(mesh[d].nodes) for d in ('negative electrode', 'separator', 'positive electrode')]),
        window=np.array(cell['window']), capacity=cell['capacity'], soc0=soc0)
