"""
cells.py
========
The literature parameter sets, at a given ambient temperature, and the stoichiometric window of each electrode.

The DFN model of the study has a lumped thermal model: one temperature for the
whole cell, heated by the reaction, ohmic and mixing losses and cooled to the ambient through the surface of the cell
with the heat transfer coefficient HEAT_TRANSFER, about that of forced air in a pack. The temperature a battery
management system reads is then a dynamic signal. model() is the DFN model every simulation and every algebraic
solve uses.
"""
import pybamm

SETS = ('OKane2022', 'Mohtat2020', 'Ai2020', 'Prada2013')
THERMAL = 'lumped'                  # PyBaMM option 'thermal'; 'isothermal' switches it off
HEAT_TRANSFER = 25.0                # [W.m-2.K-1] total heat transfer coefficient to the ambient


def model():
    """The DFN model of the study (PyBaMM), with the thermal model THERMAL."""
    return pybamm.lithium_ion.DFN({'thermal': THERMAL})


def parameters(name, T_C):
    """PyBaMM parameter values of the set `name`, with ambient and initial temperature T_C degrees Celsius."""
    p = pybamm.ParameterValues(name)
    if name == 'Ai2020':
        # the electrolyte diffusivity of this set is given in cm2/s although labelled m2/s
        D = p['Electrolyte diffusivity [m2.s-1]']
        p['Electrolyte diffusivity [m2.s-1]'] = lambda c_e, T: 1e-4 * D(c_e, T)
    T = 273.15 + T_C
    p.update({'Ambient temperature [K]': T, 'Initial temperature [K]': T,
              'Total heat transfer coefficient [W.m-2.K-1]': HEAT_TRANSFER})
    return p


def window(p):
    """Stoichiometries (x0, x100, y100, y0): anode and cathode at 0 % and 100 % state of charge."""
    return tuple(float(v) for v in pybamm.lithium_ion.get_min_max_stoichiometries(p))


def info(name):
    """Constants of a set; the stoichiometric window, which defines the state of charge, is taken at 25 C."""
    p = parameters(name, 25.0)
    return dict(name=name,
                window=window(p),
                capacity=float(p['Nominal cell capacity [A.h]']),
                v_min=float(p['Lower voltage cut-off [V]']),
                v_max=float(p['Upper voltage cut-off [V]']),
                c_n_max=float(p['Maximum concentration in negative electrode [mol.m-3]']),
                c_p_max=float(p['Maximum concentration in positive electrode [mol.m-3]']),
                c_e0=float(p['Initial concentration in electrolyte [mol.m-3]']))
