"""
protocols.py
============
The operating conditions: which current profile, at which temperature, and whether the network may see it.

    training     at -10, 0, 25 and 50 C: 6 laboratory tests (LAB); cycles at other discharge / charge rates (charge up to
                 3C), cycles from part charge, a multi-stage fast charge and 6 random-pulse tests (EXTRA); a partial
                 cycling and 3 short-step cycles (DYNAMIC)
    validation   2 more constant-current cycles, 3 random-pulse tests and one short-step cycle, with seeds that are not
                 those of training, at the same temperatures: selection of the checkpoint
    calibration  the WLTP class 3 drive cycle, absent from training and test, at the training temperatures, from 90 % and
                 from full charge with a CC-CV charge at 2C: calibration of the confidence bands (scripts/band.py,
                 scripts/ldp.py)
    test         the DST, UDDS and US06 drive cycles, and the UDDS followed by a CC-CV charge at 2C and at 3C, at the
                 training temperatures, at 10 and 40 C, and at 60 C, 10 K above the training range
    example      the UDDS followed by a CC-CV charge at 1C, at 10 C: the second charge of Fig. 8, not in the test set

Cycle names: cycle_<discharge rate>C[-<charge rate>C][_s<initial SOC in %>]; the charge rate is the discharge rate
up to 1C unless given, and the cycle starts from full charge unless given. Drive cycles: <cycle>_fc<rate> is the drive
cycle from full charge down to the lower cut-off, then a CC-CV charge at <rate>C.

The training and validation trajectories are simulated at 10 s, without noise; the other trajectories at
1 s and read with sensor noise and 10 s means (scripts/simulate.py).

Every profile is piecewise constant on the 10 s sampling grid, apart from the constant-voltage holds. The drive cycles
can also be built on a finer grid (dt = 1 s: the profile as published).
"""
import os

import numpy as np

DT = 10.0                                         # [s] sampling period of the signals
T_TRAIN = (-10, 0, 25, 50)
T_INSIDE = (10, 40)
T_OUTSIDE = (60,)                                 # above the training range, in the test set
TEMPERATURES = tuple(sorted(T_TRAIN + T_INSIDE + T_OUTSIDE))

LAB = ('cycle_0.1C', 'cycle_0.5C', 'cycle_1C', 'cycle_2C', 'gitt', 'hppc')
EXTRA = ('cycle_0.2C-1C', 'cycle_1C-0.2C', 'cycle_3C-0.5C', 'cycle_0.5C_s30', 'cycle_1C_s60',
         'cycle_0.5C-2C', 'cycle_1C-3C', 'cycle_0.5C-3C_s30', 'cycle_2C-2C_s60', 'multistage',
         'random_1', 'random_2', 'random_3', 'random_4', 'random_5', 'random_6')
DYNAMIC = ('partial', 'steps_1', 'steps_2', 'steps_3', 'steps_4')           # steps_4 in the validation set
TRAIN = LAB + EXTRA + DYNAMIC[:4]
VALIDATION = ('cycle_0.75C', 'cycle_1.5C', 'random_7', 'random_8', 'random_9', 'steps_4')
TEST = ('dst', 'udds', 'us06', 'udds_fc2', 'udds_fc3')
CALIBRATION = ('wltp', 'wltp_fc2')                 # at T_TRAIN
LEFT_OUT = (('cycle_0.5C-3C_s30', -10),)           # the solver does not complete it: the electrolyte runs out at the 3C
                                                  # charge from empty
DRIVE_PEAK_C = 2.0                                # drive cycles are scaled to this discharge peak

PROFILES = os.path.join(os.path.dirname(os.path.abspath(__file__)), os.pardir, 'data', 'profiles')


def conditions():
    """(split, protocol, temperature in C) of every simulation."""
    out = [('train', p, T) for T in T_TRAIN for p in TRAIN if (p, T) not in LEFT_OUT]
    out += [('validation', p, T) for T in T_TRAIN for p in VALIDATION]
    out += [('test', p, T) for T in TEMPERATURES for p in TEST]
    out += [('calibration', p, T) for T in T_TRAIN for p in CALIBRATION]
    out += [('example', 'udds_fc1', 10)]
    return out


def drive_profile(name, dt=DT):
    """One period of a drive cycle (published at 1 s), normalised to a unit discharge peak, cut to a whole number of
    DT and averaged over the dt grid (an integer number of seconds, dividing DT): every grid repeats the same period,
    and the 1 s profile averaged over DT is the DT profile."""
    d = np.loadtxt(os.path.join(PROFILES, name + '.csv'), delimiter=',', skiprows=1)
    k = int(round(dt))
    i = d[:len(d) // int(DT) * int(DT), 1]
    return i.reshape(-1, k).mean(1)


def _piecewise(blocks, dt=DT):
    """Current [A] constant over consecutive dt blocks, as (time, value) pairs for a PyBaMM drive-cycle step."""
    t = np.arange(len(blocks) + 1) * dt
    start = t[:-1] + np.r_[0.0, np.full(len(blocks) - 1, 1e-3)]
    return np.column_stack([np.column_stack([start, t[1:]]).ravel(), np.repeat(blocks, 2)])


def random_pulses(seed, lo, hi, hours=6.0):
    """Experiment steps and initial SOC of a random-pulse test: steps of random sign, rate (up to 3C on discharge
    and on charge) and duration (10 s to 30 min, log-uniform), a third of them rests; the sign is forced to keep the
    nominal state of charge between 5 and 100 %. The seed fixes the profile; seeds 1, 2, 3 (4, 5, 6) start at 90, 60,
    30 %."""
    rng = np.random.default_rng(seed)
    soc = soc0 = (0.9, 0.6, 0.3)[(seed - 1) % 3]
    steps, t = ['Rest for 10 minutes'], 0.0
    while t < hours * 3600:
        dur = DT * int(np.exp(rng.uniform(0.0, np.log(180))))
        if rng.random() < 0.3:
            steps.append('Rest for %d seconds' % dur)
        else:
            charge = soc < 0.15 or (soc < 0.9 and rng.random() < 0.5)
            c = round(float(rng.uniform(0.1, 3.0)), 2)
            room = (1.0 - soc) if charge else (soc - 0.05)
            dur = min(dur, DT * max(1, int(room * 3600 / c / DT)))
            soc += (c if charge else -c) * dur / 3600
            steps.append('%s at %gC for %d seconds or until %s' % ('Charge' if charge else 'Discharge', c, dur,
                                                                   hi if charge else lo))
        t += dur
    return steps + ['Rest for 30 minutes'], soc0


def short_steps(seed, soc, hours=12.0):
    """Current [C-rate, positive on discharge] on the DT grid of a drive cycle made of short constant steps, each of 10,
    20 or 30 s: a discharge of 0.1 to 2C (60 %), a charge of 0.1 to 1C, as in regenerative braking (20 %), or a rest
    (20 %). The low rates are the more frequent ones (squared uniform variable), so that the mean current is that of a
    drive cycle and the cell stays close to the ambient temperature. As a battery management system does, the charge is
    limited near full charge (in proportion to 1 - SOC above 60 %, on the nominal SOC, `soc` at the start), which keeps
    the voltage within its limit. The seed fixes the profile."""
    rng, out = np.random.default_rng(100 + seed), []
    while len(out) < hours * 3600 / DT:
        u, x = rng.random(), rng.random() ** 2
        n = int(rng.integers(1, 4))
        c = 0.0 if u < 0.2 else -(0.1 + 0.9 * x) * min(1.0, max(0.0, 1.0 - soc) / 0.4) if u < 0.4 else 0.1 + 1.9 * x
        soc = max(soc - c * n * DT / 3600, 0.0)
        out += [c] * n
    return np.round(out, 2)


def experiment(protocol, cell, dt=DT):
    """(PyBaMM experiment, initial state of charge) of a protocol for a cell (dict from cells.info); dt is the grid of
    the drive cycles and the period of the solution."""
    import pybamm                                 # here, so that training does not need the simulator
    lo, hi = '%.2f V' % cell['v_min'], '%.2f V' % cell['v_max']
    rest = lambda m: 'Rest for %d minutes' % m

    if protocol.startswith('cycle_'):
        rates, _, start = protocol[6:].partition('_s')
        d, _, c = rates.partition('-')
        d = float(d[:-1])
        c = float(c[:-1]) if c else min(d, 1.0)
        steps = [rest(30), 'Discharge at %gC until %s' % (d, lo), rest(60),
                 'Charge at %gC until %s' % (c, hi), 'Hold at %s until C/20' % hi, rest(60)]
        soc0 = float(start) / 100 if start else 1.0
    elif protocol == 'gitt':
        steps = [rest(30)]
        steps += ['Discharge at C/5 for 15 minutes or until %s' % lo, rest(30)] * 20
        steps += ['Charge at C/5 for 15 minutes or until %s' % hi, rest(30)] * 20
        soc0 = 1.0
    elif protocol == 'hppc':
        pulses = ['Discharge at 1C for 60 seconds or until %s' % lo, rest(10),
                  'Charge at 1C for 60 seconds or until %s' % hi, rest(10)]
        steps = [rest(30)]
        for _ in range(9):                                            # one pulse of each sign at 90, 80, ..., 10 %
            steps += ['Discharge at 0.5C for 12 minutes or until %s' % lo, rest(10)] + pulses
        soc0 = 1.0
    elif protocol == 'multistage':                                    # fast charge from empty: 3C, 2C, 1C, CV
        steps = [rest(30), 'Discharge at 1C until %s' % lo, rest(60),
                 'Charge at 3C for 6 minutes or until %s' % hi, 'Charge at 2C for 9 minutes or until %s' % hi,
                 'Charge at 1C until %s' % hi, 'Hold at %s until C/20' % hi, rest(60)]
        soc0 = 1.0
    elif protocol.startswith('random_'):
        steps, soc0 = random_pulses(int(protocol[7:]), lo, hi)
    elif protocol == 'partial':
        steps = [rest(30), 'Discharge at 1C for 18 minutes or until %s' % lo, rest(30),
                 'Charge at 0.5C for 12 minutes or until %s' % hi, rest(20),
                 'Discharge at 2C for 9 minutes or until %s' % lo, rest(30),
                 'Charge at 1C for 12 minutes or until %s' % hi, rest(30),
                 'Discharge at 0.5C for 36 minutes or until %s' % lo, rest(30)]
        soc0 = 0.8
    elif protocol.startswith('steps_'):      # steps_<seed>: down to the cut-off; 1 and 3 then charge at 1C
        seed = int(protocol[6:])
        soc0 = (1.0, 0.9, 0.6, 0.9)[(seed - 1) % 4]
        blocks = np.repeat(short_steps(seed, soc0), int(round(DT / dt))) * cell['capacity']
        steps = [rest(10), pybamm.step.current(_piecewise(blocks, dt), termination='< ' + lo), rest(30)]
        if seed % 2:
            steps += ['Charge at 1C until %s' % hi, 'Hold at %s until C/20' % hi, rest(30)]
    elif protocol.split('_')[0] in ('dst', 'udds', 'us06', 'wltp'):
        one = drive_profile(protocol.split('_')[0], dt) * DRIVE_PEAK_C * cell['capacity']
        blocks = np.tile(one, int(np.ceil(12 * 3600 / dt / len(one))))      # longer than any full discharge
        drive = pybamm.step.current(_piecewise(blocks, dt), termination='< ' + lo)
        steps = [rest(10), drive, rest(30)]
        soc0 = 0.9
        if protocol.endswith('_cccv'):
            steps += ['Charge at 0.5C until %s' % hi, 'Hold at %s until C/20' % hi, rest(30)]
            soc0 = 1.0
        elif '_fc' in protocol:
            steps += ['Charge at %sC until %s' % (protocol.split('_fc')[1], hi), 'Hold at %s until C/20' % hi, rest(30)]
            soc0 = 1.0
    else:
        raise ValueError(protocol)
    return pybamm.Experiment(steps, period='%g seconds' % dt), soc0
