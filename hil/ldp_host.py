"""
ldp_host.py
===========
Hardware in the loop for the lithium deposition potential: at every sample the board estimates the state with every
member of the ensemble (hil/host.py) and then solves the algebraic equations of the DFN model for the potentials
(hil/firmware/ldp.c), from its own estimate, the current of that instant and the measured temperature.

    python hil/ldp_host.py OKane2022 --port COM15 [--prefix rom] [--lag 300] [--seeds 42 44 45] [--where psram]
                           [--trajectory udds_fc3_0C] [--samples 0] [--stride 10] [--solver psram] [--single]
    python hil/ldp_host.py OKane2022 --port native ...     # the same C code on the PC, no board

The trajectory is read as a battery management system reads it (data/<set>/test): the network gets the 10 s
means of current and voltage and the last temperature, the algebraic equations the current of the sample time
(I_meas) and the same temperature, as scripts/ldp.py does on the PC.
--solver  psram (default) or ram: where the board keeps the working memory of the solver (about 170 kB)
--single  (native only) everything in single precision, to see what the double-precision residual is for

Compared with srcs/potentials.py on the PC, fed with the coefficients that the device returned, and with the
potentials of the simulation. Writes results/<set>/hil/<prefix>_L<lag>_<device>_<where>_K<stride>_ldp_<trajectory>.csv
(one row per sample: lithium deposition potential next to the separator of every member, of the PC from the same
coefficients, and of the simulation, in mV; times in ms) and prints the summary.
"""
import argparse
import os
import sys
import warnings

import numpy as np
import pandas as pd

HIL = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HIL, os.pardir))
sys.path.insert(0, ROOT)
sys.path.insert(0, HIL)
sys.path.insert(0, os.path.join(ROOT, 'scripts'))
import export  # noqa: E402
import ldp_export  # noqa: E402
import link  # noqa: E402
from srcs import data, potentials, protocols  # noqa: E402
from srcs.observer import Observer  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('name')
    ap.add_argument('--port', required=True, help="serial port of the board (COM15, /dev/ttyACM0) or 'native'")
    ap.add_argument('--prefix', default='rom')
    ap.add_argument('--lag', type=int, default=300)
    ap.add_argument('--seeds', type=int, nargs='+', default=[42, 44, 45])
    ap.add_argument('--where', default='psram', choices=('psram', 'ram'))
    ap.add_argument('--trajectory', default='udds_fc3_0C')
    ap.add_argument('--samples', type=int, default=0)
    ap.add_argument('--stride', type=int, default=10, help='staggered windows (1: the exact window)')
    ap.add_argument('--solver', default='psram', choices=('psram', 'ram'), help='memory of the solver and of its tables')
    ap.add_argument('--single', action='store_true', help='native device with the whole solver in single precision')
    a = ap.parse_args()
    warnings.filterwarnings('ignore')
    model = '%s_L%d' % (a.prefix, a.lag)

    d = data.read(data.file(a.name, 'test', a.trajectory))
    if a.samples:
        m = len(d['t'])
        d = {k: v[:a.samples] if isinstance(v, np.ndarray) and v.ndim and len(v) == m else v for k, v in d.items()}
    obs = [Observer.load(export.path(a.name, a.prefix, a.lag, s)) for s in a.seeds]
    P = potentials.Potentials(a.name, float(a.trajectory.rsplit('_', 1)[1][:-1]))

    if a.single:
        if a.port != 'native':
            raise SystemExit('--single builds the PC stand-in of the board: use it with --port native')
        link.FLAGS[:] = ['-DLDP_SINGLE']
        link.EXE = link.EXE.replace('device', 'device_single')
        link.SOURCES[:] = [s for s in link.SOURCES if not s.endswith('algd.c')]
    dev = link.Device(a.port)
    for i, (s, o) in enumerate(zip(a.seeds, obs)):
        m = dev.load(i, export.blob(o, d), a.where, index=i)
        print('seed %d in %s: %d weights, loaded in %.1f s' % (s, a.where, m['weights'], m['seconds']), flush=True)
    floats = dev.stride(a.stride)
    print('windows staggered by %d samples: working memory of the networks %.1f kB in all' % (a.stride, floats * 4 / 1024))
    for i, o in enumerate(obs):                  # after the networks have their memory (see firmware/link.h)
        t = dev.ldp_table(i, ldp_export.table(o, P), a.solver)
    print('solver with %d unknowns and %d inputs, working memory %.0f kB in %s'
          % (t['unknowns'], t['inputs'], t['work_bytes'] / 1024, t['work_where']), flush=True)

    import time
    U = data.signals(d).astype(np.float32)
    dev.reset()
    wall = time.time()
    n, S = len(U), len(a.seeds)
    y = np.zeros((S, n, sum(obs[0].sizes)))
    t_net, t_ldp, its = np.zeros((S, n)), np.zeros((S, n)), np.zeros((S, n), int)
    how = np.empty((S, n), object)
    ldp, volt, prof = np.zeros((S, n)), np.zeros((S, n)), np.zeros((S, n, d['n_x'][0]))
    for j in range(n):
        members, _ = dev.sample(U[j])
        out = dev.ldp(float(d['I_meas'][j]), float(d['T'][j]))
        for i, (m, o) in enumerate(zip(members, out)):
            y[i, j], t_net[i, j] = m['y'][:y.shape[2]], m['seconds']
            t_ldp[i, j], its[i, j], how[i, j] = o['seconds'], o['iterations'], o['how']
            prof[i, j], volt[i, j], ldp[i, j] = o['profile'], o['voltage'], o['profile'][-1]
        if j % 100 == 0:
            print('sample %5d / %d   network %s ms, potentials %s ms' % (j, n, ' '.join('%.0f' % (1e3 * x) for x in t_net[:, j]),
                                                                       ' '.join('%.0f' % (1e3 * x) for x in t_ldp[:, j])), flush=True)
    wall = (time.time() - wall) / n
    dev.close()

    # the PC from the coefficients that the device returned (same inputs, double precision), and the simulation
    ref = [P(d, potentials.admissible(o.fields(y[i].astype(np.float32), d)), current=d['I_meas'], voltage=True)
           for i, o in enumerate(obs)]
    ref_prof = np.array([r[0] for r in ref], float)
    ref_volt = np.array([r[1] for r in ref], float)
    true = P(d, current=d['I_now'], temperature=d['T_now'])[:, -1]

    out = {'sample': np.arange(n), 't': d['t'], 'ldp_true_mV': 1e3 * true}
    for i, s in enumerate(a.seeds):
        out['ldp_s%d_mV' % s] = 1e3 * ldp[i]
        out['ldp_pc_s%d_mV' % s] = 1e3 * ref_prof[i, :, -1]
        out['how_s%d' % s] = how[i]
        out['iterations_s%d' % s] = its[i]
        out['network_ms_s%d' % s] = 1e3 * t_net[i]
        out['potentials_ms_s%d' % s] = 1e3 * t_ldp[i]
    out['ldp_mean_mV'] = 1e3 * np.nanmean(ldp, 0)
    out = pd.DataFrame(out)
    path = os.path.join(ROOT, 'results', a.name, 'hil', '%s_%s%s_%s_K%d_ldp%s_%s.csv'
                        % (model, 'native' if a.port == 'native' else 'board', '_single' if a.single else '', a.where,
                           a.stride, '_solver_ram' if a.solver == 'ram' else '', a.trajectory))
    os.makedirs(os.path.dirname(path), exist_ok=True)
    out.to_csv(path, index=False, float_format='%.6g')

    ok = np.isfinite(ldp) & np.isfinite(ref_prof[:, :, -1])
    diff = 1e3 * np.abs(prof - ref_prof)
    print('\n%s, %s, windows staggered by %d: %d samples, %d members' % (model, a.trajectory, a.stride, n, S))
    print('how the samples were solved:', {h: int((how == h).sum()) for h in link.LDP_HOW},
          '| on the PC, not solved: %d' % int(np.isnan(ref_prof[:, :, -1]).sum()))
    print('Newton iterations per sample and member: mean %.2f, largest %d' % (its.mean(), its.max()))
    print('device against the PC (same coefficients): lithium deposition potential next to the separator, largest difference '
          '%.4f mV (median %.4f); whole profile %.4f mV; terminal voltage %.4f mV'
          % (np.nanmax(diff[:, :, -1][ok]), np.nanmedian(diff[:, :, -1][ok]), np.nanmax(diff[ok]),
             1e3 * np.nanmax(np.abs(volt - ref_volt)[ok])))
    charge = d['I_now'] < 0
    e = 1e3 * (np.nanmean(ldp, 0) - true)
    if charge.any():
        print('ensemble mean against the simulation, charge samples: rms %.2f mV; lowest value %.1f mV (simulation %.1f mV)'
              % (np.sqrt(np.nanmean(e[charge] ** 2)), 1e3 * np.nanmin(np.nanmean(ldp, 0)[charge]), 1e3 * np.nanmin(true[charge])))
    total_net, total_ldp = t_net.sum(0), t_ldp.sum(0)
    print('time per sample, one member: network median %.1f ms, potentials median %.1f ms (largest %.1f ms)'
          % (1e3 * np.median(t_net), 1e3 * np.median(t_ldp), 1e3 * t_ldp.max()))
    print('the %d members together: network median %.1f ms, potentials median %.1f ms (largest %.1f ms); both median %.1f ms, '
          'largest after the first sample %.1f ms (sampling period %.0f s)'
          % (S, 1e3 * np.median(total_net), 1e3 * np.median(total_ldp), 1e3 * total_ldp.max(),
             1e3 * np.median(total_net + total_ldp), 1e3 * (total_net + total_ldp)[1:].max(), protocols.DT))
    print('on the PC the replay took %.2f s per sample, serial link included' % wall)
    print('wrote', os.path.relpath(path, ROOT))


if __name__ == '__main__':
    main()
