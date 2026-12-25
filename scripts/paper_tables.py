"""
paper_tables.py
===============
Tables 2 to 6 of the paper as pandas data frames, from the results of the other scripts:

    Table 2   scripts/evaluate.py            Table 4   scripts/stagger.py, measured/pc_stagger.csv
    Table 3   scripts/band.py                Table 5   measured/board_stagger.csv (hil/sweep.py)
    Table 6   scripts/evaluate.py, scripts/ldp.py and the Kalman filters, measured/ekf.csv, ukf.csv, pc_filters.csv

    python scripts/paper_tables.py [--only 2 3]
"""
import argparse
import json
import os
import sys

import numpy as np
import pandas as pd

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), os.pardir))
sys.path.insert(0, ROOT)
from srcs import protocols  # noqa: E402

RES = os.path.join(ROOT, 'results', 'OKane2022')
MODEL, SEEDS = 'rom_L300', (42, 44, 45)
FIELDS = ['rmse_cn', 'rmse_cp', 'rmse_ce']
NAMES = {'rmse_cn': 'c_s,n (%)', 'rmse_cp': 'c_s,p (%)', 'rmse_ce': 'c_e (%)', 'soc': 'SOC (%)', 'ldp_mV': 'LDP on charge (mV)'}


def measured(f):
    return pd.read_csv(os.path.join(ROOT, 'results', 'measured', f + '.csv'))


def table2():
    """Field errors by temperature (%), mean and standard deviation over the three networks; last column: POD projection."""
    R = [pd.read_csv(os.path.join(RES, '%s_s%d_metrics.csv' % (MODEL, s))) for s in SEEDS]
    T = {}
    for f in FIELDS:
        v = np.array([[r[r['T'] == t][f].mean() for t in protocols.TEMPERATURES] + [r[f].mean()] for r in R])
        T[f] = ['%.2f ± %.2f' % (m, s) for m, s in zip(v.mean(0), v.std(0, ddof=1))] + ['%.2f' % R[0]['pod_' + f].mean()]
    return pd.DataFrame(T, index=list(protocols.TEMPERATURES) + ['All', 'POD']).T.rename(NAMES)


def table3():
    """SOC error of the ensemble by protocol and temperature (%)."""
    with open(os.path.join(RES, MODEL + '_band.json')) as f:
        e = json.load(f)['rms_by_trajectory']
    T = pd.DataFrame({t: [e['%s_%dC' % (p, t)] for p in protocols.TEST] for t in protocols.TEMPERATURES}, index=protocols.TEST)
    T['Mean'] = T.mean(axis=1)
    T.loc['Mean'] = T.mean()
    return T.round(2)


def table4():
    """Staggered windows: change of the errors with respect to K = 1 and time of one estimate on the PC."""
    g = pd.read_csv(os.path.join(RES, 'stagger.csv')).assign(fields=lambda x: x[FIELDS].mean(axis=1))
    g = g.groupby('stride')[['steps', 'fields', 'soc']].mean()
    return pd.DataFrame({'LSTM steps': g.steps.astype(int), 'fields (%)': (100 * (g.fields / g.fields[1] - 1)).round(1),
                         'SOC (%)': (100 * (g.soc / g.soc[1] - 1)).round(1),
                         'ms per estimate': measured('pc_stagger').set_index('stride')['median']}).rename_axis('K')


def table5():
    """Working memory of the network and time of one estimate on the microcontroller."""
    b = measured('board_stagger').set_index('stride').rename_axis('K')
    return pd.DataFrame({'memory (kB)': b.memory_kB.round().astype(int), 's per estimate': (b.median_ms / 1e3).round(2)})


def table6():
    """SHRED-ROM (one network) and the Kalman filters: mean over the test trajectories, lowest and highest."""
    S = pd.read_csv(os.path.join(RES, '%s_s%d_metrics.csv' % (MODEL, SEEDS[0])))
    L = pd.read_csv(os.path.join(RES, MODEL + '_ldp.csv')).set_index('id').member_mV
    S['ldp_mV'] = (S.protocol + '_' + S['T'].astype(str) + 'C').map(L)
    T = {m: {c: '%.2f (%.2f–%.2f)' % (g[c].mean(), g[c].min(), g[c].max()) for c in FIELDS + ['soc', 'ldp_mV']}
         for m, g in (('SHRED-ROM', S), ('POD-EKF', measured('ekf')), ('POD-UKF', measured('ukf')))}
    ms = measured('pc_filters').ms
    T['SHRED-ROM']['ms per estimate'] = '%.1f (%.2f with K = 10)' % (ms[0], ms[1])
    T['POD-EKF']['ms per estimate'], T['POD-UKF']['ms per estimate'] = '%.0f' % ms[2], '%.0f' % ms[3]
    return pd.DataFrame(T).rename(NAMES)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--only', type=int, nargs='+', choices=range(2, 7), default=range(2, 7))
    a = ap.parse_args()
    pd.set_option('display.width', 250, 'display.max_columns', 30)
    for n in a.only:
        make = globals()['table%d' % n]
        print('\nTable %d. %s' % (n, make.__doc__))
        print(make().to_string())


if __name__ == '__main__':
    main()
