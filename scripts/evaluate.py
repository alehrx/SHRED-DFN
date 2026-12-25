"""
evaluate.py
===========
Errors of trained networks on the test trajectories: one row per trajectory in results/<set>/<model>_metrics.csv.

    python scripts/evaluate.py [rom_L300_s42 rom_L300_s44 ...] [--device cuda]

The RMS errors of the three fields are in percent of the maximum concentration (particles) and of c_e0 (electrolyte), the one
of the SOC in percent (srcs/metrics.py); pod_* are the errors of the POD projection of the exact fields. Table 2 and Fig. 9.
"""
import argparse
import os
import sys

import pandas as pd
import torch

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), os.pardir))
sys.path.insert(0, ROOT)
from srcs import data, metrics  # noqa: E402
from srcs.observer import Observer  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('models', nargs='*', default=['rom_L300_s42', 'rom_L300_s44', 'rom_L300_s45'])
    ap.add_argument('--name', default='OKane2022')
    ap.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    a = ap.parse_args()
    test = data.load(a.name, 'test')
    for m in a.models:
        obs = Observer.load(os.path.join(ROOT, 'results', a.name, m + '.pt'))
        rows = []
        for d in test:
            protocol, T = d['id'].rsplit('_', 1)
            floor = metrics.errors(d, obs.fields(obs.targets(d), d))
            rows.append(dict(protocol=protocol, T=int(T[:-1]), **metrics.errors(d, obs.reconstruct(d, a.device)),
                             **{'pod_' + k: v for k, v in floor.items()}))
        R = pd.DataFrame(rows)
        R.to_csv(os.path.join(ROOT, 'results', a.name, m + '_metrics.csv'), index=False, float_format='%.4g')
        print('%-16s %d trajectories, mean RMS error (%%): %s' % (m, len(R), R[['rmse_cn', 'rmse_cp', 'rmse_ce', 'soc']]
                                                             .mean().round(3).to_dict()), flush=True)


if __name__ == '__main__':
    main()
