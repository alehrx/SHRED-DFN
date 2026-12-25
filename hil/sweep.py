"""
sweep.py
========
Time per estimate on the device for several strides of the staggered windows (1: the exact window), with the
firmware build that is on the board: the models are loaded once, then for every stride the first samples of a test
trajectory are replayed with one estimate per sample. Each stride is checked against PyTorch with the same
staggered windows (largest difference of the scaled coefficients).

    python hil/sweep.py OKane2022 --port COM15 [--seeds 42] [--where psram] [--strides 1 5 10 20 40]
                        [--samples 30] [--trajectory dst_25C]

Writes results/measured/board_stagger.csv (Table 5): LSTM steps per sample, working memory of the network, median and first time per estimate, difference
from PyTorch. With --port native (the same C code on the PC) nothing is written.
"""
import argparse
import os
import sys
import time

import numpy as np
import pandas as pd
import serial

HIL = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HIL, os.pardir))
sys.path.insert(0, ROOT)
sys.path.insert(0, HIL)
import export  # noqa: E402
from host import head, outputs, replay  # noqa: E402
from link import Device  # noqa: E402
from srcs import data  # noqa: E402
from srcs.observer import Observer  # noqa: E402


def build_name(port):
    """The build the firmware reports on '?' (before the protocol is opened)."""
    if port == 'native':
        return 'native'
    s = serial.Serial(port, 115200, timeout=3)
    time.sleep(1.5)
    s.reset_input_buffer()
    s.write(b'?')
    s.flush()
    line = s.readline().decode(errors='replace')
    time.sleep(0.5)
    s.reset_input_buffer()                  # nothing of the reply may reach the protocol
    s.close()
    return line.split('build')[-1].strip() if 'build' in line else 'unknown'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('name')
    ap.add_argument('--port', required=True)
    ap.add_argument('--prefix', default='rom')
    ap.add_argument('--lag', type=int, default=300)
    ap.add_argument('--seeds', type=int, nargs='+', default=[42])
    ap.add_argument('--where', default='psram', choices=('psram', 'ram', 'flash'))
    ap.add_argument('--strides', type=int, nargs='+', default=[1, 5, 10, 20, 40])
    ap.add_argument('--samples', type=int, default=30)
    ap.add_argument('--trajectory', default='dst_25C')
    a = ap.parse_args()

    build = build_name(a.port)
    d = head(data.read(data.file(a.name, 'test', a.trajectory)), a.samples)
    obs = [Observer.load(export.path(a.name, a.prefix, a.lag, s)) for s in a.seeds]
    dev = Device(a.port)
    for i, o in enumerate(obs):
        dev.load(i, export.blob(o, d), a.where, index=i)
    print('build %s, %d model(s) in %s, %d samples of %s'
          % (build, len(obs), a.where, a.samples, a.trajectory))
    rows = []
    for k in a.strides:
        floats = dev.stride(k)
        js, y, seconds, ens = replay(dev, d)
        ref = np.stack([outputs(o, d, k) for o in obs])[:, js]
        total = seconds.sum(0)
        rows.append(dict(stride=k, steps=a.lag if k == 1 else (a.lag + k - 2) // k + 1, samples=len(js),
                         memory_kB=floats * 4 / 1024,
                         median_ms=1e3 * np.median(total[1:]), first_ms=1e3 * total[0],
                         coef_diff=float(np.abs(y - ref).max())))
        print('stride %3d: %4d LSTM steps per sample, median %8.1f ms per estimate (first %8.1f ms), '
              'difference from PyTorch %.1e' % (k, rows[-1]['steps'], rows[-1]['median_ms'], rows[-1]['first_ms'],
                                                 rows[-1]['coef_diff']), flush=True)
    dev.stride(1)
    dev.close()
    if a.port != 'native':
        pd.DataFrame(rows).to_csv(os.path.join(ROOT, 'results', 'measured', 'board_stagger.csv'), index=False, float_format='%.6g')


if __name__ == '__main__':
    main()
