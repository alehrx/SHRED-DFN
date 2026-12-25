"""
podekf_board.py
===============
The C POD-EKF (hil/podekf/) on the Seeed XIAO ESP32-S3: PC side. The board holds one test in its flash and runs the
filter on it; this script prepares the test, builds and flashes the firmware, starts a run and reads its results.

    python hil/podekf_board.py header [--id udds_25C]     gen/<id>.bin (hil/podekf_export.py) -> gen/pk_test.h
    python hil/podekf_board.py build                      firmware for the board (PlatformIO, hil/podekf/platformio.ini)
    python hil/podekf_board.py flash --port COM15         writes it with esptool through the ROM loader
    python hil/podekf_board.py run --port COM15 [--samples 200] [--place aaaa]
    python hil/podekf_board.py run --pc                   the same board program compiled for the PC (no board needed)

run writes hil/build/board_<id>_<xiao|pc>.csv (one row per sample: times in microseconds, SOC, LDP, voltage, coefficients)
and prints the mean time per sample and its parts. A run on the board also writes the times to results/measured/board_ekf.csv
(Fig. 11c) and compares its estimates with those of a previous `run --pc`.

--place says where the four work blocks of the filter go on the board (step Jacobian, algebraic Jacobian, work vector
of the model, outputs of the model): i internal RAM, p PSRAM, a internal if it fits. Default aaaa.
"""
import argparse
import os
import struct
import subprocess
import sys
import time

import numpy as np

HIL = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HIL, os.pardir))
SRC = os.path.join(HIL, 'podekf')
GEN = os.path.join(SRC, 'gen')
BUILD = os.path.join(HIL, 'build')
PIO_HOME = os.path.join(os.path.expanduser('~'), '.platformio')
COLS = ['k', 't_total_us', 't_model_us', 't_ldp_us', 'soc', 'soc_sigma', 'ldp', 'ldp_sigma', 'V_pred', 'innov']


def carray(name, v):
    return 'static const double %s[%d] = {%s};\n' % (name, len(v), ', '.join('%.17g' % x for x in v))


def header(a):
    with open(os.path.join(GEN, a.id + '.bin'), 'rb') as fh:
        K, n = struct.unpack('<ii', fh.read(8))
        v = np.frombuffer(fh.read(), '<f8')
    if len(v) != 4 * K + 2 * n:
        raise SystemExit('unexpected size of %s.bin' % a.id)
    I, T, Im, Vm = v[:4 * K].reshape(4, K)
    x0, P0 = v[4 * K:].reshape(2, n)
    L = ['/* written by hil/podekf_board.py header from gen/%s.bin: do not edit */\n' % a.id,
         '#ifndef PK_TEST_H\n#define PK_TEST_H\n',
         '#define PK_TEST_ID "%s"\n#define PK_TEST_K %d\n#define PK_TEST_NA %d\n' % (a.id, K, n),
         carray('pk_test_I', I), carray('pk_test_T', T), carray('pk_test_Im', Im), carray('pk_test_Vm', Vm),
         carray('pk_test_x0', x0), carray('pk_test_P0', P0), '#endif\n']
    path = os.path.join(GEN, 'pk_test.h')
    with open(path, 'w', newline='\n') as fh:
        fh.write(''.join(L))
    print('wrote %s | %s, %d samples, %d coefficients' % (path, a.id, K, n))


def pio():
    exe = os.path.join(PIO_HOME, 'penv', 'Scripts' if os.name == 'nt' else 'bin', 'pio')
    return exe + ('.exe' if os.name == 'nt' else '')


def build_pc():
    exe = os.path.join(BUILD, 'podekf_board_pc.exe')
    srcs = [os.path.join(SRC, f) for f in ('main_board_pc.c', 'pk_board.c', 'podekf.c', os.path.join('gen', 'pk_model.c'))]
    os.makedirs(BUILD, exist_ok=True)
    subprocess.run(['gcc', '-O2', '-DPK_EXT_ALLOC', '-I', SRC, '-o', exe, *srcs, '-lm'], check=True)
    return exe


def build(a):
    if a.pc:
        print('built', build_pc())
        return
    subprocess.run([pio(), 'run', '-d', SRC], check=True)


def flash(a):
    b = os.path.join(SRC, '.pio', 'build', 'xiao')
    esptool = os.path.join(PIO_HOME, 'packages', 'tool-esptoolpy', 'esptool.py')
    boot_app0 = os.path.join(PIO_HOME, 'packages', 'framework-arduinoespressif32', 'tools', 'partitions', 'boot_app0.bin')
    for f in ('bootloader.bin', 'partitions.bin', 'firmware.bin'):
        if not os.path.exists(os.path.join(b, f)):
            raise SystemExit('%s is missing: run "python hil/podekf_board.py build" first' % f)
    subprocess.run([sys.executable, esptool, '--chip', 'esp32s3', '--port', a.port, '--baud', '115200', '--before',
                    'usb_reset', '--after', 'hard_reset', '--no-stub', 'write_flash', '-z', '--flash_mode', 'dio',
                    '--flash_freq', '80m', '--flash_size', '8MB', '0x0', os.path.join(b, 'bootloader.bin'), '0x8000',
                    os.path.join(b, 'partitions.bin'), '0xe000', boot_app0, '0x10000', os.path.join(b, 'firmware.bin')],
                   check=True)


class Pc:
    """The board program compiled for the PC, on a pipe."""
    tag = 'pc'

    def __init__(self):
        self.p = subprocess.Popen([build_pc()], stdin=subprocess.PIPE, stdout=subprocess.PIPE)

    def send(self, text):
        self.p.stdin.write(text.encode())
        self.p.stdin.flush()

    def line(self, timeout):
        return self.p.stdout.readline().decode().strip()

    def close(self):
        self.send('q\n')
        self.p.wait()


class Board:
    """The board on a serial port. It ends every line with a zero byte, which is skipped here."""
    tag = 'xiao'

    def __init__(self, port):
        import serial
        self.s = serial.Serial(port, 115200, timeout=0.2)
        time.sleep(0.5)
        self.s.reset_input_buffer()
        self.buf = b''

    def send(self, text):
        self.s.write(text.encode())
        self.s.flush()

    def line(self, timeout):
        t0 = time.time()
        while b'\n' not in self.buf:
            self.buf += self.s.read(4096).replace(b'\0', b'')
            if time.time() - t0 > timeout:
                raise SystemExit('no reply from the board in %.0f s (partial line: %r)' % (timeout, self.buf[:80]))
        raw, self.buf = self.buf.split(b'\n', 1)
        return raw.decode(errors='replace').strip()

    def close(self):
        self.s.close()


def fields(line):
    return dict(f.split('=', 1) for f in line.split()[1:] if '=' in f)


def run(a):
    dev = Pc() if a.pc else Board(a.port)
    try:
        dev.send('?\n')
        info_line = dev.line(10)
        if not info_line.startswith('I '):
            raise SystemExit('unexpected reply to "?": %r' % info_line)
        info = fields(info_line)
        print(info_line)
        n_a = int(info['na'])
        dev.send('r %d %s\n' % (a.samples, a.place))
        rows, end, t0, bad = [], None, time.time(), 0
        os.makedirs(BUILD, exist_ok=True)            # every sample is written as it arrives: an interrupted run keeps
        path = os.path.join(BUILD, 'board_%s_%s.csv' % (info['id'], dev.tag))      # what it has measured
        csv = open(path, 'w')
        csv.write(','.join(COLS + ['x%d' % i for i in range(n_a)]) + '\n')
        while end is None:
            line = dev.line(a.timeout)
            if line.startswith('S '):
                try:                                 # a line damaged on the serial link is skipped and counted
                    v = [float(w) for w in line.split()[1:]]
                except ValueError:
                    v = []
                if len(v) != len(COLS) + n_a:
                    bad += 1
                    print('  damaged line after sample %d skipped: %r' % (rows[-1][0] if rows else -1, line[:60]), flush=True)
                    continue
                rows.append(v)
                csv.write(','.join(['%d' % v[0]] + ['%.1f' % w for w in v[1:4]] + ['%.17g' % w for w in v[4:]]) + '\n')
                csv.flush()
                if len(rows) % a.every == 0:
                    r = np.array(rows)
                    print('  sample %5d | %.1f ms per sample so far | %.0f s' % (
                        len(rows), 1e-3 * r[:, 1].mean(), time.time() - t0), flush=True)
            elif line.startswith('E '):
                end = fields(line)
                print(line)
            elif line.startswith('X '):
                raise SystemExit('the board refused: ' + line[2:])
            elif line:
                print(line)
    except KeyboardInterrupt:
        dev.send('x')
        raise SystemExit('stopped')
    finally:
        dev.close()
    csv.close()
    r = np.array(rows)
    tot, mod, ldp = 1e-3 * r[:, 1], 1e-3 * r[:, 2], 1e-3 * r[:, 3]
    fil = tot - mod - ldp
    print('%d samples on %s, %d damaged lines skipped' % (len(r), info.get('board', '?'), bad))
    print('ms per sample: %.2f (model %.2f, filter %.2f, LDP %.2f) | without the LDP %.2f | slowest sample %.1f' % (
        tot.mean(), mod.mean(), fil.mean(), ldp.mean(), (mod + fil).mean(), tot.max()))
    if dev.tag == 'xiao' and not a.samples:
        np.savetxt(os.path.join(ROOT, 'results', 'measured', 'board_ekf.csv'), r[:, :4], '%d', ',', comments='',
                   header=','.join(COLS[:4]))
    ref = os.path.join(BUILD, 'board_%s_pc.csv' % info['id'])
    if dev.tag == 'xiao' and os.path.exists(ref):
        C = np.loadtxt(ref, delimiter=',', skiprows=1)
        C = C[np.searchsorted(C[:, 0], r[:, 0])]
        print('against the PC: largest difference of the SOC %.2e %%, of the LDP %.2e mV, of the coefficients %.2e'
              % (100 * np.nanmax(np.abs(r[:, 4] - C[:, 4])), 1e3 * np.nanmax(np.abs(r[:, 6] - C[:, 6])),
                 np.nanmax(np.abs(r[:, len(COLS):] - C[:, len(COLS):]))))
    print('wrote', path)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest='cmd', required=True)
    p = sub.add_parser('header')
    p.add_argument('--id', default='udds_25C')
    p = sub.add_parser('build')
    p.add_argument('--pc', action='store_true')
    p = sub.add_parser('flash')
    p.add_argument('--port', required=True)
    p = sub.add_parser('run')
    p.add_argument('--port')
    p.add_argument('--pc', action='store_true')
    p.add_argument('--samples', type=int, default=0, help='first samples of the test (0: all)')
    p.add_argument('--place', default='aaaa')
    p.add_argument('--timeout', type=float, default=300, help='seconds to wait for one sample')
    p.add_argument('--every', type=int, default=50, help='progress line every so many samples')
    a = ap.parse_args()
    if a.cmd == 'run' and not a.pc and not a.port:
        ap.error('run needs --port COMn or --pc')
    dict(header=header, build=build, flash=flash, run=run)[a.cmd](a)


if __name__ == '__main__':
    main()
