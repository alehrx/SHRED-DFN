"""
link.py
=======
The PC side of the hardware-in-the-loop link (the device side and the protocol are in firmware/link.h).

    dev = Device('COM5')        # the board on a serial port
    dev = Device('native')      # the same C code built for the PC with gcc and run as a process (no board)

    dev.ping()                              -> slots and models compiled into the flash
    dev.load(slot, blob, where='psram')     -> architecture read back by the device
    dev.stride(k)                           windows staggered by k samples (1: the exact window)
    dev.reset()                             a new trajectory
    dev.sample(u)                           -> members, ensemble   (u: current [C-rate], voltage [V], temperature [C])
    dev.ldp_table(slot, blob)               table of hil/ldp_export.py for the model in that slot
    dev.ldp(current, temperature)           -> for every member with a table: lithium deposition potential along the
                                               negative electrode and terminal voltage, from its last estimate
"""
import os
import struct
import subprocess
import time
import zlib

import numpy as np

HIL = os.path.dirname(os.path.abspath(__file__))
SOURCES = [os.path.join(HIL, 'native', 'device.c')] + [os.path.join(HIL, 'firmware', f)
                                                       for f in ('shred.c', 'link.c', 'ldp.c', 'alg.c', 'algd.c')]
HEADERS = [os.path.join(HIL, 'firmware', f) for f in ('shred.h', 'link.h', 'ldp.h', 'alg.h', 'algd.h', 'model_flash.h')]
EXE = os.path.join(HIL, 'build', 'device.exe' if os.name == 'nt' else 'device')

SYNC = b'\xa5\x5a'
WHERE = {'ram': 0, 'psram': 1, 'flash': 2}
ERRORS = {1: 'bad argument', 2: 'not enough memory', 3: 'checksum mismatch', 4: 'model rejected', 5: 'timeout',
          6: 'unknown command', 7: 'no model loaded'}
CHUNK = 1024
FLAGS = []                    # extra compiler options of the PC stand-in, e.g. ['-DLDP_SINGLE']
LDP_HOW = ('warm', 'rest', 'continuation', 'failed')


class DeviceError(RuntimeError):
    pass


def build(force=False):
    """Compile the PC stand-in of the board when it is missing or older than its sources."""
    deps = SOURCES + [h for h in HEADERS if os.path.exists(h)]
    if not force and os.path.exists(EXE) and os.path.getmtime(EXE) >= max(os.path.getmtime(f) for f in deps):
        return EXE
    os.makedirs(os.path.dirname(EXE), exist_ok=True)
    cmd = (['gcc', '-O2', '-std=gnu99', '-Wall', '-Wextra', '-Wno-unused-parameter', '-I', os.path.join(HIL, 'firmware'), '-o', EXE]
           + list(FLAGS) + SOURCES + ['-lm'])           # the generated alg.c has unused parameters
    subprocess.run(cmd, check=True)
    return EXE


class Native:
    """The C code as a process on the PC, through its standard input and output."""

    def __init__(self):
        self.p = subprocess.Popen([build()], stdin=subprocess.PIPE, stdout=subprocess.PIPE, bufsize=0)

    def write(self, b):
        self.p.stdin.write(b)
        self.p.stdin.flush()

    def read(self, n):
        out = b''
        while len(out) < n:
            piece = self.p.stdout.read(n - len(out))
            if not piece:
                raise DeviceError('the native device closed its output')
            out += piece
        return out

    def clear(self):
        pass

    def patience(self, seconds):
        pass

    def close(self):
        self.p.stdin.close()
        self.p.wait(timeout=10)


class Port:
    """The board on a serial port."""

    def __init__(self, port, timeout):
        import serial
        self.s = serial.Serial(port, 115200, timeout=timeout)
        time.sleep(2.0)                      # opening the port may restart the board

    def write(self, b):
        self.s.write(b)
        self.s.flush()

    kick = False
    kick_period = 1.0                        # [s] without data before the zero byte of read() is sent

    def read(self, n):
        """n bytes. With self.kick set (during estimates), while waiting, send a zero byte every second without data
        (the board answers it with a zero byte, which _reply skips). The USB serial port of the ESP32-S3 Arduino core
        2.0 can hold the end of a reply until the board writes again (seen after estimates of about 12 s): that
        answer releases it. Replies of a few hundred bytes are held too (seen with the deposition potential): there
        a shorter kick_period keeps the PC from waiting a second at every sample."""
        if not self.kick:
            out = self.s.read(n)
        else:
            out, end, total = b'', time.time() + self.s.timeout, self.s.timeout
            self.s.timeout = self.kick_period
            try:
                while len(out) < n and time.time() < end:
                    got = self.s.read(n - len(out))
                    if not got:
                        self.s.write(b'\x00')
                    out += got
            finally:
                self.s.timeout = total
        if len(out) < n:
            raise DeviceError('no answer from the board within %.0f s' % self.s.timeout)
        return out

    def clear(self):
        self.s.reset_input_buffer()

    def patience(self, seconds):
        self.s.timeout = seconds

    def close(self):
        self.s.close()


class Device:
    def __init__(self, port='native', timeout=600.0):
        self.t = Native() if port == 'native' else Port(port, timeout)
        for attempt in range(5):             # the board may still be starting
            try:
                self.t.patience(3.0)
                self.info = self.ping()
                break
            except DeviceError:
                if attempt == 4 or port == 'native':
                    raise
        self.t.patience(timeout)

    def close(self):
        self.t.close()

    def _reply(self, *commands):
        """Skips anything before the next reply (the board prints at start-up) and returns its command letter."""
        last = b''
        while last + (b := self.t.read(1)) != SYNC:
            last = b
        cmd, status = self.t.read(1), self.t.read(1)[0]
        if status:
            detail = struct.unpack('<i', self.t.read(4))[0]
            raise DeviceError('%s (command %s, detail %d)' % (ERRORS.get(status, 'error %d' % status), cmd.decode(), detail))
        if cmd not in commands:
            raise DeviceError('unexpected reply %r' % cmd)
        return cmd

    def _u32(self, n):
        return struct.unpack('<%dI' % n, self.t.read(4 * n))

    def ping(self):
        self.t.clear()
        self.t.write(SYNC + b'P')
        self._reply(b'P')
        magic, version, slots, flash = self._u32(4)
        if magic != 0x44524853 or version not in (1, 2):         # 2: decoder activation in the model
            raise DeviceError('not the expected firmware (magic %08x, version %d)' % (magic, version))
        return dict(slots=slots, flash=flash)

    def load(self, slot, blob, where='psram', index=0):
        """Put a model in a slot. where: 'ram', 'psram' (sent now) or 'flash' (model `index` compiled into the
        firmware, which must be this same `blob`). Returns what the device read from it."""
        w = WHERE[where]
        t0 = time.perf_counter()
        self.t.write(SYNC + b'M' + struct.pack('<4I', slot, w, index if where == 'flash' else len(blob), zlib.crc32(blob)))
        self._reply(b'm')
        if where != 'flash':
            for i in range(0, len(blob), CHUNK):
                self.t.write(blob[i:i + CHUNK])
                while (ack := self.t.read(1)) == b'\x00':     # zero bytes left by the board (see Port.read)
                    pass
                if ack != b'\x06':
                    raise DeviceError('the model transfer lost its step (%r)' % ack)
        self._reply(b'M')
        keys = ('weights', 'state_floats', 'n_in', 'hidden', 'layers', 'lag', 'n_out', 'n_coef', 'n_soc', 'micros')
        return dict(zip(keys, self._u32(10)), seconds=time.perf_counter() - t0, where=where, bytes=len(blob))

    def unload(self, slot):
        self.t.write(SYNC + b'U' + struct.pack('<I', slot))
        self._reply(b'U')

    def stride(self, stride):
        """Windows staggered by `stride` (1: the exact window) for the loaded models and those loaded later; returns
        the working memory of the loaded models, in floats."""
        self.t.write(SYNC + b'W' + struct.pack('<I', stride))
        self._reply(b'W')
        return self._u32(1)[0]

    def reset(self):
        self.t.write(SYNC + b'R')
        self._reply(b'R')

    def sample(self, u, estimate=True):
        """Send one sample. Returns (members, ensemble): members is a list of dicts with slot, seconds, y, soc,
        soc_var; ensemble a dict with soc, aleatoric and epistemic (variances), or None. estimate=False: the sample
        only enters the windows (members is empty)."""
        u = np.asarray(u, '<f4')
        self.t.write(SYNC + b'S' + struct.pack('<2I', int(estimate), len(u)) + u.tobytes())
        self.t.kick = True
        try:
            return self._sample()
        finally:
            self.t.kick = False

    def _pieces(self, blob):
        for i in range(0, len(blob), CHUNK):
            self.t.write(blob[i:i + CHUNK])
            while (ack := self.t.read(1)) == b'\x00':         # zero bytes left by the board (see Port.read)
                pass
            if ack != b'\x06':
                raise DeviceError('the transfer lost its step (%r)' % ack)

    def ldp_table(self, slot, blob, where='psram'):
        """Give the model in `slot` its table for the lithium deposition potential (hil/ldp_export.table). Returns
        the sizes of the solver compiled into the device."""
        self.t.write(SYNC + b'D' + struct.pack('<4I', slot, WHERE[where], len(blob), zlib.crc32(blob)))
        self._reply(b'd')
        self._pieces(blob)
        self._reply(b'D')
        out = dict(zip(('unknowns', 'inputs', 'profile', 'work_bytes', 'work_where', 'micros'), self._u32(6)))
        out['work_where'] = 'ram' if out['work_where'] == 0 else 'psram'
        return out

    def ldp(self, current, temperature):
        """Potentials from the last estimate of every member with a table. current [A, positive on discharge] at
        the sample time, temperature [C]. Returns a list of dicts with slot, seconds, how ('warm', 'rest',
        'continuation', 'failed'), iterations, voltage [V] and profile [V] (solid minus electrolyte potential on the
        nodes of the negative electrode; the last one, next to the separator, is the lithium deposition potential;
        NaN when the solve failed)."""
        self.t.write(SYNC + b'L' + struct.pack('<I2f', 2, current, temperature))
        self.t.kick = True
        try:
            self._reply(b'L')
            out = []
            for _ in range(self._u32(1)[0]):
                slot, micros, how, iterations, n = self._u32(5)
                v = np.frombuffer(self.t.read(4 * (1 + n)), '<f4').astype(float)
                if how == 3:
                    v = np.full(1 + n, np.nan)
                out.append(dict(slot=slot, seconds=micros * 1e-6, how=LDP_HOW[how], iterations=iterations,
                                voltage=v[0], profile=v[1:]))
            return out
        finally:
            self.t.kick = False

    def _sample(self):
        self._reply(b'S')
        members = []
        for _ in range(self._u32(1)[0]):
            slot, micros, n_out, n_soc = self._u32(4)
            v = np.frombuffer(self.t.read(4 * (n_out + 2 * n_soc)), '<f4')
            members.append(dict(slot=slot, seconds=micros * 1e-6, y=v[:n_out], soc=v[n_out:n_out + n_soc],
                                soc_var=v[n_out + n_soc:]))
        n_soc = self._u32(1)[0]
        if not n_soc:
            return members, None
        v = np.frombuffer(self.t.read(12 * n_soc), '<f4').reshape(3, n_soc)
        return members, dict(soc=v[0], aleatoric=v[1], epistemic=v[2])
