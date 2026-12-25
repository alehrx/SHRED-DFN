"""
export.py
=========
Trained observers as binary models for the C code of hil/firmware (the layout is in shred.h): architecture, signal
standardisation, LSTM and decoder weights and the linear map from the scaled POD coefficients to the state of charge
of the two electrodes. The size of the network is read from the observer, so any network of scripts/train.py is
exported the same way (windows of any lag or streaming, any LSTM and decoder size, with or without variance head).

    python hil/export.py OKane2022 [--prefix rom] [--lag 300] [--seeds 42 44 45]      # sizes only
    python hil/export.py OKane2022 --prefix rom --lag 300 --flash 42 [44 45]           # models compiled in the flash

--flash writes hil/firmware/model_flash.h with the given seeds, to be compiled into the firmware. Without it nothing
is written: hil/host.py builds the models itself and sends them to the board.
"""
import argparse
import glob
import os
import struct
import sys

import numpy as np
from torch import nn

HIL = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HIL, os.pardir))
sys.path.insert(0, ROOT)
from srcs import data, uncertainty  # noqa: E402
from srcs.observer import Observer  # noqa: E402

MAGIC, VERSION, FLOAT32 = 0x44524853, 2, 0
ACT = {nn.ReLU: 0, nn.Tanh: 1, nn.GELU: 2}      # decoder activation, bits 8-15 of the dtype word (version 2)
ELECTRODES = ('n', 'p')
FLASH_HEADER = os.path.join(HIL, 'firmware', 'model_flash.h')


def cell(name):
    """One trajectory of a parameter set: it carries the stoichiometry window and the radial mesh of the cell, which
    the map from the coefficients to the state of charge needs."""
    files = sorted(glob.glob(os.path.join(ROOT, 'data', name, 'test', '*.npz')))
    if not files:
        raise FileNotFoundError('no trajectory in data/%s/test' % name)
    return data.read(files[0])


def path(name, prefix, lag, seed):
    tag = 'stream_s%d' % seed if lag == 0 else 'L%d_s%d' % (lag, seed)
    return os.path.join(ROOT, 'results', name, '%s_%s.pt' % (prefix, tag))


def blob(obs, d):
    """The binary model of observer `obs`; d is a trajectory of its cell."""
    net = obs.net
    lstm = net.lstm
    sd = {k: v.detach().cpu().numpy().astype(np.float32) for k, v in net.state_dict().items()}
    linears = [m for m in net.decoder if isinstance(m, nn.Linear)]
    others = [m for m in net.decoder if not isinstance(m, (nn.Linear, nn.ReLU, nn.Tanh, nn.GELU, nn.Dropout))]
    acts = {ACT[type(m)] for m in net.decoder if type(m) in ACT}
    if len(acts) > 1 or any(isinstance(m, nn.GELU) and m.approximate != 'none' for m in net.decoder):
        raise ValueError('decoder activations not supported by the C code')
    act = acts.pop() if acts else 0
    if others or lstm.bidirectional or lstm.proj_size or not lstm.bias:
        raise ValueError('network not supported by the C code: %s' % (others or lstm))
    n_coef, n_out = sum(obs.sizes), linears[-1].out_features
    maps = uncertainty.soc_map(obs, d)

    parts = [np.asarray(obs.scaler.mean, np.float32), np.asarray(obs.scaler.std, np.float32)]
    for layer in range(lstm.num_layers):
        w_ih, w_hh = sd['lstm.weight_ih_l%d' % layer], sd['lstm.weight_hh_l%d' % layer]
        parts += [np.concatenate([w_ih, w_hh], axis=1), sd['lstm.bias_ih_l%d' % layer] + sd['lstm.bias_hh_l%d' % layer]]
    for m in linears:
        parts += [m.weight.detach().cpu().numpy(), m.bias.detach().cpu().numpy()]
    parts += [np.stack([maps[e][0] for e in ELECTRODES]), np.array([maps[e][1] for e in ELECTRODES])]
    floats = np.concatenate([np.asarray(p, np.float32).ravel() for p in parts])

    widths = [m.out_features for m in linears]
    words = 14 + len(widths) + len(floats)
    head = struct.pack('<%dI' % (14 + len(widths)), MAGIC, VERSION, FLOAT32 | act << 8, lstm.input_size, lstm.hidden_size,
                       lstm.num_layers, obs.lag, len(widths), n_out, n_coef, int(net.variance),
                       int(obs.pad == 'rest'), len(ELECTRODES), words, *widths)
    return head + floats.astype('<f4').tobytes()


def describe(b):
    """Architecture and size of a binary model, as text."""
    h = struct.unpack('<14I', b[:56])
    widths = struct.unpack('<%dI' % h[7], b[56:56 + 4 * h[7]])
    return ('%d inputs, LSTM %d x %d, %s, decoder %s, %d coefficients%s; %.2f MB'
            % (h[3], h[5], h[4], 'lag %d' % h[6] if h[6] else 'streaming', ' - '.join(map(str, widths)), h[9],
               ' with variance' if h[10] else '', len(b) / 2 ** 20))


def flash_header(blobs, labels, out=FLASH_HEADER):
    """The models as constant arrays of a C header, which the compiler places in the flash."""
    with open(out, 'w') as f:
        f.write('/* Written by hil/export.py: do not edit.\n')
        for i, (b, label) in enumerate(zip(blobs, labels)):
            f.write(' * %d: %s (%s)\n' % (i, label, describe(b)))
        f.write(' */\n#ifndef MODEL_FLASH_H\n#define MODEL_FLASH_H\n\n#include <stdint.h>\n\n')
        for i, b in enumerate(blobs):
            words = np.frombuffer(b, '<u4')
            f.write('static const uint32_t shred_flash_%d[%d] = {\n' % (i, len(words)))
            for j in range(0, len(words), 8):
                f.write(' ' + ''.join(' 0x%08x,' % w for w in words[j:j + 8]) + '\n')
            f.write('};\n\n')
        n = len(blobs)
        f.write('#define SHRED_FLASH_COUNT %d\n' % n)
        f.write('static const uint32_t *const shred_flash_models[%d] = { %s };\n'
                % (n, ', '.join('shred_flash_%d' % i for i in range(n))))
        f.write('static const uint32_t shred_flash_bytes[%d] = { %s };\n\n#endif\n'
                % (n, ', '.join('%du' % len(b) for b in blobs)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('name')
    ap.add_argument('--prefix', default='rom')
    ap.add_argument('--lag', type=int, default=300, help='0 for a streaming observer')
    ap.add_argument('--seeds', type=int, nargs='+', default=[42, 44, 45])
    ap.add_argument('--flash', type=int, nargs='+', help='seeds to write into hil/firmware/model_flash.h')
    a = ap.parse_args()
    d = cell(a.name)
    seeds = a.flash if a.flash else a.seeds
    blobs = [blob(Observer.load(path(a.name, a.prefix, a.lag, s)), d) for s in seeds]
    labels = [os.path.relpath(path(a.name, a.prefix, a.lag, s), ROOT).replace(os.sep, '/') for s in seeds]
    for b, label in zip(blobs, labels):
        print('%s: %s' % (label, describe(b)))
    if a.flash:
        flash_header(blobs, labels)
        print('wrote %s (%.1f MB of text)' % (os.path.relpath(FLASH_HEADER, ROOT), os.path.getsize(FLASH_HEADER) / 2 ** 20))


if __name__ == '__main__':
    main()
