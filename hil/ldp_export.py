"""
ldp_export.py
=============
The lithium deposition potential on the microcontroller: the algebraic equations of the DFN model as C code, and the
table that takes the output of an observer to their inputs.

The potentials follow from the reconstructed concentrations through the algebraic equations of the discretised DFN
model (srcs/potentials.py): 100 unknowns z (the solid potential on the nodes of the two electrodes and the
electrolyte potential on all the nodes) for given inputs p. They depend on 142 numbers only: the stoichiometry on
the last two radial nodes of every particle (the surface value is extrapolated from them), the electrolyte
concentration on every node, the cell temperature and the current. CasADi writes the residual g(z, p), its
Jacobian and the outputs (surface potential difference of the negative electrode, terminal voltage) as plain C,
in single precision (hil/firmware/alg.c, alg.h) and, residual and outputs only, in double precision (algd.c, algd.h).
hil/firmware/ldp.c solves g = 0 with Newton iterations.

    python hil/ldp_export.py OKane2022          writes hil/firmware/alg.c, alg.h, algd.c, algd.h (once per cell model)

table(obs, P): the binary table of one observer (little endian, 32-bit words), sent to the device by hil/link.py:
    header   magic 'LDPT', version, n_coef, n_cs, n_ce, n_z
    floats   eps, floor, t_ref, 0
             b[n_cs + n_ce], A[n_cs + n_ce][n_coef]: q = b + A y for the scaled coefficients y of the observer;
                 q holds the stoichiometries (negative then positive electrode, for every particle the last but
                 one and the last radial node) and the electrolyte concentration over c_e0
             ce_gain[n_ce]: porosity * c_e0 / scale, from the concentration over c_e0 to the input of the model
             z0[n_z]: the potentials of the cell at rest, the guess when nothing else is known
The device clips q as srcs/potentials.admissible does, appends (T + 273.15) / t_ref and the current, and solves.
"""
import argparse
import os
import re
import struct
import sys

import numpy as np

HIL = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HIL, os.pardir))
sys.path.insert(0, ROOT)

MAGIC = 0x5450444C                       # 'LDPT'
VERSION = 1
EPS, FLOOR = 1e-4, 1e-4                  # as srcs/potentials.admissible
SINGLE = ('exp', 'log', 'pow', 'sqrt', 'sinh', 'cosh', 'tanh', 'asinh', 'fabs', 'fmin', 'fmax', 'floor', 'ceil',
          'sin', 'cos', 'atan', 'log1p', 'expm1', 'erf')


def reduced(P):
    """(z, p, g, J, dv, v, used): the CasADi expressions of the algebraic equations of the solver P of
    srcs/potentials.py in the inputs they depend on, p = arg[used]."""
    import casadi
    n_arg = P.n_diff + 2                                   # time, differential states, current
    ya, a = casadi.MX.sym('ya', len(P.ya0)), casadi.MX.sym('a', n_arg)
    used = sorted(set(casadi.jacobian(P.residual(ya, a), a).sparsity().get_col()))
    z, p = casadi.MX.sym('z', len(P.ya0)), casadi.MX.sym('p', len(used))
    M = casadi.DM(casadi.Sparsity.triplet(n_arg, len(used), used, list(range(len(used)))), np.ones(len(used)))
    arg = casadi.mtimes(M, p)
    g = P.residual(z, arg)
    return z, p, g, casadi.jacobian(g, z), P.surface(z, arg), P.terminal(z, arg), np.array(used)


def layout(P, used):
    """Checks that the inputs are the ones ldp.c builds, in its order, and returns (n_cs, n_ce)."""
    sl = P.slices
    cn, cp = sl['Negative particle concentration [mol.m-3]'], sl['Positive particle concentration [mol.m-3]']
    ce, T = sl['Porosity times concentration [mol.m-3]'], sl['Volume-averaged cell temperature [K]']
    span = lambda key: sl[key].stop - sl[key].start
    n_x, nxp = span('Negative electrode porosity times concentration [mol.m-3]'), span('Positive electrode porosity times concentration [mol.m-3]')
    n_r = span('Negative particle concentration [mol.m-3]') // n_x
    u = used - 1                                           # index in the differential states (arg[0] is the time)
    pairs = lambda s, nx: np.concatenate([[s.start + x * n_r + n_r - 2, s.start + x * n_r + n_r - 1] for x in range(nx)])
    want = np.r_[pairs(cn, n_x), pairs(cp, nxp), np.arange(ce.start, ce.stop), T.start, P.n_diff]
    if len(u) != len(want) or not np.array_equal(u, want):
        raise RuntimeError('the algebraic equations do not depend on the inputs that hil/firmware/ldp.c builds')
    return 2 * (n_x + nxp), ce.stop - ce.start


def generate(name, T_C=25.0, out=os.path.join(HIL, 'firmware')):
    """Writes alg.c, alg.h, algd.c and algd.h for the cell model of the set `name`. The equations do not depend on the ambient
    temperature T_C: with the lumped thermal model the cell temperature is one of their inputs."""
    import casadi
    from srcs import potentials
    P = potentials.Potentials(name, T_C)
    z, p, g, J, dv, v, used = reduced(P)
    n_cs, n_ce = layout(P, used)
    note = ('/* hil/ldp_export.py: algebraic equations of the DFN model of %s (%d unknowns, %d inputs: %d stoichiometries, '
            '%d electrolyte\n * concentrations, temperature, current), in %%s precision. Do not edit: run the script again. */\n'
            % (name, z.shape[0], p.shape[0], n_cs, n_ce))
    # single precision: residual, Jacobian and outputs. The generated code calls the double functions of math.h,
    # which the board emulates in software: they are renamed to the single-precision ones.
    # double precision: residual and outputs only (see ldp.h for why the residual needs it)
    for stem, real, parts in (('alg', 'float', (('g', [g]), ('j', [g, J]), ('o', [dv, v]))),
                              ('algd', 'double', (('g', [g]), ('o', [dv, v])))):
        fs = [casadi.Function('%s_%s' % (stem, k), [z, p], out_) for k, out_ in parts]
        cg = casadi.CodeGenerator(stem + '.c', {'casadi_real': real, 'casadi_int': 'int', 'with_header': True})
        for f in fs:
            cg.add(f)
        cg.generate(out + os.sep)
        path = os.path.join(out, stem + '.c')
        src = open(path).read()
        if real == 'float':
            macros = '\n'.join('#define %s %sf' % (f, f) for f in SINGLE if re.search(r'\b%s\(' % f, src))
            src = src.replace('#include <math.h>\n', '#include <math.h>\n\n/* single-precision functions */\n' + macros + '\n', 1)
        open(path, 'w', newline='\n').write(note % ('single' if real == 'float' else 'double') + src)
        print('written %s (%d bytes, %s): %d unknowns, %d inputs, Jacobian with %d non-zeros; work memory %d reals, %d ints'
              % (os.path.relpath(path, ROOT), len(src), real, z.shape[0], p.shape[0], J.nnz(), max(f.sz_w() for f in fs),
                 max(f.sz_iw() for f in fs)))
    return P


def table(obs, P):
    """Binary table of the observer `obs` for the solver P (see the top of the file)."""
    from srcs import data
    _, _, _, _, _, _, used = reduced(P)
    n_cs, n_ce = layout(P, used)
    sizes, n_coef = obs.sizes, sum(obs.sizes)
    blocks = np.split(np.arange(n_coef), np.cumsum(sizes)[:-1])
    span = lambda key: P.slices[key].stop - P.slices[key].start
    nx = {'cn': span('Negative electrode porosity times concentration [mol.m-3]'),
          'cp': span('Positive electrode porosity times concentration [mol.m-3]')}
    rows_b, rows_A = [], []
    for f in ('cn', 'cp'):
        pod, b = obs.pods[f], blocks[data.FIELDS.index(f)]
        n_x = nx[f]
        n_r = len(pod.mean) // n_x
        idx = np.concatenate([[x * n_r + n_r - 2, x * n_r + n_r - 1] for x in range(n_x)])
        A = np.zeros((len(idx), n_coef))
        A[:, b] = pod.modes[idx] * obs.scale[b]
        rows_b.append(pod.mean[idx])
        rows_A.append(A)
    pod, b = obs.pods['ce'], blocks[data.FIELDS.index('ce')]
    A = np.zeros((len(pod.mean), n_coef))
    A[:, b] = pod.modes * obs.scale[b]
    rows_b.append(pod.mean)
    rows_A.append(A)
    bvec, Amat = np.concatenate(rows_b), np.concatenate(rows_A)
    if len(bvec) != n_cs + n_ce:
        raise RuntimeError('the observer and the solver have different meshes')
    ref, scale = P.scaling['Porosity times concentration [mol.m-3]']
    if ref != 0.0 or P.scaling['Negative particle concentration [mol.m-3]'] != (0.0, P.info['c_n_max']) \
            or P.scaling['Positive particle concentration [mol.m-3]'] != (0.0, P.info['c_p_max']):
        raise RuntimeError('unexpected scaling of the model states')
    gain = np.repeat(P.eps, [nx['cn'], n_ce - nx['cn'] - nx['cp'], nx['cp']]) * P.info['c_e0'] / scale
    t_ref, t_scale = P.scaling['Volume-averaged cell temperature [K]']
    if t_ref != 0.0:
        raise RuntimeError('unexpected scaling of the temperature')
    head = struct.pack('<6I', MAGIC, VERSION, n_coef, n_cs, n_ce, len(P.ya0))
    floats = np.concatenate([[EPS, FLOOR, t_scale, 0.0], bvec, Amat.ravel(), gain, P.ya0]).astype('<f4')
    return head + floats.tobytes()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('name')
    a = ap.parse_args()
    generate(a.name)


if __name__ == '__main__':
    main()
