"""
podekf_export.py
================
Writes what the C port of the POD-EKF (hil/podekf/) needs, for one cell set and one test trajectory:

    hil/podekf/gen/pk_model.c      casadi code generation of the DFN outputs o(y, I) and of (o, do/dy) (sparse), the
                                   functions of srcs/podrom.PODROM (out, out_jac); casadi_real can be overridden at
                                   compile time (-Dcasadi_real=float)
    hil/podekf/gen/pk_data.h       the constant matrices of the ROM and of the filter (POD bases, reduced diffusion
                                   operators, projectors, affine map to the PyBaMM state, lithium rows, SOC map,
                                   noises), as `const` arrays (in the flash on a microcontroller)
    hil/podekf/gen/<id>.bin        the inputs of the test (I, T, I_meas, V_meas) and the initial state (exact start:
                                   projection of the true fields, P0 = truncation energy)

The C program is built and run by hil/podekf_board.py.

    python hil/podekf_export.py [--set OKane2022] [--model rom_L300] [--id udds_25C]
"""
import argparse
import os
import struct
import sys
import warnings

import numpy as np

HIL = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HIL, os.pardir))
sys.path.insert(0, ROOT)
GEN = os.path.join(HIL, 'podekf', 'gen')
Q_SCALE = 1000.0


def carray(name, v, kind='pk_real'):
    v = np.asarray(v).ravel()
    if kind == 'int':
        body = ', '.join('%d' % x for x in v)
    else:
        body = ', '.join('%.17g' % x for x in v)
    return 'static const %s %s[%d] = {%s};\n' % (kind, name, max(len(v), 1), body or '0')


def main():
    warnings.filterwarnings('ignore')
    import casadi
    from srcs import data, podekf, podrom
    ap = argparse.ArgumentParser()
    ap.add_argument('--set', default='OKane2022')
    ap.add_argument('--model', default='rom_L300')
    ap.add_argument('--id', default='udds_25C')
    a = ap.parse_args()
    os.makedirs(GEN, exist_ok=True)
    d = data.read(data.file(a.set, 'test', a.id))
    T_C = float(a.id.rsplit('_', 1)[1][:-1])
    pods = podrom.load_pods(os.path.join(ROOT, 'results', a.set, '%s_s42.pt' % a.model))
    rom = podrom.PODROM(a.set, T_C, pods, d)
    ekf = podekf.PODEKF(rom, q_scale=Q_SCALE, fallback=True)

    # the outputs o(y, I) must not depend on the ambient temperature of the build (the temperature is in y)
    other = podrom.PODROM(a.set, 0.0 if T_C != 0 else 25.0, pods, d)
    y = np.r_[rom.e0 + rom.E @ rom.encode(d, 0) + rom.eT * (T_C + 273.15), rom.ya_rest]
    diff = np.abs(np.array(rom.out(y, 1.0, [])) - np.array(other.out(y, 1.0, []))).max()
    print('o(y, I) at two ambient temperatures: max difference %.2e' % diff)
    if diff > 1e-12:
        raise SystemExit('the outputs depend on the ambient temperature of the build: export one model per T')

    # --- casadi code generation -------------------------------------------------------------------------------------
    cwd = os.getcwd()
    os.chdir(GEN)
    cg = casadi.CodeGenerator('pk_model.c', {'casadi_int': 'int', 'with_header': True})
    for f, name in ((rom.out, 'pk_o'), (rom.out_jac, 'pk_Jo')):
        cg.add(casadi.Function(name, f.mx_in(), f.call(f.mx_in())))
    cg.generate()
    os.chdir(cwd)
    sp = rom.out_jac.sparsity_out(1)
    print('Jacobian of o: %d x %d, %d non-zeros' % (sp.size1(), sp.size2(), sp.nnz()))

    # --- constants --------------------------------------------------------------------------------------------------
    nd, na, n_a = rom.n_diff, rom.n_alg, rom.n_a
    ix = rom.idx
    L = []
    w = lambda s: L.append(s)
    w('/* written by hil/podekf_export.py (%s, %s, %s): do not edit */\n' % (a.set, a.model, a.id))
    w('#ifndef PK_DATA_H\n#define PK_DATA_H\n#include "pk_real.h"\n')
    defs = dict(PK_NA=n_a, PK_NA_N=rom.sizes[0], PK_NA_P=rom.sizes[1], PK_NA_E=rom.sizes[2], PK_ND=nd,
                PK_NALG=na, PK_NE=rom.n_e, PK_NXN=int(rom.n_x[0]), PK_NXP=int(rom.n_x[2]),
                PK_NO=ix['ldp'] + 1, PK_FE0=ix['fe'].start, PK_JN0=ix['jn'].start, PK_JP0=ix['jp'].start,
                PK_IV=ix['V'], PK_ILDP=ix['ldp'], PK_SE0=rom.s_e.start,
                PK_NRN=len(rom.W['cn']) // int(rom.n_x[0]), PK_NRP=len(rom.W['cp']) // int(rom.n_x[2]),
                PK_NLI=len(ekf.li_ref), PK_JNNZ=sp.nnz())
    for k, v in defs.items():
        w('#define %s %d\n' % (k, v))
    # affine map y_d = e0 + E a + eT T: each field block of E is diag(fac) @ modes on contiguous rows
    rows = {}
    for f, b in zip(podrom.FIELDS, rom.blocks):
        sub = rom.E[:, b[0]:b[-1] + 1]
        r = np.flatnonzero(np.abs(sub).sum(1))
        if not np.array_equal(r, np.arange(r[0], r[-1] + 1)) or len(r) != len(pods[f].mean):
            raise SystemExit('rows of field %s not contiguous' % f)
        fac = sub[r, 0] / pods[f].modes[:, 0]
        if np.abs(fac[:, None] * pods[f].modes - sub[r]).max() > 1e-9 * np.abs(sub).max():
            raise SystemExit('E block of %s is not diag(fac) modes' % f)
        rows[f] = r[0]
        w('#define PK_ROW_%s %d\n' % (f.upper(), r[0]))
        w(carray('pk_fac_%s' % f, fac))
        w(carray('pk_modes_%s' % f, pods[f].modes))          # row-major (nodes, modes)
        w(carray('pk_mean_%s' % f, pods[f].mean))
    iT = np.flatnonzero(rom.eT)
    if len(iT) != 1:
        raise SystemExit('expected one temperature state')
    w('#define PK_ROW_T %d\n' % iT[0])
    w('static const pk_real pk_eT = %.17g;\n' % rom.eT[iT[0]])
    w(carray('pk_e0', rom.e0))
    w(carray('pk_e_floor', rom.e_floor))
    if rom.s_e.start != rows['ce']:
        raise SystemExit('electrolyte rows of E and of the state differ')
    # Arrhenius diffusivities D(T) = D1 exp(slope (1/T - 1/T1))
    for e in ('n', 'p'):
        T1, T2 = 263.15, 333.15
        D1 = rom.D[e](T1)
        slope = np.log(rom.D[e](T2) / D1) / (1 / T2 - 1 / T1)
        w('static const double pk_D1_%s = %.17g, pk_Dslope_%s = %.17g;\n' % (e, D1, e, slope))
        w(carray('pk_K_%s' % e, rom.K[e]))
        w(carray('pk_k_%s' % e, rom.k[e]))
        w(carray('pk_Bt_%s' % e, rom.Bt[e]))
    w('#define PK_DT1 263.15\n')
    w(carray('pk_Pe', rom.Pe))
    w(carray('pk_ya_rest', rom.ya_rest))
    # fallback: uniform interfacial current density j = sign I cj_e
    p = rom.params
    area = float(p['Electrode height [m]']) * float(p['Electrode width [m]'])
    for e, R, Lx in (('n', 'Negative particle radius [m]', rom.L[0]), ('p', 'Positive particle radius [m]', rom.L[2])):
        w('static const double pk_cj_%s = %.17g;\n' % (e, 1.0 / (area * 3 * rom.eps_s[e] / float(p[R]) * Lx)))
    # filter
    for j, (h, c, ref) in enumerate(ekf.rows):
        w(carray('pk_li_h%d' % j, h))
        w('static const pk_real pk_li_c%d = %.17g, pk_li_ref%d = %.17g;\n' % (j, c, j, ref))
    w('static const double pk_li_sigma = %.17g;\n' % ekf.li_sigma)
    g, c = ekf.soc_map(d)
    w(carray('pk_soc_g', g))
    w('static const pk_real pk_soc_c = %.17g;\n' % c)
    w(carray('pk_p0', ekf.p0))
    w(carray('pk_q_rate', ekf.q_rate))
    w('static const double pk_sigma_v = %.17g, pk_theta = %.17g, pk_gate = %.17g, pk_fb_inflation = %.17g;\n' % (
        ekf.sigma_v, ekf.theta, ekf.gate, ekf.fallback_inflation))
    w('#define PK_ITER %d\n' % ekf.iterations)
    w('#endif\n')
    with open(os.path.join(GEN, 'pk_data.h'), 'w') as fh:
        fh.write(''.join(L))

    # --- test inputs and initial state (exact start) ----------------------------------
    lam = [pods[f].energy for f in podrom.FIELDS]
    P0 = np.concatenate([np.full(k, l[k:].sum() / k) for l, k in zip(lam, rom.sizes)])
    x0 = rom.encode(d, 0)
    K = len(d['t'])
    with open(os.path.join(GEN, a.id + '.bin'), 'wb') as fh:
        fh.write(struct.pack('<ii', K, n_a))
        for v in (d['I'], d['T'], d['I_meas'], d['V_meas'], x0, P0):
            fh.write(np.asarray(v, '<f8').tobytes())
    # check of the exported temperature law
    for e in ('n', 'p'):
        print('D_%s(298.15): %.6e' % (e, rom.D[e](298.15)))
    print('wrote', GEN, '| K =', K, '| n_a =', n_a, '| nd =', nd, '| na =', na)


if __name__ == '__main__':
    main()
