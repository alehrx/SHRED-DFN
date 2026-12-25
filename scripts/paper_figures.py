"""
paper_figures.py
================
Figures of the results, from the trained networks and the results of the other scripts.

    python scripts/paper_figures.py [--only search ldp]      -> results/paper/<name>.png and .pdf, at the printed size

    pod         (Fig. 3)  POD of the training snapshots: snapshots and modes of c_e, choice of the rank, expansion of a snapshot
    search      (Fig. 5)  Optuna trials, and training of the three networks
    fields      (Fig. 6)  inputs, DFN and reconstructed fields, their error and profiles on one test trajectory
    confidence  (Fig. 7)  signals and SOC with its 95 % band on three test cases          (scripts/band.py)
    ldp         (Fig. 8)  LDP from the reconstructed fields on two charges                (scripts/ldp.py)
    lag         (Fig. 9)  errors against the window length                                (scripts/evaluate.py window_L*_s42)
    kalman      (Fig. 11) accuracy and cost against the Kalman filters                    (scripts/evaluate.py, podekf.py)

Style in paper.mplstyle. Colours: red, green and blue for the negative electrode, the positive electrode and the electrolyte,
vermilion for the LDP, near black for the DFN model, purple for the reduced-order model.
"""
import argparse
import json
import logging
import os
import shutil
import subprocess
import sys

import matplotlib
import matplotlib.font_manager
import matplotlib.ticker
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from scipy.stats import norm  # noqa: E402

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(SCRIPT_DIR, os.pardir))
sys.path[:0] = [ROOT, SCRIPT_DIR]
from srcs import data, protocols  # noqa: E402
from srcs.observer import Observer  # noqa: E402

logging.getLogger('fontTools').setLevel(logging.ERROR)

plt.style.use(os.path.join(ROOT, 'paper.mplstyle'))
# the Latin Modern fonts of the TeX distribution, named by paper.mplstyle (the text font of the paper, elsarticle)
for _f in ('regular', 'bold', 'italic', 'bolditalic'):
    _p = shutil.which('kpsewhich') and subprocess.run(['kpsewhich', 'lmroman10-%s.otf' % _f], capture_output=True,
                                                      text=True).stdout.strip()
    if _p:
        matplotlib.font_manager.fontManager.addfont(_p)

TITLE, LABEL, SMALL = 9, 8, 7     # the three font sizes of every figure (pt): panel titles, axis labels, the rest
mm = 1 / 25.4
WIDE15 = 140 * mm                       # one column and a half of the journal page
ONE = 90 * mm                           # one column
OUT = os.path.join(ROOT, 'results', 'paper')
NAME = 'OKane2022'
MODEL = 'rom_L300'
SEEDS = (42, 44, 45)
Z95 = norm.ppf(0.975)

# colours shared with the TikZ figures (paper/figures/colors.tex): the three fields as in the sketch of the cell,
# vermilion for the lithium deposition potential, greys for collector and context, near black for the DFN reference;
# purple is the ROM. Temperature and the size of the window are tones of the ROM purple, time instants are greys.
NEG, POS, ELY = '#B4372B', '#23804A', '#0072B2'
NEG_FILL, ELY_FILL, COLLECTOR = '#F2B8B1', '#E2EDF8', '#8C8C8C'
ROM, BAND, DFN, GREY, LIGHT, LDPC = '#6A3D9A', '#CAB2D6', '#2B2B2B', '#8C8C8C', '#E6E6E6', '#D55E00'
TEMP = '#A6761D'                         # measured temperature
FIELD = {'cn': NEG, 'cp': POS, 'ce': ELY}
FIELD_MAP = {'cn': LinearSegmentedColormap.from_list('cn', ['#FDF1EF', NEG_FILL, NEG, '#5E1710']),
             'cp': LinearSegmentedColormap.from_list('cp', ['#F0F9F2', '#A9DDB3', POS, '#0E4425']),
             'ce': LinearSegmentedColormap.from_list('ce', ['#F0F6FB', '#9CC7E6', ELY, '#003A5D'])}
ERROR_MAP = LinearSegmentedColormap.from_list('error', ['#2B2B2B', '#9A9A9A', '#FFFFFF', '#B79AD0', '#4A2470'])
GREYS = LinearSegmentedColormap.from_list('time', ['#ABABAB', '#2B2B2B'])
TEMPS = protocols.TEMPERATURES


def tint(color, share):
    """`color` mixed with white: share 1 is the colour itself."""
    import matplotlib.colors as mc
    c = np.array(mc.to_rgb(color))
    return tuple(1 - share * (1 - c))


NAMES = {'dst': 'DST', 'udds': 'UDDS', 'us06': 'US06', 'udds_fc2': 'UDDS + 2C', 'udds_fc3': 'UDDS + 3C'}


def tlabel(T):
    return ('%d' % T).replace('-', '−')


def save(fig, name):
    os.makedirs(OUT, exist_ok=True)
    for ext in ('png', 'pdf'):
        fig.savefig(os.path.join(OUT, '%s.%s' % (name, ext)))
    plt.close(fig)
    print('written', os.path.relpath(os.path.join(OUT, name + '.png'), ROOT))


def panel(ax, letter, title=''):
    """Bold panel letter in brackets, then a short title, top left: as in the TikZ figures."""
    ax.set_title(r'$\mathbf{(%s)}$ %s' % (letter, title), loc='left', fontsize=TITLE, pad=5)


def path(*parts):
    return os.path.join(ROOT, 'results', NAME, *parts)


def history(model):
    s = torch.load(path(model + '.pt'), map_location='cpu', weights_only=False)
    return s['history'], s.get('best_step', s.get('best_epoch'))


# ---------------------------------------------------------------------------------------------------------------------
def macs(lag, hidden, layers, decoder_layers, decoder_width, n_in=3, n_out=26):
    """Multiply-accumulate operations of one estimate: the LSTM over the whole window, then the decoder."""
    lstm = lag * sum(4 * hidden * ((n_in if i == 0 else hidden) + hidden) for i in range(layers))
    widths = [hidden] + [decoder_width] * decoder_layers + [n_out]
    return lstm + sum(a * b for a, b in zip(widths[:-1], widths[1:]))


def trials(tag=None):
    """The trials of the Optuna study: lowest validation loss, cost of one estimate and Pareto front."""
    import optuna
    import tune
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    T = pd.DataFrame([dict(trial=t.number, state=t.state.name, **t.params, MMACs=macs(**t.params) / 1e6,
                           value=t.value if t.state.name == 'COMPLETE' else min(t.intermediate_values.values()))
                      for t in tune.study(NAME, tag).trials if t.state.name in ('COMPLETE', 'PRUNED')])
    ok = T[T.state == 'COMPLETE'].sort_values(['MMACs', 'value'])
    return T.assign(pareto=T.trial.isin(ok[ok.value < ok.value.cummin().shift(fill_value=np.inf)].trial))


def search(tag=None):
    """The search and the training of the network of the paper. (a) Validation loss of every
    Optuna trial in the order they ran; (b) the same trials against the operations per estimate, with the Pareto front;
    (c) training and validation loss of the three networks, one colour per seed: the
    stars are the retained checkpoints and each curve ends at the early stop."""
    T_ = trials(tag)
    sel = T_.loc[T_[T_.state == 'COMPLETE'].value.idxmin()]
    ok, pr = T_[T_.state == 'COMPLETE'], T_[T_.state == 'PRUNED']
    front = T_[T_.pareto].sort_values('MMACs')
    tone_ = '#A3A3A3'
    fig = plt.figure(figsize=(WIDE15, 84 * mm), layout='constrained')
    g = fig.add_gridspec(2, 2, width_ratios=(1, 1.15), height_ratios=(1, 1.4))
    a, b, c = fig.add_subplot(g[0, 0]), fig.add_subplot(g[0, 1]), fig.add_subplot(g[1, :])
    for ax, x in ((a, 'trial'), (b, 'MMACs')):
        ax.scatter(ok[x], ok.value, s=16, color=tone_, lw=0, zorder=3, label='trials')
        ax.scatter(pr[x], pr.value, s=12, facecolor='white', edgecolor=tone_, lw=0.6, zorder=2, label='pruned')
        ax.scatter(sel[x], sel.value, s=22, color=DFN, lw=0, zorder=4, label='best')
    best = np.minimum.accumulate(ok.value.values)
    end = T_.trial.max() + 0.5
    a.step(np.r_[ok.trial.values, end], np.r_[best, best[-1]], where='post', color=GREY, lw=0.8, zorder=1)
    a.annotate('lowest so far', (end, best[-1]), xytext=(0, -3), textcoords='offset points', ha='right', va='top',
               fontsize=SMALL, color=GREY)
    a.set(yscale='log', xlabel='Trial', ylabel='Validation loss', xlim=(-0.8, end + 0.3), ylim=(1e-3, 3e-2))
    b.plot(front.MMACs, front.value, color=ROM, lw=0.8, marker='o', ms=6.5, mfc='none', mec=ROM, mew=0.7, zorder=1,
           label='Pareto front')
    b.set(xscale='log', yscale='log', xlabel='Operations per estimate (million MACs)', ylim=(1e-3, 3e-2),
          xlim=(T_.MMACs.min() / 1.4, T_.MMACs.max() * 1.4))
    ticks = [5, 10, 20, 50, 100, 200, 500]
    b.xaxis.set_minor_locator(matplotlib.ticker.NullLocator())
    b.set_xticks(ticks, ['%d' % t for t in ticks])
    fig.legend(*b.get_legend_handles_labels(), loc='outside upper center', ncol=4, columnspacing=2.5)
    panel(a, 'a', 'Hyper-parameter search')
    panel(b, 'b', 'Cost and accuracy')

    H = {s: history('%s_s%d' % (MODEL, s)) for s in SEEDS}
    n = max(len(h) for h, _ in H.values())
    tone = dict(zip(SEEDS, ('#0072B2', '#E69F00', ROM)))                 # colour-blind safe, one per network
    shape = dict(zip(SEEDS, ('o', 's', '^')))
    for k, s in enumerate(SEEDS):
        h, best = H[s]
        e = np.arange(len(h))
        c.plot(e, h[:, 0], color=tone[s], lw=0.5, ls=(0, (4, 2)), marker=shape[s], ms=2.6, mfc='white', mew=0.5,
               markevery=(5 * k or 15, 15), zorder=1)
        c.plot(e, h[:, 1], color=tone[s], lw=0.6, marker=shape[s], ms=2.6, mew=0, markevery=(5 * k or 15, 15), zorder=2)
        c.plot(best, h[best, 1], marker='*', ms=8, mfc=tone[s], mec='white', mew=0.6, ls='none', zorder=4)
    c.set(yscale='log', ylabel='Loss', xlabel='Epoch', ylim=(1e-3, 1e-1), xlim=(0, n + 5))
    c.legend(handles=[Line2D([], [], color=tone[s], lw=0.8, marker=shape[s], ms=4, label='Network %d' % (k + 1))
                      for k, s in enumerate(SEEDS)] +
             [Line2D([], [], color=GREY, lw=0.6, ls=(0, (4, 2)), label='Training'),
              Line2D([], [], color=GREY, lw=0.6, label='Validation'),
              Line2D([], [], color=GREY, lw=0, marker='*', ms=8, mec='white', mew=0.4, label='Best')],
             loc='upper right', ncol=2, columnspacing=1.0, fontsize=SMALL)
    panel(c, 'c', 'Final training of the best candidate')
    save(fig, 'search')


# ---------------------------------------------------------------------------------------------------------------------
def fields(id_='udds_10C', model='%s_s%d' % (MODEL, SEEDS[0])):
    d = data.read(data.file(NAME, 'test', id_))
    f = Observer.load(path(model + '.pt')).reconstruct(d)
    t = d['t'] / 3600
    x = d['x'] * 1e6
    n_n, n_s, _ = d['n_x']
    k = [int(q * (len(t) - 1)) for q in (0.15, 0.4, 0.65, 0.9)]          # the four instants of the profiles
    share = (0.4, 0.6, 0.8, 1.0)                                        # the four instants, light to dark
    cols = (('$c_{s,n} / c_{s,n}^{max}$, surface', d['cn'][..., -1], f['cn'][..., -1], x[:n_n],
             '% of $c_{s,n}^{max}$', 'cn'),
            ('$c_{s,p} / c_{s,p}^{max}$, surface', d['cp'][..., -1], f['cp'][..., -1], x[n_n + n_s:],
             '% of $c_{s,p}^{max}$', 'cp'),
            ('$c_e / c_{e,0}$', d['ce'], f['ce'], x, '% of $c_{e,0}$', 'ce'))

    fig = plt.figure(figsize=(WIDE15, 146 * mm))
    outer = fig.add_gridspec(3, 1, height_ratios=[1.4, 3.2, 1.1], left=0.07, right=0.93, top=0.96, bottom=0.05,
                             hspace=0.36)
    ratios = [1, 0.035, 0.40] * 2 + [1, 0.035]
    maps = outer[1].subgridspec(3, 8, width_ratios=ratios, hspace=0.1, wspace=0.08)
    prof = outer[2].subgridspec(1, 8, width_ratios=ratios, wspace=0.08)
    strips = outer[0].subgridspec(3, 1, hspace=0.18)
    s = fig.add_subplot(strips[0])
    s.plot(t, d['I'] / d['capacity'], color=GREY, lw=0.4)
    v = fig.add_subplot(strips[1])
    v.plot(t, d['V'], color=DFN, lw=0.6)
    w = fig.add_subplot(strips[2])
    w.plot(t, d['T'], color=TEMP, lw=0.5)
    for q, lab in ((s, '$I$ (C)'), (v, '$V$ (V)'), (w, '$T$ (°C)')):
        q.set_xlim(t[0], t[-1])
        q.set_ylabel(lab)
        q.tick_params(labelbottom=q is w)
        for i, j in enumerate(k):
            q.axvline(t[j], color=tint(DFN, share[i]), lw=0.8, ls='--')
    w.set_xlabel('Time (h)')
    fig.align_ylabels([s, v, w])
    for i, j in enumerate(k):
        s.text(t[j], 1.02, str(i + 1), color=DFN, transform=s.get_xaxis_transform(), ha='center', va='bottom',
               fontsize=SMALL, fontweight='bold')
    panel(s, 'a', 'Inputs: UDDS at 10 °C')
    s.title.set_position((0.0, 1.0))
    s.set_title(s.get_title(loc='left'), loc='left', fontsize=TITLE, pad=13)

    for j, (title, u, w, xx, unit, key) in enumerate(cols):
        lo, hi = min(u.min(), w.min()), max(u.max(), w.max())
        ax = [fig.add_subplot(maps[i, 3 * j]) for i in range(3)]
        for a, zz, lab in ((ax[0], u, 'DFN'), (ax[1], w, 'SHRED-ROM')):
            im = a.pcolormesh(t, xx, zz.T, vmin=lo, vmax=hi, cmap=FIELD_MAP[key], shading='nearest', rasterized=True)
            a.text(0.02, 0.92, lab, transform=a.transAxes, fontsize=SMALL, va='top',
                   bbox=dict(fc='w', ec='none', alpha=0.75, pad=0.6))
        cb = fig.colorbar(im, cax=fig.add_subplot(maps[:2, 3 * j + 1]))
        cb.outline.set_visible(False)
        e = 100 * (w - u)
        lim = np.percentile(np.abs(e), 99.5)
        im = ax[2].pcolormesh(t, xx, e.T, cmap=ERROR_MAP, vmin=-lim, vmax=lim, shading='nearest', rasterized=True)
        ax[2].text(0.02, 0.92, 'Error (%s)' % unit, transform=ax[2].transAxes, fontsize=SMALL, va='top',
                   bbox=dict(fc='w', ec='none', alpha=0.75, pad=0.6))
        cb = fig.colorbar(im, cax=fig.add_subplot(maps[2, 3 * j + 1]))
        cb.outline.set_visible(False)
        if j == 2:
            for a in ax:
                for bnd in (x[n_n] - 0.5 * (x[n_n] - x[n_n - 1]), x[n_n + n_s] - 0.5 * (x[n_n + n_s] - x[n_n + n_s - 1])):
                    a.axhline(bnd, color=DFN, lw=0.5, ls=':')
        for a in ax:
            a.set_xlim(t[0], t[-1])
            a.tick_params(labelbottom=a is ax[2])
            a.set_ylabel('$x$ (µm)' if j == 0 else '')
            for sp in a.spines.values():
                sp.set_visible(False)
        ax[2].set_xlabel('Time (h)')
        panel(ax[0], 'bcd'[j], title)

        # below the maps: for the particles the radial profile at one x, which the maps of the surface do not show
        # (the particle next to the separator, where the reaction is strongest); for the electrolyte the profile in x
        p = fig.add_subplot(prof[0, 3 * j])
        if key == 'ce':
            ab, pu, pw, xlabel = xx, u, w, '$x$ (µm)'
        else:
            e = d['r_edges_' + key[1]]
            ab, node = 0.5 * (e[:-1] + e[1:]) / e[-1], -1 if key == 'cn' else 0
            pu, pw, xlabel = d[key][:, node, :], f[key][:, node, :], '$r / R_%s$' % key[1]
        for i, n in enumerate(k):
            c = tint(FIELD[key], share[i])
            p.plot(ab, pu[n], color=c, lw=1.0)
            p.plot(ab, pw[n], color=c, lw=0, marker='o', ms=2.2, mfc='white', mew=0.6)
        p.set(xlabel=xlabel, ylabel={'cn': '$c_{s,n} / c_{s,n}^{max}$', 'cp': '$c_{s,p} / c_{s,p}^{max}$',
                                     'ce': '$c_e / c_{e,0}$'}[key])
        p.margins(x=0.06)
        # the number of each instant at the right of the panel, at the height where its DFN profile ends, the labels
        # moved apart where the profiles end close to each other
        p.autoscale_view()
        y0, y1 = p.get_ylim()
        ends = sorted(((pu[n][-1] - y0) / (y1 - y0), i) for i, n in enumerate(k))
        gap, at = 0.12, []
        for yf, i in ends:
            at.append([max(yf, at[-1][0] + gap) if at else yf, i])
        over = at[-1][0] - 1.0
        if over > 0:                                                    # pushed above the top: shift all down
            for q in at:
                q[0] -= over
            for m in range(len(at) - 2, -1, -1):
                at[m][0] = min(at[m][0], at[m + 1][0] - gap)
        for yf, i in at:
            p.annotate(str(i + 1), (1.03, yf), xycoords='axes fraction', ha='left', va='center', fontsize=SMALL,
                       fontweight='bold', color=DFN)
        if j == 2:
            p.legend(handles=[Line2D([], [], color=GREY, lw=1.0, label='DFN'),
                              Line2D([], [], color=GREY, lw=0, marker='o', ms=2.2, mfc='none', mew=0.6,
                                     label='SHRED-ROM')], loc='upper right', bbox_to_anchor=(1.2, 1.04))
        panel(p, 'efg'[j], 'Along $x$, instants 1–4' if key == 'ce' else 'Along $r$, at the separator')
    save(fig, 'fields')


# ---------------------------------------------------------------------------------------------------------------------
def confidence(cases=('dst_0C', 'udds_fc2_25C', 'us06_50C')):
    """SOC (average of the two electrodes) with its 95 % band on three test cases at 0, 25 and 50 C, one per drive cycle,
    under the signals the networks read (current, voltage and cell temperature); the band comes from the spread of the
    ensemble and from the voltage residual (scripts/band.py). The case in the middle holds the charge as well and is wider,
    on the time scale of the others."""
    import band
    test = {i: data.read(data.file(NAME, 'test', i)) for i in cases}
    Zb = np.load(path(MODEL + '_band.npz'))
    with open(path(MODEL + '_band.json')) as f:
        p_ = json.load(f)
    hours = [test[i]['t'][-1] / 3600 for i in cases]
    fig = plt.figure(figsize=(WIDE15, 86 * mm), layout='constrained')
    gs = fig.add_gridspec(4, len(cases), height_ratios=[0.5, 0.5, 0.5, 1.3], width_ratios=hours)
    a0 = None                                                                   # one y scale for the SOC
    for j, id_ in enumerate(cases):
        d = test[id_]
        t = d['t'] / 3600
        o = {q: Zb['%s|%s' % (id_, q)] for q in ('soc', 'soc_true', 'spread', 'V', 'v')}
        true, m = 100 * o['soc_true'], 100 * o['soc']
        err, spread, res = band.terms(o)
        half = Z95 * band.sigma(p_, spread, res)
        i_ = fig.add_subplot(gs[0, j])
        v_, w_ = (fig.add_subplot(gs[r, j], sharex=i_) for r in range(1, 3))
        a = fig.add_subplot(gs[3, j], sharex=i_, sharey=a0)
        a0 = a0 or a
        i_.plot(t, d['I'] / d['capacity'], color=GREY, lw=0.5)
        v_.plot(t, d['V'], color=DFN, lw=0.6)
        v_.set_ylim(2.4, 4.3)
        w_.plot(t, d['T'], color=TEMP, lw=0.5)
        a.fill_between(t, m - half, m + half, color=BAND, alpha=0.7, lw=0, label='95 % band')
        a.plot(t, true, color=DFN, lw=1.0, label='DFN')
        a.plot(t, m, color=ROM, lw=0.8, ls='--', label='SHRED-ROM (ensemble mean)')
        for q in (i_, v_, w_, a):
            q.set_xlim(t[0], t[-1])
        i_.set_xticks(range(int(t[-1]) + 1))
        p, T = id_.rsplit('_', 1)
        panel(i_, 'abcd'[j], '%s, %s °C' % (NAMES[p] + (' charge' if '_fc' in p else ''), tlabel(int(T[:-1]))))
        for q in (i_, v_, w_):
            q.tick_params(labelbottom=False)
        a.set_xlabel('Time (h)')
        if j == 0:
            i_.set_ylabel('$I$ (C)')
            v_.set_ylabel('$V$ (V)')
            w_.set_ylabel('$T$ (°C)')
            a.set_ylabel('SOC (%)')
            fig.legend(*a.get_legend_handles_labels(), loc='outside upper center', ncol=3)
    fig.align_ylabels()
    save(fig, 'confidence')


# ---------------------------------------------------------------------------------------------------------------------
LAGS = (6, 30, 60, 120, 240, 300, 360)


def lag():
    """Errors on the test set against the window length: the selected network trained with the same recipe and seed for windows
    from 1 to 60 min (window_L<L>_s42), without the partial and the short-step cycles. Mean over the test trajectories of the
    RMS errors of the three fields and of the SOC. Upper axis: operations per estimate."""
    rows = []
    for L in LAGS:
        R = pd.read_csv(path('window_L%d_s%d_metrics.csv' % (L, SEEDS[0])))
        rows.append(dict(min=L * protocols.DT / 60, soc=R.soc.mean(), **{k: R['rmse_' + k].mean() for k in FIELD}))
    R = pd.DataFrame(rows)
    fig, b = plt.subplots(figsize=(ONE, 60 * mm), layout='constrained')
    for k, lab in (('cn', '$c_{s,n}$'), ('cp', '$c_{s,p}$'), ('ce', '$c_e$')):
        b.plot(R['min'], R[k], color=FIELD[k], lw=1.2, marker='o', ms=4, label=lab)
    b.plot(R['min'], R.soc, color=DFN, lw=1.2, ls='--', marker='s', ms=3.5, mfc='white', label='SOC')
    b.legend(loc='upper right')
    b.set(xlabel='Window length (min)', ylabel='RMS error (%)', xlim=(0, 62), ylim=(0, np.ceil(R[['cn', 'cp', 'ce']].max().max())))
    b.set_xticks([1, 5, 10, 20, 40, 50, 60])
    u = b.secondary_xaxis('top')
    u.set_xticks(R['min'], ['%.0f' % (macs(L, 128, 3, 1, 320) / 1e6) for L in LAGS])
    u.set_xlabel('Operations per estimate (million MACs)')
    save(fig, 'lag')


# ---------------------------------------------------------------------------------------------------------------------
def snapshots(protocol='cycle_1C', T=25, n=200):
    """What Fig. 3 needs of the training set (the one of the POD bases): a random subset of the snapshots of c_e and the
    snapshot in the middle of the 1C charge. Kept in results/<set>/snapshots.npz, so that the figure can be drawn without the
    training set."""
    f = path('snapshots.npz')
    if os.path.exists(data.file(NAME, 'train', '%s_%dC' % (protocol, T))):
        train = data.load(NAME, 'train', dynamic=False)
        X = np.concatenate([data.field(d, 'ce') for d in train])
        d = next(d for d in train if d['id'] == '%s_%dC' % (protocol, T))
        ch = np.flatnonzero(d['I'] / d['capacity'] < -0.9)                 # current positive on discharge
        np.savez_compressed(f, X=X[np.random.default_rng(0).choice(len(X), n, replace=False)], u=d['ce'][ch[len(ch) // 2]],
                            x=d['x'], n_x=d['n_x'])
    return dict(np.load(f))


def pod(T=25, r_show=16):
    """The POD behind the ROM, from the training snapshots and the basis stored with the first network. (a) Training
    snapshots of c_e (a random subset) and their mean; (b) first modes of c_e; (c) rms projection error against the number
    of modes, with the tolerance that fixes the rank; (d) the expansion of one snapshot of c_e: mean, first two terms, last
    term and the sum of the r_f terms on the snapshot. The bases come from the training set without the partial and the
    short-step cycles."""
    S0 = snapshots()
    pods = torch.load(path('%s_s%d.pt' % (MODEL, SEEDS[0])), map_location='cpu', weights_only=False)['pods']
    x, X, u = S0['x'] * 1e6, S0['X'], S0['u']
    n_n, n_s = (int(n) for n in S0['n_x'][:2])
    sep = (0.5 * (x[n_n - 1] + x[n_n]), 0.5 * (x[n_n + n_s - 1] + x[n_n + n_s]))
    L = x[-1] + 0.5 * (x[-1] - x[-2])
    mean, lam = pods['ce']['mean'], pods['ce']['energy']
    Psi = pods['ce']['modes'] * np.sign(pods['ce']['modes'][0])            # sign: positive at the negative collector
    a = (u - mean) @ Psi
    r_f = Psi.shape[1]
    blues = [FIELD_MAP['ce'](v) for v in (0.97, 0.76, 0.58, 0.40)]

    def bounds(ax):
        for v in sep:
            ax.axvline(v, color=GREY, lw=0.5, ls=':', zorder=0)

    fig = plt.figure(figsize=(WIDE15, 88 * mm), layout='constrained')
    top, mid = fig.subfigures(2, 1, height_ratios=(1.2, 1), hspace=0.04)

    # (a)-(c): snapshots, modes, choice of the rank
    A, B, C = top.subplots(1, 3)
    A.plot(x, X.T, color=FIELD_MAP['ce'](0.45), lw=0.35, alpha=0.35)
    A.plot(x, mean, color=DFN, lw=1.4)
    A.legend(handles=[Line2D([], [], color=FIELD_MAP['ce'](0.45), lw=0.6, label='snapshots'),
                      Line2D([], [], color=DFN, lw=1.4, label=r'their mean $\bar{\mathbf{u}}_f$')], loc='upper center', fontsize=SMALL)
    A.set(xlabel='$x$ (µm)', ylabel='$c_e / c_{e,0}$', xlim=(0, L))
    A.set_ylim(bottom=0)
    bounds(A)
    panel(A, 'a', 'Training snapshots of $c_e$')
    for i in range(4):
        B.plot(x, Psi[:, i], color=blues[i], lw=1.2, label=r'$\psi_{%d}$' % (i + 1))
    B.axhline(0, color=GREY, lw=0.5, zorder=0)
    B.legend(ncol=2, loc='upper center', fontsize=SMALL)
    B.set(xlabel='$x$ (µm)', ylabel='Mode (−)', xlim=(0, L))
    lo, hi = B.get_ylim()
    B.set_ylim(lo, hi + 0.22 * (hi - lo))
    bounds(B)
    panel(B, 'b', 'First modes of $c_e$')
    left = np.sqrt((lam.sum() - np.cumsum(lam)).clip(min=0) / len(lam))    # rms error with 1, 2, ... modes
    C.semilogy(np.arange(1, r_show + 1), left[:r_show], color=ELY, lw=0.9, marker='o', ms=2.6, mfc='white', mew=0.7)
    C.plot([r_f, r_f], [1e-5, left[r_f - 1]], color=ELY, lw=0.6, ls=':')
    C.plot(r_f, left[r_f - 1], 'o', color=ELY, ms=4.5)
    C.text(r_f + 0.4, 2.2e-5, '$n_f$', color=ELY, ha='left', va='center', fontsize=LABEL)
    C.axhline(1e-3, color=DFN, lw=0.7, ls='--')
    C.text(r_show, 1.25e-3, 'tolerance $10^{-3}$', ha='right', va='bottom', fontsize=SMALL)
    C.set(xlabel='Modes retained', ylabel='RMS projection error', ylim=(1e-5, 0.5), xlim=(0.3, r_show + 0.5))
    C.set_xticks([1, 4, 8, 12, 16])
    panel(C, 'c', 'Choice of the rank $n_f$')

    # (d): one snapshot as the mean plus one mode after the other, up to the r_f terms
    mid.suptitle(r'$\mathbf{(d)}$ POD expansion of one snapshot of $c_e$ (1C charge at %d °C)' % T, x=0.055, ha='left',
                 fontsize=TITLE)
    rec = mean + Psi @ a                                                    # the sum of the r_f terms
    y0, y1 = min(u.min(), rec.min()), max(u.max(), rec.max())
    y0, y1 = y0 - 0.06 * (y1 - y0), y1 + 0.06 * (y1 - y0)
    terms = [a[i] * Psi[:, i] for i in range(2)]
    t0, t1 = min(v.min() for v in terms), max(v.max() for v in terms)
    span = max(y1 - y0, 1.12 * (t1 - t0))                                  # one span for all the panels of (d)
    y0, y1 = 0.5 * (y0 + y1 - span), 0.5 * (y0 + y1 + span)
    t0, t1 = 0.5 * (t0 + t1 - span), 0.5 * (t0 + t1 + span)
    gs = mid.add_gridspec(1, 9, width_ratios=(1, 0.05, 1, 0.05, 1, 0.05, 1, 1.9, 1))
    ax = [mid.add_subplot(gs[0, j]) for j in range(9)]
    for q, sym in zip(ax[1:6:2], ('≈', '+', '+')):
        q.axis('off')
        q.text(0.5, 0.5, sym, ha='center', va='center', fontsize=TITLE, transform=q.transAxes)
    S, M, E, last = ax[0], ax[2], ax[7], ax[8]
    E.axis('off')                                                           # + ... + the last term =, written below
    S.plot(x, u, color=ELY, lw=1.4)
    S.set_title('snapshot\n' + r'$\mathbf{u}_{f,k}$', loc='center', fontsize=LABEL)
    M.plot(x, mean, color=DFN, lw=1.4)
    M.set_title('mean\n' + r'$\bar{\mathbf{u}}_f$', loc='center', fontsize=LABEL)
    for i, q in enumerate((ax[4], ax[6])):
        q.plot(x, terms[i], color=blues[i], lw=1.3)
        q.axhline(0, color=GREY, lw=0.5, zorder=0)
        q.set_title(r'$a_{%d}\,\psi_{%d}$' % (i + 1, i + 1) + '\n' + ('$a_{%d}$ = %+.2f' % (i + 1, a[i])).replace('-', '−'),
                    loc='center', fontsize=LABEL)
        q.set_ylim(t0, t1)
        q.spines['left'].set_visible(False)
        q.set_yticks([])
    last.plot(x, u, color=ELY, lw=1.4, label='snapshot')
    last.plot(x[1::3], rec[1::3], 'o', color=DFN, ms=2.8, mfc='white', mew=0.6, label='sum of the $n_f$ terms', zorder=3)
    last.set_title('mean + first\n$n_f$ terms', loc='center', fontsize=LABEL)
    last.legend(loc='center left', bbox_to_anchor=(1.0, 0.5), fontsize=SMALL, handlelength=1.2)
    for q in (S, M, last):
        q.set_ylim(y0, y1)
    M.set_yticklabels([])
    last.set_yticklabels([])
    S.set_ylabel('$c_e / c_{e,0}$')
    for q in (S, M, ax[4], ax[6], last):
        q.set(xlabel='$x$ (µm)', xlim=(0, L))
        q.set_xticks([0, 170])
        bounds(q)

    fig.canvas.draw()
    fig.set_layout_engine('none')
    inv = fig.transFigure.inverted()
    # + ... + the last term =, spread over the whole gap between the second term and the sum
    g0, g1 = inv.transform_bbox(ax[6].get_window_extent()).x1, inv.transform_bbox(last.get_window_extent()).x0
    e = inv.transform_bbox(E.get_window_extent())
    for xe, sym in ((0.13, '+'), (0.24, r'$\cdots$'), (0.35, '+'), (0.88, '=')):
        fig.text(g0 + xe * (g1 - g0), 0.5 * (e.y0 + e.y1), sym, ha='center', va='center', fontsize=TITLE)
    fig.text(g0 + 0.61 * (g1 - g0), 0.5 * (e.y0 + e.y1), r'$a_{n_f}\,\psi_{n_f}$', ha='center', va='center', fontsize=LABEL)
    save(fig, 'pod')


# ---------------------------------------------------------------------------------------------------------------------
def anode_strip(fig, ax, x_n, R_p, title, size=0.5):
    """The anode drawn above the axes `ax` (x in um from the current collector): collector, particles in the
    electrolyte, separator; `title` goes above it. Particles drawn at `size` times their radius (1 = to scale)."""
    from matplotlib.patches import Circle, Rectangle
    fig.canvas.draw()
    fig.set_layout_engine('none')
    box = ax.get_position()
    lo, hi = ax.get_xlim()
    R_p = size * R_p
    h = 2 * R_p + 2.4 * size                                           # um
    W, H = fig.get_size_inches()
    sa = fig.add_axes([box.x0, box.y1 + 0.006, box.width, box.width * W / H * h / (hi - lo)])
    sa.set(xlim=(lo, hi), ylim=(0, h))
    sa.axis('off')
    sa.add_patch(Rectangle((lo, 0), -lo, h, fc=COLLECTOR, ec=DFN, lw=0.4))
    sa.add_patch(Rectangle((0, 0), x_n, h, fc=ELY_FILL, ec=DFN, lw=0.4))
    sa.add_patch(Rectangle((x_n, 0), hi - x_n, h, fc='white', ec=GREY, lw=0, hatch='/////'))
    sa.add_patch(Rectangle((x_n, 0), hi - x_n, h, fc='none', ec=DFN, lw=0.4))
    n = int(x_n // (2 * R_p + 0.6 * size))
    for cc in (np.arange(n) + 0.5) * x_n / n:
        sa.add_patch(Circle((cc, h / 2), R_p, fc=NEG_FILL, ec=NEG, lw=0.4))
    sa.text(lo / 2, h + 0.8, 'Cu', ha='center', va='bottom', fontsize=SMALL)
    sa.text(x_n / 2, h + 0.8, 'negative electrode', ha='center', va='bottom', fontsize=SMALL)
    sa.text((x_n + hi) / 2, h + 0.8, 'separator', ha='center', va='bottom', fontsize=SMALL)
    top = sa.get_position().y1
    fig.text(box.x0, top + 0.027, title, ha='left', va='bottom', fontsize=TITLE)
    return sa


def ldp(cases=(('udds_fc2_25C', '2C charge, 25 °C'), ('udds_fc1_10C', '1C charge, 10 °C'))):
    """LDP along the anode from the reconstructed fields (scripts/ldp.py) on two charges. (a), (b) Current and lowest LDP along
    the electrode in time, with its 95 % band; (c), (d) profile across the thickness at the four instants marked above, under a
    sketch of the anode."""
    import ldp as ldp_script
    from srcs import cells
    Zd = np.load(path(MODEL + '_ldp.npz'))
    with open(path(MODEL + '_ldp.json')) as f:
        p_band = json.load(f)
    G = lambda i, f: Zd['%s|%s' % (i, f)]
    p = cells.parameters(NAME, 25.0)
    x_n, R_p = 1e6 * p['Negative electrode thickness [m]'], 1e6 * p['Negative particle radius [m]']
    pad = (-6.0, 18.0)
    fig = plt.figure(figsize=(WIDE15, 114 * mm), layout='constrained')
    gs = fig.add_gridspec(4, 2, height_ratios=[0.3, 1.0, 0.36, 0.86])
    cur = [fig.add_subplot(gs[0, j]) for j in range(2)]
    trace = [fig.add_subplot(gs[1, j], sharex=cur[j]) for j in range(2)]
    for j in range(2):
        fig.add_subplot(gs[2, j]).axis('off')                          # room for the anode sketches
    prof = [fig.add_subplot(gs[3, j]) for j in range(2)]
    lows, highs, bottom = [], [], []
    for j, (id_, title) in enumerate(cases):
        t, I = G(id_, 't') / 60, G(id_, 'I')
        x = 1e6 * G(id_, 'x')
        true, mu = 1e3 * G(id_, 'true_x'), 1e3 * G(id_, 'mean_x')
        half = Z95 * ldp_script.sigma(p_band, {k: G(id_, k) for k in ('members', 'failed', 'true', 'v', 'V_meas')})
        ch = np.where(I < -0.05)[0]
        runs = np.split(ch, np.where(np.diff(ch) > 1)[0] + 1)          # the main charge, not a regenerative pulse
        ch = max(runs, key=len)
        k0, k1, kmin = ch[0], ch[-1], ch[true[ch, -1].argmin()]
        ks = [k0 + max(int(round(q * (kmin - k0))), 1) for q in (0.15, 0.5)] + [kmin, kmin + (k1 - kmin) // 2]
        tt = t - t[k0]
        shade = [GREYS(n_ / (len(ks) - 1)) for n_ in range(len(ks))]
        q, b = cur[j], trace[j]
        q.axhline(0, color='0.6', lw=0.4)
        q.plot(tt[ch], I[ch], color=GREY, lw=0.9)
        b.axhspan(-400, 0, color=LDPC, alpha=0.07, lw=0)
        b.axhline(0, color=LDPC, lw=0.6)
        e, m = true.min(1), mu.min(1)
        b.fill_between(tt[ch], (m - half)[ch], (m + half)[ch], color=BAND, alpha=0.7, lw=0)
        b.plot(tt[ch], e[ch], color=DFN, lw=1.2)
        b.plot(tt[ch], m[ch], color=ROM, lw=0.8, ls='--')
        for n_, kk in enumerate(ks):
            for ax in (q, b):
                ax.axvline(tt[kk], color=shade[n_], lw=0.8, ls='--', zorder=0)
            q.text(tt[kk], 1.05, str(n_ + 1), transform=q.get_xaxis_transform(), ha='center', va='bottom', fontsize=SMALL,
                   fontweight='bold')
        q.set(xlim=(tt[k0], tt[k1]), ylim=(-2.35, 0.35), yticks=(-2, -1, 0))
        q.tick_params(labelbottom=False)
        panel(q, 'ab'[j], title)
        q.set_title(q.get_title(loc='left'), loc='left', fontsize=TITLE, pad=14)
        b.set_xlabel('Time from the start of the charge (min)')
        lows.append(min(e[ch].min(), m[ch].min()))

        a = prof[j]
        a.axhspan(-400, 0, xmin=-pad[0] / (x_n + pad[1] - pad[0]), xmax=(x_n - pad[0]) / (x_n + pad[1] - pad[0]), color=LDPC,
                  alpha=0.07, lw=0)
        a.axhline(0, color=LDPC, lw=0.6)
        a.axvspan(pad[0], 0, color=LIGHT, lw=0)
        a.axvspan(x_n, x_n + pad[1], color='0.955', lw=0)
        for n_, kk in enumerate(ks):
            a.plot(x, true[kk], color=shade[n_], lw=1.1)
            a.plot(x, mu[kk], color=shade[n_], lw=0, marker='o', ms=2.6, mfc='white', mew=0.6)
        a.set(xlim=(pad[0], x_n + pad[1]), xlabel='Position in the negative electrode, $x$ (µm)')
        y = np.array([true[kk, -1] for kk in ks])
        order = np.argsort(y)
        y = y[order].astype(float)
        for _ in range(50):                                            # numbers at the separator end, kept apart
            for i in range(1, len(y)):
                if y[i] - y[i - 1] < 21:
                    m_ = 0.5 * (y[i] + y[i - 1])
                    y[i - 1], y[i] = m_ - 10.5, m_ + 10.5
        for i, n_ in enumerate(order):
            a.text(x_n + 2.5, y[i], str(n_ + 1), fontsize=SMALL, va='center', fontweight='bold')
        highs.append(max(true[ks].max(), mu[ks].max()))
        bottom.append(min(true[ks].min(), mu[ks].min()))
    for j in range(2):
        trace[j].set_ylim(min(lows) - 15, 150)
        prof[j].set_ylim(min(bottom) - 15, max(highs) + 40)
        if j:
            for ax in (cur[j], trace[j], prof[j]):
                ax.tick_params(labelleft=False)
    cur[0].set_ylabel('$I$ (C)')
    trace[0].set_ylabel('Lowest LDP (mV)')
    prof[0].set_ylabel('LDP (mV)')
    trace[0].text(0.985, 0.05, 'plating possible', transform=trace[0].transAxes, color=LDPC, fontsize=SMALL, ha='right')
    trace[0].legend(handles=[Line2D([], [], color=DFN, lw=1.2, label='DFN'),
                             Line2D([], [], color=ROM, lw=0.8, ls='--', label='SHRED-ROM'),
                             plt.Rectangle((0, 0), 1, 1, fc=BAND, alpha=0.7, lw=0, label='95 % band')], loc='upper right')
    prof[0].legend(handles=[Line2D([], [], color=GREY, lw=1.1, label='DFN'),
                            Line2D([], [], color=GREY, lw=0, marker='o', ms=2.6, mfc='white', mew=0.6, label='SHRED-ROM')],
                   loc='upper center', bbox_to_anchor=(0.63, 1.0))
    fig.align_ylabels()
    for j, a in enumerate(prof):
        anode_strip(fig, a, x_n, R_p, r'$\mathbf{(%s)}$ Profile at instants 1–4' % 'cd'[j])
    save(fig, 'ldp')


# ---------------------------------------------------------------------------------------------------------------------
def kalman():
    """SHRED-ROM (one network, seed 42) against the POD Kalman filters. (a) Field error by ambient temperature: mean of the RMS
    errors of c_s,n, c_s,p and c_e, one symbol per test trajectory, the thick bar is their mean, the thin line joins the lowest
    and the highest; (b), (c) time of one estimate, without the solve for the LDP, on one core of the PC and on the
    microcontroller, UDDS at 25 °C."""
    F = ['rmse_cn', 'rmse_cp', 'rmse_ce']
    measured = lambda f: pd.read_csv(os.path.join(ROOT, 'results', 'measured', f + '.csv'))
    ukf_grey = tint(GREY, 0.6)
    methods = [('SHRED-ROM', pd.read_csv(path('%s_s%d_metrics.csv' % (MODEL, SEEDS[0]))), ROM),
               ('POD-EKF', measured('ekf'), GREY), ('POD-UKF', measured('ukf'), ukf_grey)]
    shape = dict(zip(protocols.TEST, ('o', 's', '^', 'D', 'v', 'P')))
    fig = plt.figure(figsize=(ONE, 112 * mm), layout='constrained')              # one column
    grid = fig.add_gridspec(3, 1, height_ratios=(10, 4, 2.1))
    a, b, c = (fig.add_subplot(grid[i]) for i in range(3))
    w = 0.27
    for j, (label, R, color) in enumerate(methods):
        R = R.assign(e=R[F].mean(axis=1))
        for i, T in enumerate(TEMPS):
            g, x = R[R['T'] == T], i + (j - 1) * w
            a.plot([x, x], [g.e.min(), g.e.max()], color=color, lw=0.6, zorder=1)
            for p, e in zip(g.protocol, g.e):
                a.plot(x, e, marker=shape[p], ms=2.6, mfc='white', mec=color, mew=0.6, ls='none', zorder=2)
            a.plot([x - 0.1, x + 0.1], [g.e.mean()] * 2, color=color, lw=2.2, solid_capstyle='butt', zorder=3)
    a.set_xticks(range(len(TEMPS)), [tlabel(T) for T in TEMPS])
    a.tick_params(axis='x', length=0)
    a.set(xlabel='Ambient temperature (°C)', ylabel='Mean RMS error of the fields (%)', xlim=(-0.5, len(TEMPS) - 0.5),
          ylim=(0, 2.9))
    a.legend(handles=[Line2D([], [], marker=shape[p], ms=3, mfc='white', mec=DFN, mew=0.6, ls='none',
                             label=NAMES[p]) for p in protocols.TEST]
             + [Line2D([], [], lw=0, label='')] * (-len(protocols.TEST) % 3)
             + [Line2D([], [], color=color, lw=2.2, label=n) for n, _, color in methods],
             loc='upper right', ncol=3, columnspacing=0.8, handletextpad=0.4, handlelength=1.6)
    panel(a, 'a', 'Accuracy')
    pc = measured('pc_filters').ms.values / 1e3                # K = 1, K = 10, EKF, UKF
    B = measured('board_ekf')
    board = (B.t_total_us - B.t_ldp_us).mean() / 1e6
    shred = measured('board_stagger').set_index('stride').median_ms[10] / 1e3

    def seconds(v):                                      # two significant digits, the same notation in (b) and (c)
        return np.format_float_positional(float('%.2g' % v), trim='-')
    for ax, letter, title, rows in (
            (b, 'b', 'Cost, PC', [('SHRED, K=1', pc[0], ROM, seconds(pc[0])), ('SHRED, K=10', pc[1], BAND, seconds(pc[1])),
                                  ('EKF', pc[2], GREY, seconds(pc[2])), ('UKF', pc[3], ukf_grey, seconds(pc[3]))]),
            (c, 'c', 'Cost, microcontroller', [('SHRED, K=10', shred, BAND, seconds(shred)),
                                               ('EKF', board, GREY, seconds(board))])):
        for i, (_, v, color, label) in enumerate(rows):
            ax.barh(i, v, 0.68, color=color)
            ax.text(v * 1.4, i, label, ha='left', va='center', fontsize=SMALL)
        ax.set_xscale('log')
        ax.set(xlim=(1e-4, 1e2), ylim=(len(rows) - 0.4, -0.6), xlabel='Time per estimate (s)' if ax is c else '')
        ax.set_xticks([10.0 ** k for k in range(-4, 3)])
        ax.xaxis.set_minor_locator(matplotlib.ticker.NullLocator())
        ax.set_yticks(range(len(rows)), [r[0] for r in rows], fontsize=SMALL)
        ax.tick_params(axis='y', length=0)
        panel(ax, letter, title)
    save(fig, 'kalman')


FIGURES = {'pod': pod, 'search': search, 'fields': fields, 'confidence': confidence, 'lag': lag, 'ldp': ldp,
           'kalman': kalman}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--only', choices=sorted(FIGURES), nargs='+', default=None)
    a = ap.parse_args()
    for name, make in FIGURES.items():
        if a.only is None or name in a.only:
            make()


if __name__ == '__main__':
    main()
