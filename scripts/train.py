"""
train.py
========
Train one network on the training trajectories; the validation trajectories select the checkpoint. The defaults are the
network and the recipe of the paper (Section 2.4).

    python scripts/train.py --prefix rom --seed 42 --pods results/OKane2022/window_L300_s42.pt      the networks of the paper
    python scripts/train.py --prefix window --lag 60 --seed 42 --no-dynamic                          the window study

Every sample is a training example, the window of its last `lag` samples. Adam; the learning rate is halved after
--decay-patience epochs without a better validation loss, and the training stops after --stop such epochs.
--pods keeps the POD bases of another network; --no-dynamic leaves out the partial and the short-step cycles.

Writes results/<set>/<prefix>_L<lag>_s<seed>.pt.
"""
import argparse
import os
import sys
import time

import numpy as np
import torch

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), os.pardir))
sys.path.insert(0, ROOT)
from srcs import data, protocols  # noqa: E402
from srcs.observer import Observer  # noqa: E402


def loss(y, Y):
    """Squared error of the scaled POD coefficients."""
    return ((y - Y) ** 2).sum(-1)


def fit(obs, train, val, a, log):
    """Train obs.net; log(epoch, training loss, validation loss, net, lr) is called at every epoch and stops the
    training when it returns True."""
    dev = a.device
    W, Y = obs.windows(train, dev), torch.as_tensor(np.concatenate([obs.targets(d) for d in train]), device=dev)
    Wv, Yv = obs.windows(val, dev), torch.as_tensor(np.concatenate([obs.targets(d) for d in val]), device=dev)
    net, opt = obs.net.to(dev), torch.optim.Adam(obs.net.parameters(), lr=a.lr)
    low, since, wait = np.inf, 0, 0
    sub, sub_v = (torch.arange(0, w.n, a.stride, device=dev) for w in (W, Wv))
    for epoch in range(a.epochs):
        net.train()
        total = 0.0
        for j in sub[torch.randperm(len(sub), device=dev)].split(a.batch):
            e = loss(net(W(j)), Y[j]).mean()
            opt.zero_grad()
            e.backward()
            opt.step()
            total += e.item() * len(j)
        net.eval()
        with torch.no_grad():
            lv = torch.cat([loss(net(Wv(b)), Yv[b]) for b in sub_v.split(4096)]).mean().item()
        low, since = (lv, 0) if lv < low else (low, since + 1)
        wait = 0 if since == 0 else wait + 1
        if wait >= a.decay_patience:
            opt.param_groups[0]['lr'] = max(opt.param_groups[0]['lr'] * a.decay, a.min_lr)
            wait = 0
        if log(epoch, total / len(sub), lv, net, opt.param_groups[0]['lr']) or since >= a.stop:
            break


def recipe(ap):
    """The options of the training shared with scripts/tune.py."""
    ap.add_argument('--name', default='OKane2022')
    ap.add_argument('--epochs', type=int, default=600, help='largest number of epochs')
    ap.add_argument('--batch', type=int, default=256)
    ap.add_argument('--dropout', type=float, default=0.1)
    ap.add_argument('--lr', type=float, default=1e-3, help='initial learning rate')
    ap.add_argument('--decay', type=float, default=0.5, help='factor of the learning rate on a plateau')
    ap.add_argument('--decay-patience', type=int, default=10)
    ap.add_argument('--min-lr', type=float, default=1e-5)
    ap.add_argument('--stop', type=int, default=30)
    ap.add_argument('--stride', type=int, default=1, help='train and validate on every stride-th window only (quick trials)')
    ap.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    ap.add_argument('--no-dynamic', action='store_true', help='leave out the partial and the short-step cycles')


def main():
    ap = argparse.ArgumentParser()
    recipe(ap)
    ap.add_argument('--prefix', default='rom', help='file name prefix of the trained network')
    ap.add_argument('--seed', type=int, default=42)
    ap.add_argument('--lag', type=int, default=300, help='window length, samples of 10 s')
    ap.add_argument('--hidden', type=int, default=128, help='LSTM units per layer')
    ap.add_argument('--layers', type=int, default=3, help='LSTM layers')
    ap.add_argument('--decoder', type=int, nargs='+', default=[320], help='widths of the decoder layers')
    ap.add_argument('--pods', default=None, help='trained network (.pt) whose POD bases are kept')
    a = ap.parse_args()
    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    train, val = (data.load(a.name, s, dynamic=not a.no_dynamic) for s in ('train', 'validation'))
    if not train or not val:
        raise SystemExit('no training data: run scripts/simulate.py --splits train validation')
    net_kw = dict(hidden=a.hidden, layers=a.layers, decoder=tuple(a.decoder), dropout=a.dropout)
    pods = Observer.load(a.pods).pods if a.pods else None
    obs = Observer.build(train, a.lag, **net_kw)
    if pods:
        torch.manual_seed(a.seed)                    # the same initial weights with either bases
        obs = Observer(obs.scaler, pods, a.lag, net_kw)
    print('%d training trajectories (%d samples), %d validation; POD modes %s; window %d samples (%.0f min)'
          % (len(train), sum(len(d['t']) for d in train), len(val), {f: p.r for f, p in obs.pods.items()}, a.lag,
             a.lag * protocols.DT / 60), flush=True)

    best, history, t0 = [np.inf, None, -1], [], time.time()

    def log(epoch, lt, lv, net, lr):
        history.append((lt, lv, lr))
        if lv < best[0]:
            best[:] = [lv, {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}, epoch]
        if epoch % 10 == 0:
            print('epoch %4d  training %.4f  validation %.4f  (best %.4f at %d)  %.1f min'
                  % (epoch, lt, lv, best[0], best[2], (time.time() - t0) / 60), flush=True)

    fit(obs, train, val, a, log)
    obs.net = obs.net.cpu()
    obs.net.load_state_dict(best[1])
    out = os.path.join(ROOT, 'results', a.name, '%s_L%d_s%d.pt' % (a.prefix, a.lag, a.seed))
    os.makedirs(os.path.dirname(out), exist_ok=True)
    obs.save(out, history=np.array(history), best_step=best[2], seed=a.seed, train_seconds=time.time() - t0)
    print('saved %s: best epoch %d, validation loss %.4f, %.1f min' % (os.path.relpath(out, ROOT), best[2], best[0],
                                                                     (time.time() - t0) / 60))


if __name__ == '__main__':
    main()
