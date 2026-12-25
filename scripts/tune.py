"""
tune.py
=======
Hyper-parameter search of the network with Optuna (Section 2.4, Fig. 5a, b): window length, LSTM units and layers, decoder
layers and width; the training recipe is fixed (scripts/train.py). The score of a trial is its lowest validation loss; the test
trajectories are not used. TPE sampler, median pruner; the first trial is the network of SHRED-ROM.

    python scripts/tune.py [--tag again] [--trials 30]

The search of the paper used the data at 0, 25 and 50 C without the partial and the short-step cycles, the defaults here.
Its study is results/<set>/search.db; a new one goes to search_<tag>.db (a run continues it), its best trial to
search_<tag>.json.
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import optuna
import torch

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(SCRIPT_DIR, os.pardir))
sys.path[:0] = [ROOT, SCRIPT_DIR]
from srcs import data  # noqa: E402
from srcs.observer import Observer  # noqa: E402
from train import fit, recipe  # noqa: E402


def study(name, tag=None):
    f = os.path.join(ROOT, 'results', name, 'search%s.db' % ('_' + tag if tag else ''))
    return optuna.create_study(study_name='%s_window' % name, storage='sqlite:///' + f, load_if_exists=True,
                               direction='minimize', sampler=optuna.samplers.TPESampler(seed=0),
                               pruner=optuna.pruners.MedianPruner(n_startup_trials=5, n_warmup_steps=37))


def main():
    ap = argparse.ArgumentParser()
    recipe(ap)
    ap.set_defaults(epochs=150)
    ap.add_argument('--tag', default='again', help='name of the new study')
    ap.add_argument('--trials', type=int, default=30)
    ap.add_argument('--temps', type=int, nargs='+', default=[0, 25, 50], help='temperatures of the data')
    a = ap.parse_args()
    train, val = ([d for d in data.load(a.name, s, dynamic=False) if int(d['id'].rsplit('_', 1)[1][:-1]) in a.temps]
                  for s in ('train', 'validation'))
    if not train or not val:
        raise SystemExit('no training data: run scripts/simulate.py --splits train validation')
    ref = Observer.build(train, 60)                               # the scaler and the POD bases are common to all the trials
    print('%d training trajectories, %d validation' % (len(train), len(val)), flush=True)

    def objective(trial):
        depth = trial.suggest_int('decoder_layers', 1, 3)
        width = trial.suggest_int('decoder_width', 128, 512, step=64)
        lag = trial.suggest_categorical('lag', [60, 120, 180, 240, 300, 360])
        net_kw = dict(hidden=trial.suggest_categorical('hidden', [32, 64, 128, 256]), layers=trial.suggest_int('layers', 1, 3),
                      decoder=(width,) * depth, dropout=a.dropout)
        torch.manual_seed(0)
        obs = Observer(ref.scaler, ref.pods, lag, net_kw)
        low, t0 = [np.inf], time.time()

        def log(epoch, lt, lv, net, lr):
            low[0] = min(low[0], lv)
            trial.report(lv, epoch)
            return trial.should_prune()

        fit(obs, train, val, a, log)
        trial.set_user_attr('seconds', time.time() - t0)
        torch.cuda.empty_cache()
        if trial.should_prune():
            raise optuna.TrialPruned()
        return low[0]

    s = study(a.name, a.tag)
    if not s.trials:
        s.enqueue_trial(dict(decoder_layers=2, decoder_width=384, lag=120, hidden=64, layers=2))
    done = sum(t.state.name in ('COMPLETE', 'PRUNED') for t in s.trials)
    s.optimize(objective, n_trials=max(a.trials - done, 0), gc_after_trial=True, callbacks=[lambda _, t: print(
        'trial %3d %-8s %s  %s' % (t.number, t.state.name, t.params, '' if t.value is None else '%.4f' % t.value), flush=True)])
    with open(os.path.join(ROOT, 'results', a.name, 'search_%s.json' % a.tag), 'w') as f:
        json.dump(dict(best_trial=s.best_trial.number, best_value=s.best_value, best_params=s.best_params), f, indent=2)
    print('best: trial %d, %.4f, %s' % (s.best_trial.number, s.best_value, s.best_params))


if __name__ == '__main__':
    main()
