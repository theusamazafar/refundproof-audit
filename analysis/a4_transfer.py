import os
RP=os.environ.get('RP_ROOT',os.path.join(os.path.dirname(os.path.abspath(__file__)),'..','data'))
# Addendum H analysis. args: S6 dir (contains FL_*_norm_s6.csv, manifest.csv), out dir
import sys, numpy as np, pandas as pd
from pathlib import Path
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
S6, OUT = map(Path, sys.argv[1:3]); OUT.mkdir(exist_ok=True)
C = Path(RP+'/fb2c/raw/RefundProof_FB2c'); D = Path(RP+'/fb2d_in/RefundProof_FB2d')
SEED, NB = 2026, 1000
ev = pd.read_csv(C / 'evaluation_set.csv').set_index('image_id')
fake, rd = ev.index[ev.kind == 'fake_damage'], ev.index[ev.kind == 'real_damage']
K = {'GenImage': 'ForgeLens_GenImage', 'ProGAN1600': 'ForgeLens_ProGAN1600'}
NORM = {k: pd.read_csv(C / 'features' / f'FL_{k}_norm.csv').set_index('image_id') for k in K}
HIST = {k: pd.read_csv(D / 'features' / f'FL_{k}_hist.csv').set_index('image_id') for k in K}
TGT = {k: pd.read_csv(S6 / f'FL_{v}_norm_s6.csv').drop_duplicates('file', keep='last').set_index('file') for k, v in K.items()}
for k in K: print(k, 'target errors', int(TGT[k]['error'].notna().sum()) if 'error' in TGT[k] else 0)
man = pd.read_csv(S6 / 'manifest.csv', dtype={'group': str})
def fus(d):
    p = d[[f'patch_{i}' for i in range(9)]].to_numpy()
    return np.column_stack([d.global_logit, p.mean(1), p.std(1), np.sort(p, 1)[:, -2:].mean(1), p.min(1)])
def X(src, ms, kind, ids):
    return np.column_stack([fus(src[m].loc[ids]) if kind == 'fusion' else src[m].loc[ids, ['global_logit']].to_numpy() for m in ms])
HEADS = {'H1_GenImage': (['GenImage'], 'global'), 'H1_ProGAN': (['ProGAN1600'], 'global'), 'H2_GenImage': (['GenImage'], 'fusion'),
         'H2_ProGAN': (['ProGAN1600'], 'fusion'), 'H3_Both': (['GenImage', 'ProGAN1600'], 'fusion')}
def boot(y, s, g):
    u, inv = np.unique(g, return_inverse=True); idx = [np.flatnonzero(inv == i) for i in range(len(u))]; r = np.random.default_rng(SEED); v = []
    for _ in range(NB):
        i = np.concatenate([idx[j] for j in r.integers(0, len(u), len(u))])
        if len(np.unique(y[i])) == 2: v.append(roc_auc_score(y[i], s[i]))
    return roc_auc_score(y, s), np.quantile(v, .025), np.quantile(v, .975)
ok = man[man.file.isin(TGT['GenImage'].dropna(subset=['global_logit']).index) & man.file.isin(TGT['ProGAN1600'].dropna(subset=['global_logit']).index)]
rows = []
for train in ('hist', 'norm'):
    src_f = HIST if train == 'hist' else NORM
    for h, (ms, kind) in HEADS.items():
        Xtr = np.vstack([X(src_f, ms, kind, fake), X(NORM, ms, kind, rd)]); ytr = np.r_[np.ones(len(fake)), np.zeros(len(rd))]
        est = make_pipeline(StandardScaler(), LogisticRegression(C=.1, class_weight='balanced', max_iter=3000, random_state=SEED)).fit(Xtr, ytr)
        for sub, q in ok.groupby('subset'):
            y = (q.kind == 'fake').to_numpy(); s = est.predict_proba(X(TGT, ms, kind, q.file))[:, 1]
            a = boot(y, s, q.group.to_numpy()); rows.append(dict(train=train, model=h, subset=sub, auc=a[0], lo=a[1], hi=a[2], n=len(q)))
for k in K:
    for sub, q in ok.groupby('subset'):
        y = (q.kind == 'fake').to_numpy(); a = boot(y, TGT[k].loc[q.file, 'official_canonical_logit'].to_numpy(), q.group.to_numpy())
        rows.append(dict(train='none', model=f'Z0_{k}', subset=sub, auc=a[0], lo=a[1], hi=a[2], n=len(q)))
R = pd.DataFrame(rows); R.to_csv(OUT / 'results_s6.csv', index=False)
pd.set_option('display.width', 200); print(R.round(3).to_string(index=False))
