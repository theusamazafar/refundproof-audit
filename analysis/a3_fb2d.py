import sys, hashlib, numpy as np, pandas as pd
from pathlib import Path
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from scipy.special import expit
# Addendum B. args: FB2c dir, FB2d dir, out dir
C_DIR, D_DIR, OUT = map(Path, sys.argv[1:4]); OUT.mkdir(exist_ok=True)
SEED, NB = 2026, 1000
ev = pd.read_csv(C_DIR / 'evaluation_set.csv').set_index('image_id')
ev['fold'] = ev.group.map(lambda g: int(hashlib.sha256(g.encode()).hexdigest(), 16) % 5)
gens = sorted(ev.loc[ev.kind == 'fake_damage', 'generator'].unique())
fake, rd = ev.kind == 'fake_damage', ev.kind == 'real_damage'
M = {'GenImage': 'ForgeLens_GenImage', 'ProGAN1600': 'ForgeLens_ProGAN1600'}
NORM = {k: pd.read_csv(C_DIR / 'features' / f'FL_{k}_norm.csv').set_index('image_id') for k in M}
HIST = {k: pd.read_csv(D_DIR / 'features' / f'FL_{k}_hist.csv').set_index('image_id') for k in M}
for k in M: print(k, 'hist rows', len(HIST[k]), 'missing fakes', int(fake.sum() - ev.index[fake].isin(HIST[k].index).sum()))
# condition 'hist': fakes from HIST, genuine (both kinds) from NORM
F = {('norm', k): NORM[k] for k in M}
F |= {('hist', k): pd.concat([HIST[k].loc[HIST[k].index.intersection(ev.index[fake])], NORM[k].loc[NORM[k].index.intersection(ev.index[~fake])]]) for k in M}
def fus(d):
    p = d[[f'patch_{i}' for i in range(9)]].to_numpy()
    return np.column_stack([d.global_logit, p.mean(1), p.std(1), np.sort(p, 1)[:, -2:].mean(1), p.min(1)])
def X(cond, ms, kind, ids):
    return np.column_stack([fus(F[(cond, m)].loc[ids]) if kind == 'fusion' else F[(cond, m)].loc[ids, ['global_logit']].to_numpy() for m in ms])
HEADS = {'H1_GenImage': (['GenImage'], 'global'), 'H1_ProGAN': (['ProGAN1600'], 'global'),
         'H2_GenImage': (['GenImage'], 'fusion'), 'H2_ProGAN': (['ProGAN1600'], 'fusion'), 'H3_Both': (['GenImage', 'ProGAN1600'], 'fusion')}
rows = []
for cond in ('norm', 'hist'):
    for name, (ms, kind) in HEADS.items():
        for g in gens:
            for k in range(5):
                tr = ev.index[((fake & (ev.generator != g)) | rd) & (ev.fold != k)]
                y = (ev.loc[tr, 'kind'] == 'fake_damage').astype(int)
                est = make_pipeline(StandardScaler(), LogisticRegression(C=.1, class_weight='balanced', max_iter=3000, random_state=SEED)).fit(X(cond, ms, kind, tr), y)
                te = ev.index[((fake & (ev.generator == g)) | (ev.kind != 'fake_damage')) & (ev.fold == k)]
                rows.append(pd.DataFrame({'cond': cond, 'model': name, 'heldout': g, 'image_id': te, 'p': est.predict_proba(X(cond, ms, kind, te))[:, 1]}))
    for k in M:
        s = expit(F[(cond, k)].official_canonical_logit)
        for g in gens:
            te = ev.index[(fake & (ev.generator == g)) | (ev.kind != 'fake_damage')]
            rows.append(pd.DataFrame({'cond': cond, 'model': f'Z0_{k}', 'heldout': g, 'image_id': te, 'p': s.loc[te].to_numpy()}))
pred = pd.concat(rows).join(ev[['kind', 'group']], on='image_id')
pred.to_csv(OUT / 'predictions_d.csv.gz', index=False, compression='gzip')

def boot_pair(y, s_n, s_h, grp):
    y, s_n, s_h, grp = map(np.asarray, (y, s_n, s_h, grp)); u, inv = np.unique(grp, return_inverse=True)
    idx = [np.flatnonzero(inv == i) for i in range(len(u))]; r = np.random.default_rng(SEED); vn, vh, vd = [], [], []
    for _ in range(NB):
        i = np.concatenate([idx[j] for j in r.integers(0, len(u), len(u))])
        if len(np.unique(y[i])) == 2:
            a, b = roc_auc_score(y[i], s_n[i]), roc_auc_score(y[i], s_h[i]); vn.append(a); vh.append(b); vd.append(a - b)
    q = lambda v: (np.quantile(v, .025), np.quantile(v, .975))
    return roc_auc_score(y, s_n), q(vn), roc_auc_score(y, s_h), q(vh), roc_auc_score(y, s_n) - roc_auc_score(y, s_h), q(vd)
res = []
for name in pred.model.unique():
    P = pred[pred.model == name]
    w = P.pivot_table(index=['heldout', 'image_id'], columns='cond', values='p').reset_index().join(ev[['kind', 'group']], on='image_id')
    for task, neg in (('T1', 'real_damage'), ('T2', 'real_undamaged')):
        q = w[w.kind.isin(['fake_damage', neg])]
        a = boot_pair(q.kind == 'fake_damage', q['norm'], q['hist'], q.heldout + '|' + q.group)
        res.append(dict(model=name, task=task, norm_auc=a[0], norm_lo=a[1][0], norm_hi=a[1][1], hist_auc=a[2], hist_lo=a[3][0], hist_hi=a[3][1],
                        diff=a[4], diff_lo=a[5][0], diff_hi=a[5][1], n=len(q)))
        for g in gens:
            qq = q[q.heldout == g]
            res.append(dict(model=name, task=task, heldout=g, norm_auc=roc_auc_score(qq.kind == 'fake_damage', qq['norm']),
                            hist_auc=roc_auc_score(qq.kind == 'fake_damage', qq['hist']), n=len(qq)))
r = pd.DataFrame(res); r.to_csv(OUT / 'results_d.csv', index=False)
print(r[r.heldout.isna()].round(3).to_string())
