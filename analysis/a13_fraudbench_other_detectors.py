# Addendum M2: zero-shot NPR, UnivFD and B-Free on all FraudBench images under original, normalized and
# history-matched conditions (fabricated images history-matched, genuine images normalized), with the
# per-generator evaluation sets, pooled and macro-average AUROC and joint group bootstrap of analysis a8.
import os, numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score
RP = os.environ.get('RP_ROOT', os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'data'))
SEED, NB = 2026, 1000
ev = pd.read_csv(RP + '/fb2c/raw/RefundProof_FB2c/evaluation_set.csv').set_index('image_id')
S = pd.read_csv(RP + '/s10b/scores_fraudbench_s10.csv')
if 'error' in S: print('errors', int(S['error'].notna().sum()))
DET = [c for c in ('NPR', 'UnivFD', 'BFree') if c in S]
S = S.dropna(subset=DET).drop_duplicates(['image_id', 'cond'], keep='last')
W = {c: S[S.cond == c].set_index('image_id') for c in ('original', 'norm', 'hist')}
fake = ev.kind == 'fake_damage'; gens = sorted(ev.loc[fake, 'generator'].unique())
def scores(det, cond):
    if cond == 'hist':
        return pd.concat([W['hist'].loc[W['hist'].index.intersection(ev.index[fake]), det], W['norm'].loc[W['norm'].index.intersection(ev.index[~fake]), det]])
    return W[cond][det]
def stats(s, task):
    neg = 'real_damage' if task == 'T1' else 'real_undamaged'
    rows = []
    for g in gens:
        te = ev.index[((ev.kind == 'fake_damage') & (ev.generator == g)) | (ev.kind == neg)].intersection(s.index)
        rows.append(pd.DataFrame({'heldout': g, 'image_id': te, 'p': s.loc[te].to_numpy()}))
    q = pd.concat(rows).join(ev[['kind', 'group']], on='image_id').reset_index(drop=True)
    y = (q.kind == 'fake_damage').to_numpy(); p = q.p.to_numpy(); h = q.heldout.to_numpy(); grp = q.group.to_numpy()
    def calc(i):
        per = [roc_auc_score(y[i][h[i] == k], p[i][h[i] == k]) for k in gens if len(set(y[i][h[i] == k])) == 2]
        return roc_auc_score(y[i], p[i]), np.mean(per)
    u, inv = np.unique(grp, return_inverse=True); idx = [np.flatnonzero(inv == j) for j in range(len(u))]
    r = np.random.default_rng(SEED); B = np.array([calc(np.concatenate([idx[j] for j in r.integers(0, len(u), len(u))])) for _ in range(NB)])
    est = calc(np.arange(len(y))); per = {k: roc_auc_score(y[h == k], p[h == k]) for k in gens}
    return dict(pooled=est[0], pooled_lo=np.quantile(B[:, 0], .025), pooled_hi=np.quantile(B[:, 0], .975),
                macro=est[1], macro_lo=np.quantile(B[:, 1], .025), macro_hi=np.quantile(B[:, 1], .975),
                per_min=min(per.values()), per_max=max(per.values()), n=len(y), **{f'gen_{k}': v for k, v in per.items()})
res = [dict(model=f'Z0_{d}_{c}', task=t, **stats(scores(d, c), t)) for d in DET for c in ('original', 'norm', 'hist') for t in ('T1', 'T2')]
R = pd.DataFrame(res); os.makedirs(RP + '/s10b', exist_ok=True); R.to_csv(RP + '/s10b/results_m2.csv', index=False)
pd.set_option('display.width', 200); print(R[['model', 'task', 'pooled', 'pooled_lo', 'pooled_hi', 'macro', 'macro_lo', 'macro_hi', 'per_min', 'per_max', 'n']].round(3).to_string(index=False))
