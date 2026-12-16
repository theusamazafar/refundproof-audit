import os
RP=os.environ.get('RP_ROOT',os.path.join(os.path.dirname(os.path.abspath(__file__)),'..','data'))
import glob, numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score
S = pd.concat([pd.read_csv(f) for f in glob.glob(RP+'/s8/*/RefundProof_S8/scores_bfree.csv')])
print('errors', S['error'].notna().sum() if 'error' in S else 0, S.groupby('cond').size().to_dict())
Ms = [pd.read_csv(f, dtype={'group': str}) for f in glob.glob(RP+'/s8/*/RefundProof_S8/manifest.csv')]
M0 = pd.read_csv(RP+'/s4b/RefundProof_S4/manifest.csv', dtype={'group': str})
key = lambda m: m.sort_values('file')[['file', 'subset', 'kind', 'group']].reset_index(drop=True)
print('manifests identical:', all(key(m).equals(key(Ms[0])) for m in Ms), 'equal to S4:', key(Ms[0]).equals(key(M0)))
S = S.dropna(subset=['BFree']).drop_duplicates(['file', 'cond'], keep='last')
W = S.pivot(index='file', columns='cond', values='BFree').reset_index().merge(M0, on='file')
rows = []
for sub, q in W.groupby('subset'):
    y = (q.kind == 'fake').to_numpy(); g = q.group.to_numpy(); u, inv = np.unique(g, return_inverse=True); idx = [np.flatnonzero(inv == i) for i in range(len(u))]
    for cmp in ['matched', 'format', 'resize', 'matched_q75', 'matched_q95']:
        a, b = q.original.to_numpy(), q[cmp].to_numpy(); A, B = roc_auc_score(y, a), roc_auc_score(y, b)
        r = np.random.default_rng(2026); va, vb, vd = [], [], []
        for _ in range(1000):
            i = np.concatenate([idx[j] for j in r.integers(0, len(u), len(u))])
            if len(np.unique(y[i])) < 2: continue
            x1, x2 = roc_auc_score(y[i], a[i]), roc_auc_score(y[i], b[i]); va.append(x1); vb.append(x2); vd.append(x1 - x2)
        q_ = lambda v: (np.quantile(v, .025), np.quantile(v, .975))
        rows.append(dict(subset=sub, compare=cmp, detector='BFree', auc_original=A, lo_o=q_(va)[0], hi_o=q_(va)[1], auc_compared=B, lo_c=q_(vb)[0], hi_c=q_(vb)[1], drop=A - B, lo_d=q_(vd)[0], hi_d=q_(vd)[1], n=len(q)))
R = pd.DataFrame(rows); R.to_csv(RP+'/s8/results_s8.csv', index=False)
pd.set_option('display.width', 220); print(R.round(3).drop(columns=['detector']).to_string(index=False))
