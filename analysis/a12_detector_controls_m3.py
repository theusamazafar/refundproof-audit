# Addendum M3: detector AUROC on original files and under each re-encoding (Table 6 / results_s4b layout),
# same estimator and bootstrap as code/06 analyse(), on the M3 inputs (RP_ROOT=data/m3).
import os, numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score
RP = os.environ.get('RP_ROOT', os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'data', 'm3'))
SEED, NB = 2026, 1000
M = pd.read_csv(f'{RP}/s4b/RefundProof_S4/manifest.csv', dtype={'group': str})
S = pd.read_csv(f'{RP}/s4b/RefundProof_S4/scores.csv')
S = S[S.file.str.contains('/tgif_')]  # SID-Set rows are unchanged from results_s4b
cols = [c for c in S.columns if c not in ('file', 'cond', 'error')]
D = M.merge(S, on='file'); res = []
for sub in sorted(D.subset.unique()):
    q = D[D.subset == sub]
    for cmp in ('matched', 'format', 'resize', 'matched_q75', 'matched_q95'):
        for c in cols:
            w = q.pivot_table(index=['file', 'kind', 'group'], columns='cond', values=c).reset_index().dropna(subset=['original', cmp])
            y = (w.kind == 'fake').to_numpy(); a, b = w['original'].to_numpy(), w[cmp].to_numpy()
            u, inv = np.unique(w.group, return_inverse=True); idx = [np.flatnonzero(inv == i) for i in range(len(u))]
            r = np.random.default_rng(SEED); va, vb, vd = [], [], []
            for _ in range(NB):
                i = np.concatenate([idx[j] for j in r.integers(0, len(u), len(u))])
                if len(np.unique(y[i])) == 2:
                    x1, x2 = roc_auc_score(y[i], a[i]), roc_auc_score(y[i], b[i]); va.append(x1); vb.append(x2); vd.append(x1 - x2)
            A, B = roc_auc_score(y, a), roc_auc_score(y, b)
            res.append(dict(subset=sub, compare=cmp, detector=c, n_real=int((~y).sum()), n_fake=int(y.sum()), auc_original=A, lo_o=np.quantile(va, .025), hi_o=np.quantile(va, .975),
                            auc_compared=B, lo_c=np.quantile(vb, .025), hi_c=np.quantile(vb, .975), drop=A - B, lo_d=np.quantile(vd, .025), hi_d=np.quantile(vd, .975)))
R = pd.DataFrame(res); os.makedirs(f'{RP}/s4b', exist_ok=True); R.to_csv(f'{RP}/s4b/results_s4b_tgif.csv', index=False)
pd.set_option('display.width', 220); print(R[R['compare'] == 'matched'].round(3).drop(columns=['n_real','n_fake']).to_string(index=False))
