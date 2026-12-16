import os
RP=os.environ.get('RP_ROOT',os.path.join(os.path.dirname(os.path.abspath(__file__)),'..','data'))
os.makedirs(os.path.join(RP,'fb2/out_f'),exist_ok=True)
# Addendum L (continued): joint group bootstrap and macro-average for pooled TGIF and SID-Set file-property results.
import sys, numpy as np, pandas as pd
from pathlib import Path
from sklearn.metrics import roc_auc_score
SEED, NB = 2026, 1000
def run(pred, name):
    P = pd.read_csv(pred); y = (P.kind=='fake').to_numpy(); p = P.p.to_numpy(); h = P.heldout.to_numpy(); g = P.group.astype(str).to_numpy()
    hs = sorted(set(h)); u, inv = np.unique(g, return_inverse=True); idx = [np.flatnonzero(inv==i) for i in range(len(u))]
    def calc(s):
        per = [roc_auc_score(y[s][h[s]==k], p[s][h[s]==k]) for k in hs]
        return roc_auc_score(y[s], p[s]), np.mean(per)
    est = calc(np.arange(len(y))); r = np.random.default_rng(SEED); B = []
    for _ in range(NB):
        B.append(calc(np.concatenate([idx[j] for j in r.integers(0, len(u), len(u))])))
    B = np.array(B)
    return dict(benchmark=name, pooled=est[0], pooled_lo=np.quantile(B[:,0],.025), pooled_hi=np.quantile(B[:,0],.975),
                macro=est[1], macro_lo=np.quantile(B[:,1],.025), macro_hi=np.quantile(B[:,1],.975), n=len(y), types=len(hs))
rows = [run(a, b) for a, b in zip(sys.argv[1::2], sys.argv[2::2])]
R = pd.DataFrame(rows); print(R.round(3).to_string())
R.to_csv(Path(RP+'/fb2/out_f') / ('results_f_' + '_'.join(sys.argv[2::2]) + '.csv'), index=False)
