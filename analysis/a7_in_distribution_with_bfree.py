import os
RP=os.environ.get('RP_ROOT',os.path.join(os.path.dirname(os.path.abspath(__file__)),'..','data'))
import hashlib, numpy as np, pandas as pd
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
SEED, NB = 2026, 1000
M = pd.read_csv(RP+'/s4b/RefundProof_S4/manifest.csv', dtype={'group': str})
S = pd.read_csv(RP+'/s4b/RefundProof_S4/scores.csv')
import glob
B = pd.concat([pd.read_csv(f) for f in glob.glob(RP+'/s8/*/RefundProof_S8/scores_bfree.csv')]).dropna(subset=['BFree']).drop_duplicates(['file','cond'])
S = S.merge(B[['file','cond','BFree']], on=['file','cond'], how='inner')
F = pd.read_csv(RP+'/s5/RefundProof_S5/features_s5.csv')
DC = [c for c in S.columns if c not in ('file', 'cond', 'error')]; print('detector cols', DC)
FC = ['bytes', 'bpp', 'w', 'h', 'aspect', 'is_png', 'jpeg_q', 'has_text', 'blockiness', 'lap_var']
F = F.copy(); F['bytes'] = np.log(F['bytes']); F['lap_var'] = np.log(F['lap_var'])
rows = []
for cond in ('original', 'matched'):
    D = M.merge(S[S.cond == cond][['file'] + DC], on='file').merge(F[F.cond == cond][['file'] + FC], on='file').dropna(subset=DC + FC)
    D['fold'] = D.group.map(lambda g: int(hashlib.sha256(g.encode()).hexdigest(), 16) % 5)
    for sub, q in D.groupby('subset'):
        y = (q.kind == 'fake').to_numpy(); g = q.group.to_numpy(); fc = [c for c in FC if q[c].nunique() > 1]; P = {}
        for name, cols in (('F', fc), ('D', DC), ('F+D', fc + DC)):
            p = np.full(len(q), np.nan)
            for k in range(5):
                tr, te = (q.fold != k).to_numpy(), (q.fold == k).to_numpy()
                est = make_pipeline(StandardScaler(), LogisticRegression(C=.1, class_weight='balanced', max_iter=3000, random_state=SEED))
                est.fit(q[cols].to_numpy()[tr], y[tr]); p[te] = est.predict_proba(q[cols].to_numpy()[te])[:, 1]
            P[name] = p
        u, inv = np.unique(g, return_inverse=True); idx = [np.flatnonzero(inv == i) for i in range(len(u))]; r = np.random.default_rng(SEED)
        B = {n: [] for n in P}; Bd = {'F+D-F': [], 'D-F': []}
        for _ in range(NB):
            i = np.concatenate([idx[j] for j in r.integers(0, len(u), len(u))])
            if len(np.unique(y[i])) < 2: continue
            a = {n: roc_auc_score(y[i], P[n][i]) for n in P}
            for n in P: B[n].append(a[n])
            Bd['F+D-F'].append(a['F+D'] - a['F']); Bd['D-F'].append(a['D'] - a['F'])
        A = {n: roc_auc_score(y, P[n]) for n in P}
        for n in P: rows.append(dict(cond=cond, subset=sub, model=n, auc=A[n], lo=np.quantile(B[n], .025), hi=np.quantile(B[n], .975), n=len(q)))
        for n, v in Bd.items():
            a, b = n.split('-'); rows.append(dict(cond=cond, subset=sub, model=n, auc=A[a] - A[b], lo=np.quantile(v, .025), hi=np.quantile(v, .975), n=len(q)))
R = pd.DataFrame(rows); R.to_csv(RP+'/s8/results_s7_with_bfree.csv', index=False)
pd.set_option('display.width', 200); print(R.round(3).to_string(index=False))
