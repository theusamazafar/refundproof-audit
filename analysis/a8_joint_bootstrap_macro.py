import os
RP=os.environ.get('RP_ROOT',os.path.join(os.path.dirname(os.path.abspath(__file__)),'..','data'))
os.makedirs(os.path.join(RP,'fb2/out_e'),exist_ok=True)
# Addendum L (exploratory reporting, 2026-12-15): joint group bootstrap across held-out runs,
# macro-average AUROC over held-out generators, transmission-subset original AUROC.
import numpy as np, pandas as pd
from pathlib import Path
from sklearn.metrics import roc_auc_score
from scipy.special import expit
SEED, NB = 2026, 1000
O = Path(RP+'/fb2/out_e')
C = pd.read_csv(RP+'/fb2/out_c/predictions_c.csv.xz')
D = pd.read_csv(RP+'/fb2/out_d/predictions_d.csv.xz')
P = pd.read_csv(RP+'/fb2/out/predictions.csv.xz', usecols=['spec','heldout','cond','image_id','p','kind','group'])
# zero-shot ProGAN1600 on original files, same per-generator evaluation sets as analyze_c
ev = pd.read_csv(RP+'/fb2c/raw/RefundProof_FB2c/evaluation_set.csv').set_index('image_id')
F = pd.read_csv(RP+'/fb2/raw/RefundProof_FB2b/features/ForgeLens_ProGAN1600__original.csv').set_index('image_id')
s = expit(F.official_canonical_logit); gens = sorted(ev.loc[ev.kind=='fake_damage','generator'].unique()); rows=[]
for g in gens:
    te = ev.index[((ev.kind=='fake_damage')&(ev.generator==g))|(ev.kind!='fake_damage')].intersection(s.index)
    rows.append(pd.DataFrame({'model':'Z0_ProGAN_orig','heldout':g,'image_id':te,'p':s.loc[te].to_numpy()}))
Z = pd.concat(rows).join(ev[['kind','group']], on='image_id')
S = {}
for m, q in C.groupby('model'): S[m] = q
S['Z0_ProGAN_orig'] = Z
for (m, c), q in D.groupby(['model','cond']): S[f'{m}_{c}'] = q
for sp in ['H1_ProGAN','H2_ProGAN']:
    q = P[(P.spec==sp)&(P.cond=='original')]; S[f'{sp}_orig'] = q.drop(columns=['spec','cond'])
for sp in ['H2_GenImage','H3_Both']:
    t = P[(P.spec==sp)&(P.cond=='msg_1600_q85')]; o = P[(P.spec==sp)&(P.cond=='original')]
    k = t[['heldout','image_id']]; S[f'{sp}_trans_msg1600q85'] = t.drop(columns=['spec','cond'])
    S[f'{sp}_trans_original'] = o.merge(k, on=['heldout','image_id']).drop(columns=['spec','cond'])
def stats(q, task):
    neg = 'real_damage' if task=='T1' else 'real_undamaged'
    q = q[q.kind.isin(['fake_damage', neg])].reset_index(drop=True)
    y = (q.kind=='fake_damage').to_numpy(); p = q.p.to_numpy(); h = q.heldout.to_numpy(); g = q.group.to_numpy()
    hs = sorted(set(h))
    def calc(idx):
        yy, pp, hh = y[idx], p[idx], h[idx]
        pooled = roc_auc_score(yy, pp) if len(set(yy))==2 else np.nan
        per = [roc_auc_score(yy[hh==k], pp[hh==k]) for k in hs if len(set(yy[hh==k]))==2]
        return pooled, np.mean(per)
    u, inv = np.unique(g, return_inverse=True); idx = [np.flatnonzero(inv==i) for i in range(len(u))]
    r = np.random.default_rng(SEED); B = []
    for _ in range(NB):
        sel = np.concatenate([idx[j] for j in r.integers(0, len(u), len(u))]); B.append(calc(sel))
    B = np.array(B); est = calc(np.arange(len(y)))
    per = {k: roc_auc_score(y[h==k], p[h==k]) for k in hs}
    return dict(pooled=est[0], pooled_lo=np.nanquantile(B[:,0],.025), pooled_hi=np.nanquantile(B[:,0],.975),
                macro=est[1], macro_lo=np.nanquantile(B[:,1],.025), macro_hi=np.nanquantile(B[:,1],.975),
                per_min=min(per.values()), per_max=max(per.values()), n=len(y), **{f'gen_{k}':v for k,v in per.items()})
res = []
for name, q in S.items():
    for task in ('T1','T2'):
        if 'trans' in name and task=='T2': continue
        res.append(dict(model=name, task=task, **stats(q, task)))
R = pd.DataFrame(res); R.to_csv(O/'results_e.csv', index=False)
print(R[['model','task','pooled','pooled_lo','pooled_hi','macro','macro_lo','macro_hi','per_min','per_max','n']].round(3).to_string())
# paired decrease H3, normalized minus history-matched (T1), joint group bootstrap
Dd = pd.read_csv(RP+'/fb2/out_d/predictions_d.csv.xz'); q = Dd[(Dd.model=='H3_Both')&(Dd.kind.isin(['fake_damage','real_damage']))]
a = q[q.cond=='norm'].set_index(['heldout','image_id']); b = q[q.cond=='hist'].set_index(['heldout','image_id']).loc[a.index]
y = (a.kind=='fake_damage').to_numpy(); pa, pb, g = a.p.to_numpy(), b.p.to_numpy(), a.group.to_numpy()
u, inv = np.unique(g, return_inverse=True); idx = [np.flatnonzero(inv==i) for i in range(len(u))]; r = np.random.default_rng(SEED); v = []
for _ in range(NB):
    s = np.concatenate([idx[j] for j in r.integers(0, len(u), len(u))]); v.append(roc_auc_score(y[s], pa[s]) - roc_auc_score(y[s], pb[s]))
pd.DataFrame([dict(model='H3_Both', task='T1', diff=roc_auc_score(y, pa)-roc_auc_score(y, pb), lo=np.quantile(v,.025), hi=np.quantile(v,.975))]).to_csv(O/'paired_norm_minus_hist_H3.csv', index=False)
