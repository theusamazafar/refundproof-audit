import sys, json, numpy as np, pandas as pd
from pathlib import Path
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from scipy.special import expit

R = Path(sys.argv[1]); OUT = Path(sys.argv[2]); OUT.mkdir(exist_ok=True)
SEED = 2026; B = 1000
ev = pd.read_csv(R / 'evaluation_set.csv').set_index('image_id')
MODELS = ['ForgeLens_GenImage', 'ForgeLens_ProGAN1600']
COND = sorted({p.name.split('__')[1][:-4] for p in (R / 'features').glob('*.csv')})
F = {(m, c): pd.read_csv(R / 'features' / f'{m}__{c}.csv').set_index('image_id') for m in MODELS for c in COND}

def fus(df):
    p = df[[f'patch_{i}' for i in range(9)]].to_numpy()
    return np.column_stack([df.global_logit, p.mean(1), p.std(1), np.sort(p, 1)[:, -2:].mean(1), p.min(1)])
def X(spec, cond, ids):
    parts = []
    for m in (MODELS if spec[0] == 'both' else [spec[0]]):
        d = F[(m, cond)].loc[ids]
        parts.append(d[['global_logit']].to_numpy() if spec[1] == 'global' else fus(d))
    return np.column_stack(parts)
SPECS = {'H1_GenImage': ('ForgeLens_GenImage', 'global'), 'H1_ProGAN': ('ForgeLens_ProGAN1600', 'global'),
         'H2_GenImage': ('ForgeLens_GenImage', 'fusion'), 'H2_ProGAN': ('ForgeLens_ProGAN1600', 'fusion'),
         'H3_Both': ('both', 'fusion')}

rng = np.random.default_rng(SEED)
groups = ev.group.unique(); fold = dict(zip(groups, rng.permutation(len(groups)) % 5))
ev['fold'] = ev.group.map(fold)
gens = sorted(ev.loc[ev.kind == 'fake_damage', 'generator'].unique())
fake, rd, ru = ev.kind == 'fake_damage', ev.kind == 'real_damage', ev.kind == 'real_undamaged'
BENIGN = ['brightness_120', 'contrast_125', 'saturation_130', 'sharpen', 'autocontrast', 'crop_90']
TRANS = ['msg_1600_q85', 'msg_1280_q70', 'double_q75_q60', 'letterbox_q95', 'letterbox_q75', 'letterbox_q50']

rows = []  # one row per (spec, heldout g, condition, image)
for name, spec in SPECS.items():
    for g in gens:
        for k in range(5):
            tr = ev.index[((fake & (ev.generator != g)) | rd) & (ev.fold != k)]
            y = (ev.loc[tr, 'kind'] == 'fake_damage').astype(int).to_numpy()
            est = make_pipeline(StandardScaler(), LogisticRegression(C=.1, class_weight='balanced', max_iter=3000, random_state=SEED))
            est.fit(X(spec, 'original', tr), y)
            ptr = est.predict_proba(X(spec, 'original', tr))[:, 1]
            th = {f: float(np.quantile(ptr[y == 0], 1 - f)) for f in (.05, .10)}
            te = ev.index[((fake & (ev.generator == g)) | rd | ru) & (ev.fold == k)]
            sets = [('original', te)]
            sets += [(c, ev.index[rd & (ev.fold == k)]) for c in BENIGN]
            sets += [(c, ev.index[((fake & (ev.generator == g)) | rd) & (ev.fold == k) & ev.condition_subset]) for c in TRANS]
            for c, ids in sets:
                p = est.predict_proba(X(spec, c, ids))[:, 1]
                rows.append(pd.DataFrame({'spec': name, 'heldout': g, 'fold': k, 'cond': c, 'image_id': ids, 'p': p,
                                          'th05': th[.05], 'th10': th[.10]}))
pred = pd.concat(rows).join(ev[['kind', 'generator', 'group', 'category', 'review']], on='image_id')
pred.to_csv(OUT / 'predictions.csv.gz', index=False, compression='gzip')

def boot_auc(y, s, grp, seed=SEED):
    y, s, grp = map(np.asarray, (y, s, grp)); u = np.unique(grp); idx = {g: np.flatnonzero(grp == g) for g in u}
    r = np.random.default_rng(seed); v = []
    for _ in range(B):
        i = np.concatenate([idx[g] for g in r.choice(u, len(u))])
        if len(np.unique(y[i])) == 2: v.append(roc_auc_score(y[i], s[i]))
    return roc_auc_score(y, s), np.quantile(v, .025), np.quantile(v, .975)

res = []
# Z0 zero-shot, per generator and pooled, on original images
for m in MODELS:
    s_all = expit(F[(m, 'original')].official_canonical_logit)
    for g in gens + ['ALL']:
        ids = ev.index[(fake & ((ev.generator == g) if g != 'ALL' else True)) | rd]
        a = boot_auc(ev.loc[ids, 'kind'] == 'fake_damage', s_all.loc[ids], ev.loc[ids, 'group'])
        res.append(dict(model='Z0_' + m.split('_')[1], heldout=g, task='T1', cond='original', auc=a[0], lo=a[1], hi=a[2], n=len(ids)))
# heads
for name in SPECS:
    P = pred[pred.spec == name]
    for c in ['original'] + TRANS:
        part = P[(P.cond == c) & P.kind.isin(['fake_damage', 'real_damage'])]
        for g in gens + ['ALL']:
            q = part if g == 'ALL' else part[part.heldout == g]
            grp = q.heldout + '|' + q.group if g == 'ALL' else q.group
            a = boot_auc(q.kind == 'fake_damage', q.p, grp) if (c == 'original' or g == 'ALL') else (roc_auc_score(q.kind == 'fake_damage', q.p), np.nan, np.nan)
            row = dict(model=name, heldout=g, task='T1', cond=c, auc=a[0], lo=a[1], hi=a[2], n=len(q))
            if c == 'original':
                for f in ('05', '10'):
                    al = q.p >= q['th' + f]
                    row['fpr' + f] = al[q.kind == 'real_damage'].mean(); row['tpr' + f] = al[q.kind == 'fake_damage'].mean()
            res.append(row)
    # T2 fake vs own source
    o = P[P.cond == 'original']
    for g in gens + ['ALL']:
        q = o if g == 'ALL' else o[o.heldout == g]
        q = q[q.kind.isin(['fake_damage', 'real_undamaged'])]
        grp = q.heldout + '|' + q.group
        a = boot_auc(q.kind == 'fake_damage', q.p, grp)
        f_ = q[q.kind == 'fake_damage'].copy(); src = q[q.kind == 'real_undamaged'].groupby(['heldout', 'group']).p.mean()
        f_['src'] = [src.get((h, gr), np.nan) for h, gr in zip(f_.heldout, f_.group)]
        res.append(dict(model=name, heldout=g, task='T2', cond='original', auc=a[0], lo=a[1], hi=a[2], n=len(q),
                        pair_fake_above_source=float((f_.p > f_.src).mean()), pairs=int(f_.src.notna().sum())))
    # benign edits: alert rate at 10% threshold, averaged over the 6 held-out-generator heads
    o_rd = o[o.kind == 'real_damage']
    base = (o_rd.p >= o_rd.th10).mean()
    for c in BENIGN:
        q = P[P.cond == c]
        res.append(dict(model=name, heldout='ALL', task='benign_alert_rate_th10', cond=c, alert=(q.p >= q.th10).mean(),
                        unedited_alert=base, n=len(q)))
pd.DataFrame(res).to_csv(OUT / 'results.csv', index=False)
print('done', len(pred))
