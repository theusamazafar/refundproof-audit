import sys, hashlib, numpy as np, pandas as pd
from pathlib import Path
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from scipy.special import expit

B_DIR, C_DIR, OUT = map(Path, sys.argv[1:4]); OUT.mkdir(exist_ok=True)
SEED, NB = 2026, 1000
ev = pd.read_csv(C_DIR / 'evaluation_set.csv').set_index('image_id')
ev['fold'] = ev.group.map(lambda g: int(hashlib.sha256(g.encode()).hexdigest(), 16) % 5)
gens = sorted(ev.loc[ev.kind == 'fake_damage', 'generator'].unique())
fake, rd = ev.kind == 'fake_damage', ev.kind == 'real_damage'
M = ['ForgeLens_GenImage', 'ForgeLens_ProGAN1600']
F = {('orig', m): pd.read_csv(B_DIR / 'features' / f'{m}__original.csv').set_index('image_id') for m in M}
F |= {('norm', m): pd.read_csv(C_DIR / 'features' / f'FL_{m.split("_")[1]}_norm.csv').set_index('image_id') for m in M}
P = pd.read_csv(C_DIR / 'features' / 'props.csv').set_index('image_id')
TFn = pd.read_csv(C_DIR / 'features' / 'TF_norm.csv').set_index('image_id')
TFo = pd.read_csv(C_DIR / 'features' / 'TF_original.csv').set_index('image_id')

# A1 descriptive
P2 = P.join(ev[['kind', 'generator']]); P2['mp'] = P2.width * P2.height / 1e6
P2['grp'] = np.where(P2.kind == 'fake_damage', 'fake:' + P2.generator, P2.kind)
a1 = P2.groupby('grp').agg(n=('bytes', 'size'), png_share=('format', lambda s: (s == 'PNG').mean()),
    bytes_kb_median=('bytes', lambda s: s.median() / 1e3), mp_median=('mp', 'median'),
    long_side_median=('width', lambda s: np.nan), jpeg_q_median=('jpeg_q_est', 'median'),
    exif_share=('exif', 'mean'), icc_share=('icc', 'mean'),
    sub420_share=('subsampling', lambda s: (s == 2).mean()))
a1['long_side_median'] = P2.assign(ls=P2[['width', 'height']].max(1)).groupby('grp').ls.median()
a1.round(3).to_csv(OUT / 'A1_file_properties.csv')

def fus(d):
    p = d[[f'patch_{i}' for i in range(9)]].to_numpy()
    return np.column_stack([d.global_logit, p.mean(1), p.std(1), np.sort(p, 1)[:, -2:].mean(1), p.min(1)])
def meta(ids):
    q = P.loc[ids]
    return np.column_stack([np.log(q.bytes), np.log(q.width * q.height), q.width / q.height,
                            q.jpeg_q_est.fillna(100), (q.format == 'PNG').astype(float), q.exif.astype(float)])
def feats(spec, ids):
    kind, src = spec[0], spec[1]
    if kind == 'meta': return meta(ids)
    if kind == 'tf': return TFn.loc[ids, ['tf_score', 'tf_map_mean', 'tf_map_p99', 'tf_frac_05', 'tf_conf_mean']].to_numpy()
    ms = M if kind == 'both' else [kind]
    return np.column_stack([fus(F[(src, m)].loc[ids]) if spec[2] == 'fusion' else F[(src, m)].loc[ids, ['global_logit']].to_numpy() for m in ms]) if len(spec) == 3 else None
HEADS = {'A2_Metadata_orig': ('meta', 'orig'),
         'H1_GenImage_orig': ('ForgeLens_GenImage', 'orig', 'global'), 'H2_GenImage_orig': ('ForgeLens_GenImage', 'orig', 'fusion'),
         'H3_Both_orig': ('both', 'orig', 'fusion'),
         'H1_GenImage_norm': ('ForgeLens_GenImage', 'norm', 'global'), 'H1_ProGAN_norm': ('ForgeLens_ProGAN1600', 'norm', 'global'),
         'H2_GenImage_norm': ('ForgeLens_GenImage', 'norm', 'fusion'), 'H2_ProGAN_norm': ('ForgeLens_ProGAN1600', 'norm', 'fusion'),
         'H3_Both_norm': ('both', 'norm', 'fusion'), 'A5_TruFor_head_norm': ('tf', 'norm')}

rows = []
for name, spec in HEADS.items():
    for g in gens:
        for k in range(5):
            tr = ev.index[((fake & (ev.generator != g)) | rd) & (ev.fold != k)]
            y = (ev.loc[tr, 'kind'] == 'fake_damage').astype(int)
            est = make_pipeline(StandardScaler(), LogisticRegression(C=.1, class_weight='balanced', max_iter=3000, random_state=SEED)).fit(feats(spec, tr), y)
            te = ev.index[((fake & (ev.generator == g)) | (ev.kind != 'fake_damage')) & (ev.fold == k)]
            rows.append(pd.DataFrame({'model': name, 'heldout': g, 'image_id': te, 'p': est.predict_proba(feats(spec, te))[:, 1]}))
pred = pd.concat(rows).join(ev[['kind', 'group']], on='image_id')
# zero-shot scores (same per-generator evaluation sets)
zs = {'Z0_GenImage_orig': expit(F[('orig', 'ForgeLens_GenImage')].official_canonical_logit),
      'Z0_GenImage_norm': expit(F[('norm', 'ForgeLens_GenImage')].official_canonical_logit),
      'Z0_ProGAN_norm': expit(F[('norm', 'ForgeLens_ProGAN1600')].official_canonical_logit),
      'A4_TruFor_zero_norm': TFn.tf_score, 'A4_TruFor_zero_orig_subset': TFo.tf_score.dropna(),
      'A2_FileSize_only_orig': np.log(P.bytes)}
for name, s in zs.items():
    for g in gens:
        te = ev.index[(fake & (ev.generator == g)) | (ev.kind != 'fake_damage')].intersection(s.index)
        rows.append(pd.DataFrame({'model': name, 'heldout': g, 'image_id': te, 'p': s.loc[te].to_numpy()}))
pred = pd.concat(rows).drop(columns=['kind', 'group'], errors='ignore').join(ev[['kind', 'group']], on='image_id')
pred.to_csv(OUT / 'predictions_c.csv.gz', index=False, compression='gzip')

def boot(y, s, grp):
    y, s, grp = map(np.asarray, (y, s, grp)); u, inv = np.unique(grp, return_inverse=True)
    idx = [np.flatnonzero(inv == i) for i in range(len(u))]; r = np.random.default_rng(SEED); v = []
    for _ in range(NB):
        i = np.concatenate([idx[j] for j in r.integers(0, len(u), len(u))])
        if len(np.unique(y[i])) == 2: v.append(roc_auc_score(y[i], s[i]))
    return roc_auc_score(y, s), np.quantile(v, .025), np.quantile(v, .975)
res = []
for name, q0 in pred.groupby('model'):
    for task, neg in (('T1', 'real_damage'), ('T2', 'real_undamaged')):
        q1 = q0[q0.kind.isin(['fake_damage', neg])]
        for g in gens + ['ALL']:
            q = q1 if g == 'ALL' else q1[q1.heldout == g]
            a = boot(q.kind == 'fake_damage', q.p, q.heldout + '|' + q.group) if (g == 'ALL' or task == 'T1') else (roc_auc_score(q.kind == 'fake_damage', q.p), np.nan, np.nan)
            res.append(dict(model=name, task=task, heldout=g, auc=a[0], lo=a[1], hi=a[2], n=len(q)))
pd.DataFrame(res).to_csv(OUT / 'results_c.csv', index=False)
print('done')
