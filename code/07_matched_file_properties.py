# RefundProof S5: does the MATCHED protocol remove file-level cues? (Addendum G). CPU only. Uses S4 images/manifest.
import os, io, time, hashlib, zipfile
from pathlib import Path
import numpy as np, pandas as pd
from PIL import Image, ImageOps
ROOT = Path(os.environ.get('RP_OUT', '/content')); OUT = ROOT / 'RefundProof_S5'; OUT.mkdir(parents=True, exist_ok=True)
MAN = ROOT / 'RefundProof_S4' / 'manifest.csv'
def log(*a): print(time.strftime('%H:%M:%S'), *a, flush=True)
def jpeg_q(im):
    base = np.array([16,11,10,16,24,40,51,61,12,12,14,19,26,58,60,55,14,13,16,24,40,57,69,56,14,17,22,29,51,87,80,62,18,22,37,56,68,109,103,77,24,35,55,64,81,104,113,92,49,64,78,87,103,121,120,101,72,92,95,98,112,100,103,99], float)
    t = np.array(list(im.quantization[0])[:64], float); s = 100 * np.mean(t) / np.mean(base)
    return float(np.clip((200 - s) / 2 if s <= 100 else 5000 / s, 1, 100))
def matched_bytes(f):
    with Image.open(f) as im: img = ImageOps.exif_transpose(im).convert('RGB')
    w, h = img.size; s = min(w, h); img = img.crop(((w - s) // 2, (h - s) // 2, (w - s) // 2 + s, (h - s) // 2 + s))
    img = img.resize((512, 512), Image.Resampling.LANCZOS); b = io.BytesIO(); img.save(b, 'JPEG', quality=90, subsampling=2); return b.getvalue()
def features(b):
    im = Image.open(io.BytesIO(b)); fmt = im.format
    info = [k for k in im.info if k not in ('dpi', 'gamma', 'srgb', 'transparency', 'jfif', 'jfif_version', 'jfif_unit', 'jfif_density', 'progressive', 'progression', 'adobe', 'adobe_transform', 'exif', 'icc_profile')]
    q = jpeg_q(im) if fmt == 'JPEG' else 100.0
    Y = np.asarray(im.convert('L'), dtype=np.float32); h, w = Y.shape
    dx = np.abs(np.diff(Y, axis=1)); dy = np.abs(np.diff(Y, axis=0))
    def ratio(d, axis):
        n = d.shape[axis]; best = 0.0
        for off in range(8):
            m = np.zeros(n, bool); m[off::8] = True
            a, c = (d[:, m], d[:, ~m]) if axis == 1 else (d[m], d[~m])
            best = max(best, float(a.mean() / max(1e-6, c.mean())))
        return best
    lap = 4 * Y[1:-1, 1:-1] - Y[:-2, 1:-1] - Y[2:, 1:-1] - Y[1:-1, :-2] - Y[1:-1, 2:]
    return dict(bytes=len(b), w=w, h=h, bpp=len(b) / (w * h), aspect=w / h, is_png=int(fmt == 'PNG'), jpeg_q=q,
                has_text=int(fmt == 'PNG' and len(info) > 0), blockiness=(ratio(dx, 1) + ratio(dy, 0)) / 2, lap_var=float(lap.var()))
FEATS = ['bytes', 'bpp', 'w', 'h', 'aspect', 'is_png', 'jpeg_q', 'has_text', 'blockiness', 'lap_var']
def X(d, cols):
    return np.column_stack([np.log(d[c]) if c in ('bytes', 'lap_var') else d[c] for c in cols]).astype(float)
def main():
    M = pd.read_csv(MAN, dtype={'group': str}); files = sorted(set(M.file)); rows = []
    for i, f in enumerate(files):
        for cond in ('original', 'matched'):
            try: rows.append(dict(file=f, cond=cond, **features(Path(f).read_bytes() if cond == 'original' else matched_bytes(f))))
            except Exception as e: rows.append(dict(file=f, cond=cond, error=repr(e)[:150]))
        if (i + 1) % 500 == 0: log('features', i + 1, '/', len(files))
    F = pd.DataFrame(rows); F.to_csv(OUT / 'features_s5.csv', index=False)
    log('errors', int(F['error'].notna().sum()) if 'error' in F else 0)
    analyse(M.merge(F.dropna(subset=['bytes']), on='file'))
def analyse(D):
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score
    SEED, NB = 2026, 1000
    D = D.copy(); D['fold'] = D.group.map(lambda g: int(hashlib.sha256(g.encode()).hexdigest(), 16) % 5); res = []
    def boot(y, s, g):
        u, inv = np.unique(g, return_inverse=True); idx = [np.flatnonzero(inv == i) for i in range(len(u))]; r = np.random.default_rng(SEED); v = []
        for _ in range(NB):
            i = np.concatenate([idx[j] for j in r.integers(0, len(u), len(u))])
            if len(np.unique(y[i])) == 2: v.append(roc_auc_score(y[i], s[i]))
        return roc_auc_score(y, s), np.quantile(v, .025), np.quantile(v, .975)
    for (sub, cond), q in D.groupby(['subset', 'cond']):
        cols = [c for c in FEATS if q[c].nunique() > 1]; p = np.full(len(q), np.nan); y = (q.kind == 'fake').to_numpy()
        for k in range(5):
            tr, te = (q.fold != k).to_numpy(), (q.fold == k).to_numpy()
            if te.sum() == 0 or len(np.unique(y[tr])) < 2: continue
            est = make_pipeline(StandardScaler(), LogisticRegression(C=.1, class_weight='balanced', max_iter=3000, random_state=SEED))
            est.fit(X(q[tr], cols), y[tr]); p[te] = est.predict_proba(X(q[te], cols))[:, 1]
        ok = ~np.isnan(p); a = boot(y[ok], p[ok], q.group.to_numpy()[ok]); res.append(dict(subset=sub, cond=cond, model='file_properties_5fold', auc=a[0], lo=a[1], hi=a[2], n_features=len(cols), features='|'.join(cols)))
        for c in FEATS:
            s = roc_auc_score(y, q[c]) if q[c].nunique() > 1 else 0.5
            res.append(dict(subset=sub, cond=cond, model='single_' + c, auc=max(s, 1 - s), direction='fake_higher' if s >= .5 else 'fake_lower'))
    R = pd.DataFrame(res); R.to_csv(OUT / 'results_s5.csv', index=False)
    print(R[R.model == 'file_properties_5fold'][['subset', 'cond', 'auc', 'lo', 'hi', 'n_features']].round(3).to_string(index=False))
    W = R[R.model != 'file_properties_5fold'].pivot_table(index=['subset', 'model'], columns='cond', values='auc').round(3); print(W.to_string())
if __name__ == '__main__':
    main()
    z = ROOT / 'RefundProof_S5_OUTPUT.zip'
    with zipfile.ZipFile(z, 'w', zipfile.ZIP_DEFLATED) as zf:
        for p in OUT.rglob('*'): zf.write(p, p.relative_to(ROOT).as_posix())
    log('DONE')
    try:
        from google.colab import files; files.download(str(z))
    except Exception as e: log('auto-download skipped', repr(e)[:100])
