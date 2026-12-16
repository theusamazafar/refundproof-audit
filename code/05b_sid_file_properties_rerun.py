# RefundProof S3b: SID-Set file-property audit (Addendum D). CPU only.
import hashlib, os, io, time, hashlib, zipfile
from pathlib import Path
import numpy as np, pandas as pd
from PIL import Image
RUN = 'RefundProof_S3b'; OUT = Path(os.environ.get('RP_OUT', '/content')) / RUN; OUT.mkdir(parents=True, exist_ok=True)
REPO = 'saberzl/SID_Set'
LOGF = open(OUT / 'log.txt', 'a')
def log(*a):
    s = time.strftime('%H:%M:%S ') + ' '.join(map(str, a)); print(s, flush=True); LOGF.write(s + '\n'); LOGF.flush()

def jpeg_q(im):
    try:
        q = im.quantization[0]; s = np.mean(list(q)[:64]) if not isinstance(q, dict) else None
    except Exception: return 100.0
    base = np.array([16,11,10,16,24,40,51,61,12,12,14,19,26,58,60,55,14,13,16,24,40,57,69,56,14,17,22,29,51,87,80,62,18,22,37,56,68,109,103,77,24,35,55,64,81,104,113,92,49,64,78,87,103,121,120,101,72,92,95,98,112,100,103,99], float)
    t = np.array(list(im.quantization[0])[:64], float); s = 100 * np.mean(t) / np.mean(base)
    return float(np.clip((200 - s) / 2 if s <= 100 else 5000 / s, 1, 100))

def features(b):
    im = Image.open(io.BytesIO(b)); fmt = im.format
    info_keys = [k for k in im.info if k not in ('dpi', 'gamma', 'srgb', 'transparency', 'jfif', 'jfif_version', 'jfif_unit', 'jfif_density', 'progressive', 'progression', 'adobe', 'adobe_transform')]
    exif = int(bool(im.info.get('exif')) or len(im.getexif()) > 0)
    q = jpeg_q(im) if fmt == 'JPEG' else 100.0
    Y = np.asarray(im.convert('L'), dtype=np.float32); h, w = Y.shape
    dx = np.abs(np.diff(Y, axis=1)); dy = np.abs(np.diff(Y, axis=0))
    def ratio(d, axis):
        n = d.shape[axis]; best = 0.0
        for off in range(8):
            m = np.zeros(n, bool); m[off::8] = True
            if m.sum() == 0 or (~m).sum() == 0: continue
            a, c = (d[:, m], d[:, ~m]) if axis == 1 else (d[m], d[~m])
            best = max(best, float(a.mean() / max(1e-6, c.mean())))
        return best
    lap = 4 * Y[1:-1, 1:-1] - Y[:-2, 1:-1] - Y[2:, 1:-1] - Y[1:-1, :-2] - Y[1:-1, 2:]
    return dict(format=fmt, is_jpeg=int(fmt == 'JPEG'), is_png=int(fmt == 'PNG'), jpeg_q=q, exif=exif, bytes=len(b), w=w, h=h,
                bpp=len(b) / (w * h), aspect=w / h, has_text=int(fmt == 'PNG' and len([k for k in info_keys if k not in ('exif', 'icc_profile')]) > 0),
                blockiness=(ratio(dx, 1) + ratio(dy, 0)) / 2, lap_var=float(lap.var()))

def list_files():
    from huggingface_hub import HfApi
    return [(f.path, getattr(f, 'size', 0) or 0) for f in HfApi().list_repo_tree(REPO, repo_type='dataset', recursive=True) if hasattr(f, 'size')]
def fetch(path):
    from huggingface_hub import hf_hub_download
    return hf_hub_download(REPO, path, repo_type='dataset')

def main():
    import pyarrow.parquet as pq
    files = list_files(); pd.DataFrame(files, columns=['path', 'size']).to_csv(OUT / 'tree.csv', index=False)
    val = sorted(p for p, s in files if p.endswith('.parquet') and 'valid' in p.lower())
    log('validation shards', val)
    rows = []; idcol = None
    for p in val:
        pf = pq.ParquetFile(fetch(p)); log('schema', pf.schema_arrow)
        names = pf.schema_arrow.names
        imgcol = next(n for n in names if 'image' in n.lower() and 'mask' not in n.lower())
        idcol = idcol or next((n for n in names if n.lower() in ('img_id', 'image_id', 'id')), None)
        for batch in pf.iter_batches(batch_size=256):
            d = batch.to_pydict()
            for i in range(len(d[imgcol])):
                cell = d[imgcol][i]; b = cell['bytes'] if isinstance(cell, dict) else cell
                lab = int(d['label'][i]); gid = str(d[idcol][i]) if idcol else f'{p}:{len(rows)}'
                base = dict(kind='real' if lab == 0 else 'fake', type={0: 'real', 1: 'synthetic', 2: 'tampered'}[lab], group=gid,
                            src_path=(cell.get('path') if isinstance(cell, dict) else None), sha256=hashlib.sha256(b).hexdigest())
                try: rows.append({**base, **features(b)})
                except Exception as e: rows.append({**base, 'error': repr(e)[:150]})
                if len(rows) % 1000 == 0: log('features', len(rows)); pd.DataFrame(rows).to_csv(OUT / 'features_sid.csv', index=False)
    F = pd.DataFrame(rows); F.to_csv(OUT / 'features_sid.csv', index=False)
    log('id column', idcol, 'feature errors', int(F['error'].notna().sum()) if 'error' in F else 0)
    log(F.groupby('type').size().to_string())
    analyse(F.dropna(subset=['bytes']))

def analyse(F):
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score
    SEED, NB = 2026, 1000
    F = F.copy(); F['fold'] = F.group.map(lambda g: int(hashlib.sha256(g.encode()).hexdigest(), 16) % 5)
    X = lambda d: np.column_stack([np.log(d.bytes), d.bpp, d.w, d.h, d.aspect, d.has_text, d.blockiness, np.log1p(d.lap_var),
                                   d.is_jpeg, d.is_png, d.jpeg_q, d.exif])
    def boot(y, s, g):
        y, s, g = map(np.asarray, (y, s, g)); u, inv = np.unique(g, return_inverse=True); idx = [np.flatnonzero(inv == i) for i in range(len(u))]
        r = np.random.default_rng(SEED); v = []
        for _ in range(NB):
            i = np.concatenate([idx[j] for j in r.integers(0, len(u), len(u))])
            if len(np.unique(y[i])) == 2: v.append(roc_auc_score(y[i], s[i]))
        return roc_auc_score(y, s), np.quantile(v, .025), np.quantile(v, .975)
    desc = F.groupby('type').agg(n=('bytes', 'size'), fmt=('format', lambda s: s.value_counts().to_dict()), q_med=('jpeg_q', 'median'),
             exif=('exif', 'mean'), bpp_med=('bpp', 'median'), w_med=('w', 'median'), h_med=('h', 'median'), text=('has_text', 'mean'),
             block_med=('blockiness', 'median'), lap_med=('lap_var', 'median'))
    desc.to_csv(OUT / 'descriptive_sid.csv'); log(desc.round(3).to_string())
    types = ['synthetic', 'tampered']; preds = []
    for t in types:
        for k in range(5):
            tr = F[(F.fold != k) & ((F.kind == 'real') | (F.type.isin([x for x in types if x != t])))]
            te = F[(F.fold == k) & ((F.kind == 'real') | (F.type == t))]
            est = make_pipeline(StandardScaler(), LogisticRegression(C=.1, class_weight='balanced', max_iter=3000, random_state=SEED))
            est.fit(X(tr), tr.kind == 'fake'); preds.append(te.assign(heldout=t, p=est.predict_proba(X(te))[:, 1]))
    P = pd.concat(preds); P.to_csv(OUT / 'predictions_sid.csv.gz', index=False, compression='gzip')
    res = []
    for t in types + ['ALL']:
        q = P if t == 'ALL' else P[P.heldout == t]
        a = boot(q.kind == 'fake', q.p, q.heldout + '|' + q.group); res.append(dict(model='file_properties_LOGO', heldout=t, auc=a[0], lo=a[1], hi=a[2], n=len(q)))
    for t in types:
        q = F[(F.kind == 'real') | (F.type == t)]
        for f in ['bytes', 'bpp', 'blockiness', 'lap_var', 'has_text', 'w', 'h', 'is_jpeg', 'jpeg_q', 'exif']:
            a = roc_auc_score(q.kind == 'fake', q[f]) if q[f].nunique() > 1 else 0.5
            res.append(dict(model=f'single_{f}', heldout=t, auc=max(a, 1 - a), direction='fake_higher' if a >= .5 else 'fake_lower', n=len(q)))
    R = pd.DataFrame(res); R.to_csv(OUT / 'results_sid.csv', index=False); log(R.round(3).to_string())

if __name__ == '__main__':
    main()
    with zipfile.ZipFile(OUT.parent / f'{RUN}_OUTPUT.zip', 'w', zipfile.ZIP_DEFLATED) as z:
        for p in OUT.rglob('*'):
            if p.is_file(): z.write(p, p.relative_to(OUT.parent).as_posix())
    log('DONE')
    try:
        from google.colab import files; files.download(str(OUT.parent / f'{RUN}_OUTPUT.zip'))
    except Exception as e: log('auto-download skipped', repr(e)[:100])
