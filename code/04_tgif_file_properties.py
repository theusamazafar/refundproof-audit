# RefundProof S3a: TGIF file-property audit (Addendum C). CPU only. Streams files over the public share; nothing large is stored.
import os, io, re, time, hashlib, zipfile, xml.etree.ElementTree as ET, urllib.parse
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import numpy as np, pandas as pd, requests
from PIL import Image
RUN = 'RefundProof_S3a'; OUT = Path(os.environ.get('RP_OUT', '/content')) / RUN; OUT.mkdir(parents=True, exist_ok=True)
TOKEN = 'xEeAzrY7ES9KA8o'; DAV = 'https://cloud.ilabt.imec.be/public.php/webdav'
S = requests.Session(); S.auth = (TOKEN, ''); S.headers['X-Requested-With'] = 'XMLHttpRequest'
LOGF = open(OUT / 'log.txt', 'a')
def log(*a):
    s = time.strftime('%H:%M:%S ') + ' '.join(map(str, a)); print(s, flush=True); LOGF.write(s + '\n'); LOGF.flush()
NS = {'d': 'DAV:'}
def list_dir(path):
    for t in range(5):
        try:
            r = S.request('PROPFIND', DAV + urllib.parse.quote(path), headers={'Depth': '1'}, timeout=120); r.raise_for_status(); break
        except Exception as e:
            log('PROPFIND retry', path, repr(e)[:120]); time.sleep(10 * (t + 1))
    else: raise RuntimeError('PROPFIND failed ' + path)
    out = []
    for resp in ET.fromstring(r.content).findall('d:response', NS):
        href = urllib.parse.unquote(resp.find('d:href', NS).text); p = href.split('/public.php/webdav', 1)[-1]
        if p.rstrip('/') == path.rstrip('/'): continue
        prop = resp.find('.//d:prop', NS); isdir = prop.find('d:resourcetype/d:collection', NS) is not None
        size = prop.find('d:getcontentlength', NS); out.append((p, isdir, int(size.text) if size is not None and size.text else 0))
    return out
def get(path):
    for t in range(5):
        try:
            r = S.get(DAV + urllib.parse.quote(path), timeout=180); r.raise_for_status(); return r.content
        except Exception as e:
            time.sleep(5 * (t + 1)); err = e
    raise err

TYPES = {'SD2-sp', 'PS-sp', 'SD2-fr', 'SDXL-fr'}; VARIANT = {'SD2-sp': 'full', 'PS-sp': 'full', 'SD2-fr': '512', 'SDXL-fr': '1024'}
def features(b):
    im = Image.open(io.BytesIO(b)); fmt = im.format; info_keys = [k for k in im.info if k not in ('dpi', 'gamma', 'srgb', 'transparency')]
    Y = np.asarray(im.convert('L'), dtype=np.float32); h, w = Y.shape
    dx = np.abs(np.diff(Y, axis=1)); dy = np.abs(np.diff(Y, axis=0))
    def ratio(d, axis):
        n = d.shape[axis]; best = 0.0
        for off in range(8):
            m = np.zeros(n, bool); m[off::8] = True
            if m.sum() == 0 or (~m).sum() == 0: continue
            a, b = (d[:, m], d[:, ~m]) if axis == 1 else (d[m], d[~m])
            best = max(best, float(a.mean() / max(1e-6, b.mean())))
        return best
    block = (ratio(dx, 1) + ratio(dy, 0)) / 2
    lap = 4 * Y[1:-1, 1:-1] - Y[:-2, 1:-1] - Y[2:, 1:-1] - Y[1:-1, :-2] - Y[1:-1, 2:]
    return dict(format=fmt, bytes=len(b), w=w, h=h, bpp=len(b) / (w * h), aspect=w / h, has_text=int(len(info_keys) > 0),
                blockiness=block, lap_var=float(lap.var()))

TARS = {'orig': 'original', 'ps-sp': 'PS-sp', 'sd2-sp': 'SD2-sp', 'sd2-fr': 'SD2-fr', 'sdxl-fr': 'SDXL-fr'}
def parse(fn, folder):
    fn = fn.split('/')[-1]; m = re.match(r'(\d+)_', fn)
    if not m or not fn.endswith('.png'): return None
    gid = m.group(1)
    if folder == 'original':
        mo = re.fullmatch(r'\d+_orig(?:_(\d+))?\.png', fn)
        return dict(kind='real', type='original', variant=mo.group(1) or 'full', group=gid) if mo else None
    if folder in TYPES and '_mask_' in fn:
        return dict(kind='fake', type=folder, variant=VARIANT[folder], group=gid)
    return None

def open_stream(path):
    r = S.get(DAV + urllib.parse.quote(path), stream=True, timeout=600); r.raise_for_status(); r.raw.decode_content = True; return r.raw

def main():
    import tarfile
    files = list_dir('/'); tree = []
    for p, isdir, size in files:
        if isdir: tree += [(q, s) for q, d, s in list_dir(p) if not d]
    pd.DataFrame(tree, columns=['path', 'size']).to_csv(OUT / 'tree.csv', index=False)
    rows = []
    for key, folder in TARS.items():
        path = f'/{key}/{key}_testing.tar.gz'; n0 = len(rows); log('streaming', path)
        with tarfile.open(fileobj=open_stream(path), mode='r|gz') as tf:
            for mem in tf:
                if not mem.isfile(): continue
                m = parse(mem.name, folder)
                if not m: continue
                b = tf.extractfile(mem).read()
                try: rows.append({**m, 'path': mem.name, **features(b)})
                except Exception as e: rows.append({**m, 'path': mem.name, 'error': repr(e)[:150]})
                if len(rows) % 500 == 0: log('features', len(rows)); pd.DataFrame(rows).to_csv(OUT / 'features_tgif.csv', index=False)
        log(folder, 'images', len(rows) - n0)
    F = pd.DataFrame(rows); F.to_csv(OUT / 'features_tgif.csv', index=False)
    log('feature errors', int(F['error'].notna().sum()) if 'error' in F else 0)
    log(F.groupby(['type', 'variant']).size().to_string())
    analyse(F.dropna(subset=['bytes']))

def analyse(F):
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score
    SEED, NB = 2026, 1000
    F = F.copy(); F['fold'] = F.group.map(lambda g: int(hashlib.sha256(g.encode()).hexdigest(), 16) % 5)
    X = lambda d: np.column_stack([np.log(d.bytes), d.bpp, d.w, d.h, d.aspect, d.has_text, d.blockiness, np.log1p(d.lap_var)])
    def boot(y, s, g):
        y, s, g = map(np.asarray, (y, s, g)); u, inv = np.unique(g, return_inverse=True); idx = [np.flatnonzero(inv == i) for i in range(len(u))]
        r = np.random.default_rng(SEED); v = []
        for _ in range(NB):
            i = np.concatenate([idx[j] for j in r.integers(0, len(u), len(u))])
            if len(np.unique(y[i])) == 2: v.append(roc_auc_score(y[i], s[i]))
        return roc_auc_score(y, s), np.quantile(v, .025), np.quantile(v, .975)
    desc = F.groupby(['kind', 'type', 'variant']).agg(n=('bytes', 'size'), fmt=('format', lambda s: s.value_counts().to_dict()),
             bpp_med=('bpp', 'median'), w_med=('w', 'median'), h_med=('h', 'median'), text_share=('has_text', 'mean'),
             block_med=('blockiness', 'median'), lap_med=('lap_var', 'median'))
    desc.to_csv(OUT / 'descriptive_tgif.csv'); log(desc.round(3).to_string())
    types = sorted(F.loc[F.kind == 'fake', 'type'].unique()); preds = []
    for t in types:
        for k in range(5):
            tr = F[(F.fold != k) & (((F.kind == 'fake') & (F.type != t)) | ((F.kind == 'real') & F.variant.isin({VARIANT[x] for x in types if x != t})))]
            te = F[(F.fold == k) & (((F.kind == 'fake') & (F.type == t)) | ((F.kind == 'real') & (F.variant == VARIANT[t])))]
            if tr.kind.nunique() < 2 or te.kind.nunique() < 2: continue
            est = make_pipeline(StandardScaler(), LogisticRegression(C=.1, class_weight='balanced', max_iter=3000, random_state=SEED))
            est.fit(X(tr), tr.kind == 'fake')
            preds.append(te.assign(heldout=t, p=est.predict_proba(X(te))[:, 1]))
    P = pd.concat(preds); P.to_csv(OUT / 'predictions_tgif.csv.gz', index=False, compression='gzip')
    res = []
    for t in types + ['ALL']:
        q = P if t == 'ALL' else P[P.heldout == t]
        a = boot(q.kind == 'fake', q.p, q.heldout + '|' + q.group)
        res.append(dict(model='file_properties_LOGO', heldout=t, auc=a[0], lo=a[1], hi=a[2], n=len(q)))
    for t in types:
        q = F[((F.kind == 'fake') & (F.type == t)) | ((F.kind == 'real') & (F.variant == VARIANT[t]))]
        for f in ['bytes', 'bpp', 'blockiness', 'lap_var', 'has_text', 'w', 'h']:
            a = roc_auc_score(q.kind == 'fake', q[f]) if q[f].nunique() > 1 else 0.5
            res.append(dict(model=f'single_{f}', heldout=t, auc=max(a, 1 - a), direction='fake_higher' if a >= .5 else 'fake_lower', n=len(q)))
    R = pd.DataFrame(res); R.to_csv(OUT / 'results_tgif.csv', index=False); log(R.round(3).to_string())

if __name__ == '__main__':
    main()
    with zipfile.ZipFile(OUT.parent / f'{RUN}_OUTPUT.zip', 'w', zipfile.ZIP_DEFLATED) as z:
        for p in OUT.rglob('*'):
            if p.is_file(): z.write(p, p.relative_to(OUT.parent).as_posix())
    log('DONE')
