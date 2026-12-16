# RefundProof S4b: zero-shot detectors on TGIF and SID-Set, ORIGINAL vs MATCHED (Addendum E) + FORMAT-only and RESIZE-only (Addendum F). Colab T4 GPU.
import os, io, re, sys, time, hashlib, zipfile, tarfile, subprocess, urllib.parse, urllib.request
from pathlib import Path
import numpy as np, pandas as pd
from PIL import Image, ImageOps
ROOT = Path(os.environ.get('RP_OUT', '/content')); RUN = 'RefundProof_S4'; OUT = ROOT / RUN; OUT.mkdir(parents=True, exist_ok=True)
DATA = ROOT / 's4_data'; DATA.mkdir(exist_ok=True); WORK = ROOT / 's4_work'; WORK.mkdir(exist_ok=True)
N_FAKE, N_SID = 600, 600
LOGF = open(OUT / 'log.txt', 'a')
def log(*a):
    s = time.strftime('%H:%M:%S ') + ' '.join(map(str, a)); print(s, flush=True); LOGF.write(s + '\n'); LOGF.flush()

# ---------------- data ----------------
TG_TOKEN = 'xEeAzrY7ES9KA8o'; TG_DAV = 'https://cloud.ilabt.imec.be/public.php/webdav'
def tg_stream(path):
    import requests
    s = requests.Session(); s.auth = (TG_TOKEN, ''); s.headers['X-Requested-With'] = 'XMLHttpRequest'
    r = s.get(TG_DAV + urllib.parse.quote(path), stream=True, timeout=600); r.raise_for_status(); r.raw.decode_content = True; return r.raw
def sid_files():
    from huggingface_hub import HfApi
    return sorted(f.path for f in HfApi().list_repo_tree('saberzl/SID_Set', repo_type='dataset', recursive=True)
                  if hasattr(f, 'size') and f.path.endswith('.parquet') and 'valid' in f.path.lower())
def sid_fetch(p):
    from huggingface_hub import hf_hub_download
    return hf_hub_download('saberzl/SID_Set', p, repo_type='dataset')

def build_data():
    man = OUT / 'manifest.csv'
    if man.exists(): return pd.read_csv(man, dtype={'group': str})
    rows = []
    want = {'orig': None, 'sdxl-fr': N_FAKE, 'sd2-sp': N_FAKE}
    for key, cap in want.items():
        n = 0; log('TGIF', key)
        with tarfile.open(fileobj=tg_stream(f'/{key}/{key}_testing.tar.gz'), mode='r|gz') as tf:
            for mem in tf:
                if not mem.isfile() or not mem.name.endswith('.png'): continue
                fn = mem.name.split('/')[-1]; gid = re.match(r'(\d+)_', fn)
                if not gid: continue
                if key == 'orig':
                    mo = re.fullmatch(r'\d+_orig(?:_(\d+))?\.png', fn)
                    if not mo or mo.group(1) not in (None, '1024'): continue
                    subset = 'TGIF-SD2sp' if mo.group(1) is None else 'TGIF-SDXL'; kind = 'real'
                else:
                    if '_mask_' not in fn: continue
                    subset = 'TGIF-SDXL' if key == 'sdxl-fr' else 'TGIF-SD2sp'; kind = 'fake'
                    if cap and n >= cap: break
                dst = DATA / f'tgif_{key}_{fn}'; dst.write_bytes(tf.extractfile(mem).read()); n += 1
                rows.append(dict(file=str(dst), subset=subset, kind=kind, group='t' + gid.group(1)))
        log('TGIF', key, n)
    import pyarrow.parquet as pq
    quota = {0: N_SID, 1: N_SID, 2: N_SID}; got = {0: 0, 1: 0, 2: 0}; seen = 0
    for p in sid_files():
        if all(got[k] >= quota[k] for k in got): break
        pf = pq.ParquetFile(sid_fetch(p))
        for batch in pf.iter_batches(batch_size=128, columns=['img_id', 'image', 'label']):
            d = batch.to_pydict()
            for i in range(len(d['label'])):
                seen += 1; lab = int(d['label'][i])
                if int(hashlib.sha256(str(d['img_id'][i]).encode()).hexdigest(), 16) % 3 or got[lab] >= quota[lab]: continue
                b = d['image'][i]['bytes']; ext = '.png' if b[:4] == b'\x89PNG' else '.jpg'
                dst = DATA / f'sid_{lab}_{d["img_id"][i]}{ext}'.replace('/', '_'); dst.write_bytes(b); got[lab] += 1
                for sub in (['SID-synthetic', 'SID-tampered'] if lab == 0 else ['SID-synthetic' if lab == 1 else 'SID-tampered']):
                    rows.append(dict(file=str(dst), subset=sub, kind='real' if lab == 0 else 'fake', group='s' + str(d['img_id'][i])))
        log('SID', p, got)
    M = pd.DataFrame(rows); M.to_csv(man, index=False); log(M.groupby(['subset', 'kind']).size().to_string()); return M

def matched(img):
    w, h = img.size; s = min(w, h); img = img.crop(((w - s) // 2, (h - s) // 2, (w - s) // 2 + s, (h - s) // 2 + s))
    img = img.resize((512, 512), Image.Resampling.LANCZOS); b = io.BytesIO(); img.save(b, 'JPEG', quality=90, subsampling=2); b.seek(0)
    return Image.open(b).convert('RGB')
def format_only(img):
    b = io.BytesIO(); img.save(b, 'JPEG', quality=90, subsampling=2); b.seek(0); return Image.open(b).convert('RGB')
def resize_only(img):
    w, h = img.size; s = min(w, h); img = img.crop(((w - s) // 2, (h - s) // 2, (w - s) // 2 + s, (h - s) // 2 + s))
    return img.resize((512, 512), Image.Resampling.LANCZOS)
def matched_q(q):
    def f(img):
        img = resize_only(img); b = io.BytesIO(); img.save(b, 'JPEG', quality=q, subsampling=2); b.seek(0); return Image.open(b).convert('RGB')
    return f
CONDS = {'original': lambda i: i, 'matched': matched, 'format': format_only, 'resize': resize_only, 'matched_q75': matched_q(75), 'matched_q95': matched_q(95)}
def load_rgb(f):
    with Image.open(f) as im: return ImageOps.exif_transpose(im).convert('RGB')

# ---------------- detectors ----------------
def detectors(device):
    import torch
    dets = {}
    # NPR
    def npr():
        repo = WORK / 'NPR'
        if not repo.exists(): subprocess.run(f'git clone -q --depth 1 https://github.com/chuangchuangtan/NPR-DeepfakeDetection {repo}', shell=True, check=True)
        sys.path.insert(0, str(repo)); from networks.resnet import resnet50; sys.path.pop(0)
        for k in [k for k in sys.modules if k == 'networks' or k.startswith('networks.')]: sys.modules.pop(k)
        m = resnet50(num_classes=1); sd = torch.load(repo / 'NPR.pth', map_location='cpu', weights_only=False)['model']; m.load_state_dict({k[7:] if k.startswith('module.') else k: v for k, v in sd.items()}); m.eval().to(device)
        import torchvision.transforms as T
        tr = T.Compose([T.Resize((256, 256)), T.ToTensor(), T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])])
        def f(imgs):
            with torch.no_grad(): return m(torch.stack([tr(i) for i in imgs]).to(device)).float().cpu().numpy().reshape(-1)
        return f
    # UnivFD
    def univfd():
        subprocess.run('pip -q install git+https://github.com/openai/CLIP.git ftfy regex 2>&1 | tail -1', shell=True)
        import clip, torch.nn as nn
        w = WORK / 'fc_weights.pth'
        if not w.exists(): urllib.request.urlretrieve('https://github.com/WisconsinAIVision/UniversalFakeDetect/raw/main/pretrained_weights/fc_weights.pth', w)
        model, _ = clip.load('ViT-L/14', device='cpu'); model = model.float().eval().to(device)
        fc = nn.Linear(768, 1); fc.load_state_dict(torch.load(w, map_location='cpu')); fc.eval().to(device)
        import torchvision.transforms as T
        tr = T.Compose([T.CenterCrop(224), T.ToTensor(), T.Normalize([0.48145466, 0.4578275, 0.40821073], [0.26862954, 0.26130258, 0.27577711])])
        def f(imgs):
            with torch.no_grad(): return fc(model.encode_image(torch.stack([tr(i) for i in imgs]).to(device)).float()).float().cpu().numpy().reshape(-1)
        return f
    for name, mk in [('NPR', npr), ('UnivFD', univfd)]:
        try: dets[name] = mk(); log('loaded', name)
        except Exception as e: log('LOAD FAILED', name, repr(e)[:300])
    # ForgeLens (pinned module from the RefundProof archive)
    try:
        sys.path.insert(0, str(WORK)); import fl_module as FM
        FM.DEADLINE = time.monotonic() + 10 ** 9; FM.CACHE = WORK / 'fl_cache'; FM.CACHE.mkdir(exist_ok=True)
        repo = FM.official_source()
        for n, s in FM.MODELS.items():
            path = FM.download_file(s['id'], FM.CACHE / (n + '.pth'), s['bytes'], s['sha256'])
            m = FM.load_detector(path, s, repo, device)
            def f(imgs, m=m):
                out = []
                for im in imgs:
                    v = FM.image_views(im, True); z = FM.infer_views(m, [v[0], v[-1]], device); out.append(z)
                return np.array(out)  # columns: global, native
            dets[n] = f; log('loaded', n)
    except Exception as e: log('LOAD FAILED ForgeLens', repr(e)[:300])
    return dets

def score(M, dets):
    path = OUT / 'scores.csv'; done = set()
    if path.exists(): done = set(zip(*pd.read_csv(path)[['file', 'cond']].values.T))
    files = sorted(set(M.file)); buf = []
    for i, f in enumerate(files):
        for cond in CONDS:
            if (f, cond) in done: continue
            try:
                img = CONDS[cond](load_rgb(f))
                rec = dict(file=f, cond=cond)
                for n, d in dets.items():
                    z = d([img]); z = np.asarray(z)
                    if z.ndim == 2: rec[n + '_native'] = float(z[0, 1]); rec[n + '_global'] = float(z[0, 0])
                    else: rec[n] = float(z[0])
            except Exception as e: rec = dict(file=f, cond=cond, error=repr(e)[:150])
            buf.append(rec)
        if len(buf) >= 100 or i == len(files) - 1:
            B_ = pd.DataFrame(buf)
            if path.exists(): B_ = B_.reindex(columns=list(pd.read_csv(path, nrows=0).columns))
            B_.to_csv(path, mode='a', header=not path.exists(), index=False); buf = []
            log('scored', i + 1, '/', len(files))
    return pd.read_csv(path)

def analyse(M, S):
    from sklearn.metrics import roc_auc_score
    SEED, NB = 2026, 1000
    cols = [c for c in S.columns if c not in ('file', 'cond', 'error')]
    D = M.merge(S, on='file'); res = []
    for (sub, cmp), c in [(x, c) for x in [(s_, k) for s_ in sorted(D.subset.unique()) for k in ('matched', 'format', 'resize', 'matched_q75', 'matched_q95')] for c in cols]:
        q = D[D.subset == sub]
        if True:
            w = q.pivot_table(index=['file', 'kind', 'group'], columns='cond', values=c).reset_index()
            if 'original' not in w or cmp not in w: continue
            w = w.dropna(subset=['original', cmp])
            if w.kind.nunique() < 2: continue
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
    R = pd.DataFrame(res); R.to_csv(OUT / 'results_s4c.csv', index=False); log(R.round(3).to_string()); return R

def main():
    import torch
    M = build_data()
    dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu'); log('device', dev)
    dets = detectors(dev); log('detectors', list(dets))
    S = score(M, dets); log('errors', int(S['error'].notna().sum()) if 'error' in S else 0)
    analyse(M, S)

if __name__ == '__main__':
    main()
    z = ROOT / 'RefundProof_S4c_OUTPUT.zip'
    with zipfile.ZipFile(z, 'w', zipfile.ZIP_DEFLATED) as zf:
        for p in OUT.rglob('*'):
            if p.is_file(): zf.write(p, p.relative_to(ROOT).as_posix())
    log('DONE')
    try:
        from google.colab import files; files.download(str(z))
    except Exception as e: log('auto-download skipped', repr(e)[:100])
