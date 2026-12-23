# RefundProof S10 (Addendum M). Colab T4 GPU. Resumable: rerun the same cell after a disconnect.
# Part A: TGIF detector subsets redrawn by hash across all object categories (600 SDXL-fr, 600 SD2-sp, all 343 size-matched
#         authentic images per subset); five detectors (seven scores) under six conditions; file properties on original and matched files.
# Part B: UnivFD, NPR and B-Free on all FraudBench images: original, normalized (1,024 px, q90) and history matched (fakes 1,600 px q75, then normalized).
import os, io, re, sys, json, time, hashlib, zipfile, tarfile, subprocess, urllib.parse, urllib.request, shutil, platform
from pathlib import Path
ROOT = Path(os.environ.get('RP_OUT', '/content')); OUT = Path(os.environ.get('RP_SAVE', str(ROOT / 'RefundProof_S10'))); OUT.mkdir(parents=True, exist_ok=True)
DATA = ROOT / 's10_data'; DATA.mkdir(exist_ok=True); WORK = ROOT / 's10_work'; WORK.mkdir(exist_ok=True)
PARTS = os.environ.get('RP_PARTS', 'A,B').split(',')
subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', 'ftfy', 'regex', 'timm', 'yacs',
                'git+https://github.com/openai/CLIP.git@d05afc436d78f1c48dc0dbf8e5980a9d471f35f6'], check=True)
import numpy as np, pandas as pd, torch
from PIL import Image, ImageOps
LOGF = open(OUT / 'log.txt', 'a')
def log(*a):
    s = time.strftime('%H:%M:%S ') + ' '.join(map(str, a)); print(s, flush=True); LOGF.write(s + '\n'); LOGF.flush()
import PIL, torchvision
log('versions', json.dumps(dict(python=platform.python_version(), torch=torch.__version__, cuda=torch.version.cuda, cudnn=torch.backends.cudnn.version(),
    torchvision=torchvision.__version__, pillow=PIL.__version__, numpy=np.__version__, gpu=torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'cpu')))
dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
def sha256f(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for c in iter(lambda: f.read(1 << 20), b''): h.update(c)
    return h.hexdigest()
def git_at(url, commit, dst):
    if not dst.exists():
        subprocess.run(['git', 'clone', '-q', url, str(dst)], check=True)
        subprocess.run(['git', '-C', str(dst), 'checkout', '-q', commit], check=True)
    head = subprocess.run(['git', '-C', str(dst), 'rev-parse', 'HEAD'], capture_output=True, text=True).stdout.strip()
    assert head == commit, (url, head); return dst
def pack(name):
    z = ROOT / name
    with zipfile.ZipFile(z, 'w', zipfile.ZIP_DEFLATED) as zf:
        for p in OUT.rglob('*'):
            if p.is_file(): zf.write(p, 'RefundProof_S10/' + p.relative_to(OUT).as_posix())
    return z

# ---------------- transforms ----------------
def load_rgb_bytes(b):
    with Image.open(io.BytesIO(b)) as im: return ImageOps.exif_transpose(im).convert('RGB')
def jpeg(img, q):
    b = io.BytesIO(); img.save(b, 'JPEG', quality=q, subsampling=2); return b.getvalue()
def square512(img):
    w, h = img.size; s = min(w, h); img = img.crop(((w - s) // 2, (h - s) // 2, (w - s) // 2 + s, (h - s) // 2 + s))
    return img.resize((512, 512), Image.Resampling.LANCZOS)
def longest(img, side):
    w, h = img.size; s = side / max(w, h); return img.resize((max(1, round(w * s)), max(1, round(h * s))), Image.Resampling.LANCZOS)
dec = lambda b: Image.open(io.BytesIO(b)).convert('RGB')
TG_CONDS = {'original': lambda i: i, 'matched': lambda i: dec(jpeg(square512(i), 90)), 'format': lambda i: dec(jpeg(i, 90)),
            'resize': square512, 'matched_q75': lambda i: dec(jpeg(square512(i), 75)), 'matched_q95': lambda i: dec(jpeg(square512(i), 95))}
norm = lambda i: dec(jpeg(longest(i, 1024), 90))
hist = lambda i: norm(dec(jpeg(longest(i, 1600), 75)))

# ---------------- detectors ----------------
def det_npr():
    repo = git_at('https://github.com/chuangchuangtan/NPR-DeepfakeDetection', '781ced3f7ca2cdc69ec9dd4ef27e8d0b3c07752a', WORK / 'NPR')
    assert sha256f(repo / 'NPR.pth') == '3939297e9399e0b992f87211610769d87d899de50d56da0204d6cbda2d483a53'
    sys.path.insert(0, str(repo)); from networks.resnet import resnet50; sys.path.pop(0)
    for k in [k for k in sys.modules if k == 'networks' or k.startswith('networks.')]: sys.modules.pop(k)
    m = resnet50(num_classes=1); sd = torch.load(repo / 'NPR.pth', map_location='cpu', weights_only=False)['model']
    m.load_state_dict({k[7:] if k.startswith('module.') else k: v for k, v in sd.items()}); m.eval().to(dev)
    import torchvision.transforms as T
    tr = T.Compose([T.Resize((256, 256)), T.ToTensor(), T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])])
    def f(img):
        with torch.no_grad(): return {'NPR': float(m(tr(img).unsqueeze(0).to(dev)).float().cpu().numpy().reshape(-1)[0])}
    return f
def det_univfd():
    import clip, torch.nn as nn
    w = WORK / 'fc_weights.pth'
    if not w.exists(): urllib.request.urlretrieve('https://github.com/WisconsinAIVision/UniversalFakeDetect/raw/030495aea3300a8b54c0ec37ec7fe1dd7e63c619/pretrained_weights/fc_weights.pth', w)
    assert sha256f(w) == '477100745713bcc957beb2b40859536859b6483fd6301b3b9293151b194c7847'
    model, _ = clip.load('ViT-L/14', device='cpu'); model = model.float().eval().to(dev)
    fc = nn.Linear(768, 1); fc.load_state_dict(torch.load(w, map_location='cpu')); fc.eval().to(dev)
    import torchvision.transforms as T
    tr = T.Compose([T.CenterCrop(224), T.ToTensor(), T.Normalize([0.48145466, 0.4578275, 0.40821073], [0.26862954, 0.26130258, 0.27577711])])
    def f(img):
        with torch.no_grad(): return {'UnivFD': float(fc(model.encode_image(tr(img).unsqueeze(0).to(dev)).float()).float().cpu().numpy().reshape(-1)[0])}
    return f
def det_bfree():
    import yaml
    repo = git_at('https://github.com/grip-unina/B-Free', 'c6a9f898782fb466b29af01f21960b67415afb0e', WORK / 'bfree')
    z = WORK / 'BFREE_dino2reg4.zip'
    for t in range(8):
        if z.exists() and hashlib.md5(z.read_bytes()).hexdigest() == 'f3f53fa647848b16cf81c913f148a198': break
        url = ['https://www.grip.unina.it/download/prog/B-Free/weights/BFREE_dino2reg4.zip', 'https://web.archive.org/web/20260311035529id_/https://www.grip.unina.it/download/prog/B-Free/weights/BFREE_dino2reg4.zip'][t % 2]
        try: urllib.request.urlretrieve(url, z)
        except Exception as e: log('B-Free download retry', repr(e)[:100]); time.sleep(20 * (t + 1))
    assert hashlib.md5(z.read_bytes()).hexdigest() == 'f3f53fa647848b16cf81c913f148a198'
    code = repo / 'code'
    with zipfile.ZipFile(z) as zf: zf.extractall(code / 'weights')
    cwd = os.getcwd(); sys.path.insert(0, str(code)); os.chdir(code)
    from networks import get_network, load_weights
    from utils.normalization import get_list_norm
    from torchvision.transforms import Compose
    cfg = yaml.safe_load(open(code / 'weights' / 'BFREE_dino2reg4' / 'config.yaml'))
    model = load_weights(get_network(cfg['arch']), str(code / 'weights' / 'BFREE_dino2reg4' / cfg['weights_file'])).to(dev).eval()
    tf = Compose(get_list_norm(cfg['norm_type'])); os.chdir(cwd); sys.path.remove(str(code))
    for k in [k for k in sys.modules if k in ('networks', 'utils') or k.startswith(('networks.', 'utils.'))]: sys.modules.pop(k)
    def f(img):
        with torch.no_grad():
            o = model(tf(img).unsqueeze(0).to(dev)).cpu().numpy()
        return {'BFree': float(o[0, 0]) if o.shape[1] == 1 else float(o[0, 1] - o[0, 0])}
    return f
def det_forgelens():
    p = WORK / 'fl_module.py'
    if not p.exists(): urllib.request.urlretrieve('https://raw.githubusercontent.com/theusamazafar/refundproof-audit/main/code/forgelens_module.py', p)
    sys.path.insert(0, str(WORK)); import fl_module as FM
    FM.DEADLINE = time.monotonic() + 10 ** 9; FM.CACHE = WORK / 'fl_cache'; FM.CACHE.mkdir(exist_ok=True)
    repo = FM.official_source(); fs = {}
    for n, s in FM.MODELS.items():
        path = FM.download_file(s['id'], FM.CACHE / (n + '.pth'), s['bytes'], s['sha256'])
        fs[n] = FM.load_detector(path, s, repo, dev)
    for k in [k for k in sys.modules if k == 'models' or k.startswith('models.')]: sys.modules.pop(k)
    def f(img):
        v = FM.image_views(img, True); out = {}
        for n, m in fs.items():
            z = FM.infer_views(m, [v[0], v[-1]], dev); out[n + '_global'] = float(z[0]); out[n + '_native'] = float(z[1])
        return out
    return f

def run_scores(items, conds, dets, path, key):
    done = set(map(tuple, pd.read_csv(path)[[key, 'cond']].astype(str).values)) if path.exists() else set(); buf = []
    from concurrent.futures import ThreadPoolExecutor
    todo = [(i, it) for i, it in enumerate(items) if any((str(it[0]), c) not in done for c in it[2])]
    def fetch(it):
        try: return it[1](), None
        except Exception as e: return None, e
    ex = ThreadPoolExecutor(8); CH = 32
    futs = {j: ex.submit(fetch, todo[j][1]) for j in range(min(CH, len(todo)))}
    for j, (i, (k, getb, cl)) in enumerate(todo):
        if j + CH < len(todo): futs[j + CH] = ex.submit(fetch, todo[j + CH][1])
        b, err = futs.pop(j).result()
        need = [c for c in cl if (str(k), c) not in done]
        if need:
            try:
                if err: raise err
                base = load_rgb_bytes(b)
            except Exception as e: base = None; buf += [{key: k, 'cond': c, 'error': repr(e)[:150]} for c in need]
            if base is not None:
                for c in need:
                    rec = {key: k, 'cond': c}
                    try:
                        img = conds[c](base)
                        for d in dets: rec.update(d(img))
                    except Exception as e: rec['error'] = repr(e)[:150]
                    buf.append(rec)
        if len(buf) >= 200 or (j == len(todo) - 1 and buf):
            B_ = pd.DataFrame(buf)
            if path.exists(): B_ = B_.reindex(columns=list(pd.read_csv(path, nrows=0).columns))
            B_.to_csv(path, mode='a', header=not path.exists(), index=False); buf = []; log(path.name, i + 1, '/', len(items))

# ---------------- Part A: TGIF ----------------
TG_TOKEN = 'xEeAzrY7ES9KA8o'; TG_DAV = 'https://cloud.ilabt.imec.be/public.php/webdav'
def tg_stream(path):
    import requests
    s = requests.Session(); s.auth = (TG_TOKEN, ''); s.headers['X-Requested-With'] = 'XMLHttpRequest'
    r = s.get(TG_DAV + urllib.parse.quote(path), stream=True, timeout=600); r.raise_for_status(); r.raw.decode_content = True; return r.raw
def tgif_manifest():
    man = OUT / 'manifest_tgif.csv'
    if man.exists():
        M = pd.read_csv(man, dtype={'group': str})
        if all(Path(f).exists() for f in M.file): return M
        log('manifest found but images missing; re-extracting the same hash sample')
    rows = []
    for key in ('orig', 'sdxl-fr', 'sd2-sp'):
        cand = {}
        with tarfile.open(fileobj=tg_stream(f'/{key}/{key}_testing.tar.gz'), mode='r|gz') as tf:
            for mem in tf:
                if not mem.isfile() or not mem.name.endswith('.png'): continue
                fn = mem.name.split('/')[-1]; gid = re.match(r'(\d+)_', fn)
                if not gid: continue
                cat = mem.name.split('/')[-2]
                if key == 'orig':
                    mo = re.fullmatch(r'\d+_orig(?:_(\d+))?\.png', fn)
                    if not mo or mo.group(1) not in (None, '1024'): continue
                    subset = 'TGIF-SD2sp' if mo.group(1) is None else 'TGIF-SDXL'
                    dst = DATA / f'tgif_{key}_{fn}'; dst.write_bytes(tf.extractfile(mem).read())
                    rows.append(dict(file=str(dst), subset=subset, kind='real', group='t' + gid.group(1), category=cat))
                elif '_mask_' in fn:
                    dst = DATA / f'tgif_{key}_{fn}'; dst.write_bytes(tf.extractfile(mem).read()); cand[fn] = (dst, gid.group(1), cat)
        if key != 'orig':
            keep = sorted(cand, key=lambda s: hashlib.sha256(s.encode()).hexdigest())[:600]
            for fn in set(cand) - set(keep): cand[fn][0].unlink()
            for fn in keep:
                dst, g, cat = cand[fn]
                rows.append(dict(file=str(dst), subset='TGIF-SDXL' if key == 'sdxl-fr' else 'TGIF-SD2sp', kind='fake', group='t' + g, category=cat))
        log('TGIF', key, 'candidates', len(cand))
    M = pd.DataFrame(rows); M.to_csv(man, index=False)
    log(M.groupby(['subset', 'kind']).size().to_string()); log(M[M.kind == 'fake'].groupby('subset').category.nunique().to_string()); return M
def file_props(b):
    im = Image.open(io.BytesIO(b)); fmt = im.format
    info = [k for k in im.info if k not in ('dpi', 'gamma', 'srgb', 'transparency', 'jfif', 'jfif_version', 'jfif_unit', 'jfif_density', 'progressive', 'progression', 'adobe', 'adobe_transform', 'exif', 'icc_profile')]
    if fmt == 'JPEG':
        base = np.array([16,11,10,16,24,40,51,61,12,12,14,19,26,58,60,55,14,13,16,24,40,57,69,56,14,17,22,29,51,87,80,62,18,22,37,56,68,109,103,77,24,35,55,64,81,104,113,92,49,64,78,87,103,121,120,101,72,92,95,98,112,100,103,99], float)
        t = np.array(list(im.quantization[0])[:64], float); s = 100 * np.mean(t) / np.mean(base); q = float(np.clip((200 - s) / 2 if s <= 100 else 5000 / s, 1, 100))
    else: q = 100.0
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
def part_a():
    M = tgif_manifest(); files = sorted(set(M.file))
    fp = OUT / 'features_tgif_s10.csv'
    if not fp.exists():
        rows = []
        for f in files:
            b = Path(f).read_bytes(); img = load_rgb_bytes(b)
            rows.append(dict(file=f, cond='original', **file_props(b))); rows.append(dict(file=f, cond='matched', **file_props(jpeg(square512(img), 90))))
        pd.DataFrame(rows).to_csv(fp, index=False); log('features done')
    dets = []
    for mk in (det_forgelens, det_npr, det_univfd, det_bfree):
        dets.append(mk()); log('loaded', mk.__name__)
    items = [(f, (lambda f=f: Path(f).read_bytes()), list(TG_CONDS)) for f in files]
    run_scores(items, TG_CONDS, dets, OUT / 'scores_tgif_s10.csv', 'file')
    z = pack('RefundProof_S10A_OUTPUT.zip'); log('PART A DONE', z)
    try:
        from google.colab import files as cf; cf.download(str(z))
    except Exception as e: log('download skipped', repr(e)[:100])

# ---------------- Part B: FraudBench ----------------
def part_b():
    from huggingface_hub import HfApi, hf_hub_download
    REPO, REV = 'TristanYan/FraudBench', '27d94c1a4c4b087845f8a8e916473cdd6a5c6011'
    evp = OUT / 'fraudbench_evaluation_set.csv'
    if not evp.exists():
        paths = [f.path for f in HfApi().list_repo_tree(REPO, repo_type='dataset', recursive=True, revision=REV) if f.path.lower().endswith(('.jpg', '.jpeg', '.png', '.webp'))]
        ev = pd.DataFrame({'path': paths}); pt = ev.path.str.split('/'); ev['folder'] = pt.str[1]
        ev = ev[ev.folder.isin(['DeepFake', 'Negative', 'Positive'])].copy()
        ev['kind'] = ev.folder.map({'DeepFake': 'fake_damage', 'Negative': 'real_damage', 'Positive': 'real_undamaged'})
        ev['image_id'] = ev.path.map(lambda s: hashlib.sha256(s.encode()).hexdigest()[:24]); ev.to_csv(evp, index=False)
    ev = pd.read_csv(evp); assert len(ev) == 7928, len(ev)
    dets = []
    for mk in (det_npr, det_univfd, det_bfree):
        dets.append(mk()); log('loaded', mk.__name__)
    conds = {'original': lambda i: i, 'norm': norm, 'hist': hist}
    from huggingface_hub import snapshot_download
    LOCAL = Path(os.environ.get('RP_FB_DIR', str(WORK / 'fb')))
    for t in range(5):
        try:
            snapshot_download(REPO, repo_type='dataset', revision=REV, local_dir=str(LOCAL), max_workers=16,
                              allow_patterns=['*/DeepFake/*', '*/Negative/*', '*/Positive/*']); break
        except Exception as e: log('snapshot retry', repr(e)[:120]); time.sleep(30)
    log('FraudBench local', sum(1 for p in ev.path if (LOCAL / p).exists()), '/', len(ev))
    def getb(p):
        def g(): return (LOCAL / p).read_bytes()
        return g
    items = [(r.image_id, getb(r.path), ['original', 'norm', 'hist'] if r.kind == 'fake_damage' else ['original', 'norm']) for r in ev.itertuples()]
    run_scores(items, conds, dets, OUT / 'scores_fraudbench_s10.csv', 'image_id')
    z = pack('RefundProof_S10B_OUTPUT.zip'); log('PART B DONE', z)
    try:
        from google.colab import files as cf; cf.download(str(z))
    except Exception as e: log('download skipped', repr(e)[:100])

if 'A' in PARTS: part_a()
if 'B' in PARTS: part_b()
log('ALL DONE')
