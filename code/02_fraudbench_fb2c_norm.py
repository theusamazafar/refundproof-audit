# RefundProof FB2c - format-controlled audit (Kaggle, one cell)
# Inputs: Refundproof dataset (code archive); HF_TOKEN secret; GPU T4; Internet on.
# Stage P: per-image file properties (size, pixels, JPEG quality estimate, subsampling, EXIF).
# Stage N: NORM condition for every image: resize longest side to exactly 1024 px (Lanczos),
#          save JPEG q90 4:2:0 without metadata. Removes format, size and resolution differences.
# Stage F: frozen ForgeLens logits (both checkpoints) on NORM, all 7,928 images.
# Stage T: TruFor (GRIP-UNINA, pinned commit) integrity score and map statistics on NORM and
#          on the original files (original skipped above 4.2 MP to avoid GPU memory failure; logged).
# Resumable: attach this run's output ZIP and rerun.
RUN_NAME = "RefundProof_FB2c"; SESSION_HOURS = 11.5; BATCH_SIZE = 8; NORM_SIDE = 1024; NORM_Q = 90
TRUFOR_COMMIT = 'ae54475df6f41a491d7615100feb19263dec13f7'
TRUFOR_WEIGHTS = 'https://www.grip.unina.it/download/prog/TruFor/TruFor_weights.zip'
TRUFOR_MD5 = '7bee48f3476c75616c3c5721ab256ff8'; MAX_ORIG_PIXELS = 4.2e6

import os, sys, io, json, time, shutil, zipfile, hashlib, importlib.util, subprocess, traceback, gc, urllib.request
from pathlib import Path
from datetime import datetime, timezone
os.environ['HF_HUB_DISABLE_XET'] = '1'; os.environ['HF_HUB_DOWNLOAD_TIMEOUT'] = '120'; os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'
subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', '--disable-pip-version-check',
                'ftfy==6.3.1', 'setuptools==80.9.0', 'huggingface_hub==0.36.0', 'PyYAML>=6.0.2', 'yacs>=0.1.8'], check=True)
import numpy as np, pandas as pd, torch
from PIL import Image, ImageOps, JpegImagePlugin
from huggingface_hub import HfApi, snapshot_download

INPUTS = Path('/kaggle/input'); ROOT = Path('/kaggle/working') / RUN_NAME; OUT = ROOT / 'results'
CACHE = Path('/tmp/rp_fb2c'); ZIP_NAME = RUN_NAME + '_OUTPUT.zip'; REPO = 'TristanYan/FraudBench'
for p in (OUT, CACHE): p.mkdir(parents=True, exist_ok=True)
DEADLINE = time.monotonic() + SESSION_HOURS * 3600 - 600
def log(m):
    line = datetime.now(timezone.utc).strftime('%H:%M:%S UTC ') + str(m); print(line, flush=True)
    with (OUT / 'run.log').open('a') as f: f.write(line + '\n')
def find(name):
    hits, seen = [], set()
    for d, sub, files in os.walk(INPUTS, followlinks=True):
        r = Path(d).resolve()
        if r in seen: sub[:] = []; continue
        seen.add(r)
        if name in files: hits.append(Path(d) / name)
    return hits
def pack(status):
    (OUT / 'status.json').write_text(json.dumps({'status': status, 'utc': datetime.now(timezone.utc).isoformat()}))
    tmp = ROOT / (ZIP_NAME + '.tmp')
    with zipfile.ZipFile(tmp, 'w', zipfile.ZIP_DEFLATED, compresslevel=1) as z:
        for p in sorted(OUT.rglob('*')):
            if p.is_file(): z.write(p, RUN_NAME + '/' + p.relative_to(OUT).as_posix())
    tmp.replace(ROOT / ZIP_NAME); log('Saved ' + ZIP_NAME + ' (' + status + ')')
def time_left(): return time.monotonic() < DEADLINE
prev = find(ZIP_NAME)
if prev and not (OUT / 'evaluation_set.csv').exists():
    with zipfile.ZipFile(prev[0]) as z:
        for e in z.infolist():
            if e.filename.startswith(RUN_NAME + '/') and not e.is_dir():
                t = (OUT / e.filename[len(RUN_NAME) + 1:]).resolve(); assert t.is_relative_to(OUT.resolve())
                t.parent.mkdir(parents=True, exist_ok=True)
                with z.open(e) as s, t.open('wb') as d: shutil.copyfileobj(s, d)
    log('Resumed from ' + str(prev[0]))

def jpeg_quality(img):
    # libjpeg-style estimate from the luminance table (IJG scaling); None for non-JPEG
    q = getattr(img, 'quantization', None)
    if not q: return None
    std = np.array([16,11,10,16,24,40,51,61,12,12,14,19,26,58,60,55,14,13,16,24,40,57,69,56,14,17,22,29,51,87,80,62,
                    18,22,37,56,68,109,103,77,24,35,55,64,81,104,113,92,49,64,78,87,103,121,120,101,72,92,95,98,112,100,103,99], float)
    t = np.array(q[0], float); s = np.mean(t / std) * 100
    return float(np.clip((200 - s) / 2, 0, 100) if s <= 100 else 5000 / s) if s > 0 else 100.0
def props(path):
    with Image.open(path) as im:
        d = {'format': im.format, 'width': im.size[0], 'height': im.size[1], 'mode': im.mode,
             'exif': bool(im.info.get('exif')), 'icc': bool(im.info.get('icc_profile')), 'jpeg_q_est': jpeg_quality(im)}
        try: d['subsampling'] = JpegImagePlugin.get_sampling(im) if im.format == 'JPEG' else None
        except Exception: d['subsampling'] = None
    d['bytes'] = Path(path).stat().st_size; return d
def norm(img):
    w, h = img.size; s = NORM_SIDE / max(w, h)
    img = img.resize((max(1, round(w * s)), max(1, round(h * s))), Image.Resampling.LANCZOS)
    b = io.BytesIO(); img.save(b, 'JPEG', quality=NORM_Q, subsampling=2); b.seek(0); return Image.open(b).convert('RGB')

try:
    token = None
    try:
        from kaggle_secrets import UserSecretsClient
        token = UserSecretsClient().get_secret('HF_TOKEN').strip() or None
    except Exception: pass
    log('HF token present: ' + str(token is not None))
    api = HfApi()
    if not (OUT / 'evaluation_set.csv').exists():
        rev = api.dataset_info(REPO, token=token).sha
        paths = [f.path for f in api.list_repo_tree(REPO, repo_type='dataset', recursive=True, revision=rev, token=token)
                 if f.path.lower().endswith(('.jpg', '.jpeg', '.png', '.webp'))]
        ev = pd.DataFrame({'path': paths}); pt = ev.path.str.split('/')
        ev['category'] = pt.str[0]; ev['folder'] = pt.str[1]
        ev = ev[ev.folder.isin(['DeepFake', 'Negative', 'Positive'])].copy(); pt = ev.path.str.split('/')
        ev['generator'] = np.where(ev.folder == 'DeepFake', pt.str[2], ev.folder)
        ev['review'] = np.where(ev.folder == 'DeepFake', pt.str[3], pt.str[2])
        ev['kind'] = ev.folder.map({'DeepFake': 'fake_damage', 'Negative': 'real_damage', 'Positive': 'real_undamaged'})
        ev['group'] = ev.category + '/' + ev.review
        ev.loc[ev.folder == 'Negative', 'group'] = ev.category + '/Negative/' + ev.review
        ev['image_id'] = ev.path.map(lambda s: hashlib.sha256(s.encode()).hexdigest()[:24])
        ev['revision'] = rev; ev.to_csv(OUT / 'evaluation_set.csv', index=False)
        log(f'{len(ev)} images at revision {rev}')
    ev = pd.read_csv(OUT / 'evaluation_set.csv'); rev = ev.revision.iloc[0]
    assert len(ev) == 7928, len(ev)

    script = find('Reproduce_ForgeLens_comparison.py')[0]
    spec = importlib.util.spec_from_file_location('rp', script); M = importlib.util.module_from_spec(spec); spec.loader.exec_module(M)
    M.OUT = OUT; M.CACHE = CACHE; M.DEADLINE = DEADLINE; M.BATCH_SIZE = BATCH_SIZE
    assert torch.cuda.is_available(), 'Enable GPU'
    device = torch.device('cuda')

    # TruFor
    def trufor_model():
        d = CACHE / 'TruFor'
        if not (d / 'weights' / 'trufor.pth.tar').exists():
            zp = CACHE / 'trufor_src.zip'
            with urllib.request.urlopen(f'https://codeload.github.com/grip-unina/TruFor/zip/{TRUFOR_COMMIT}', timeout=120) as r, zp.open('wb') as f: shutil.copyfileobj(r, f)
            with zipfile.ZipFile(zp) as z: z.extractall(CACHE / 'trufor_repo')
            shutil.copytree(CACHE / 'trufor_repo' / f'TruFor-{TRUFOR_COMMIT}' / 'test_docker' / 'src', d, dirs_exist_ok=True)
            wz = CACHE / 'w.zip'
            with urllib.request.urlopen(TRUFOR_WEIGHTS, timeout=300) as r, wz.open('wb') as f: shutil.copyfileobj(r, f)
            assert hashlib.md5(wz.read_bytes()).hexdigest() == TRUFOR_MD5, 'TruFor weights MD5 mismatch'
            with zipfile.ZipFile(wz) as z: z.extractall(d)
        sys.path.insert(0, str(d))
        from config import _C as cfg
        cfg.defrost(); cfg.merge_from_file(str(d / 'trufor.yaml')); cfg.freeze()
        from models.cmx.builder_np_conf import myEncoderDecoder
        w = list(d.rglob('trufor.pth.tar'))[0]
        m = myEncoderDecoder(cfg=cfg); m.load_state_dict(torch.load(str(w), map_location='cpu', weights_only=False)['state_dict'])
        return m.to(device).eval()
    def trufor_run(m, img):
        x = torch.tensor(np.array(img).transpose(2, 0, 1), dtype=torch.float)[None] / 256.0
        with torch.no_grad():
            pred, conf, det, _ = m(x.to(device))
        mp = torch.softmax(pred[0], 0)[1]; cf = torch.sigmoid(conf[0, 0])
        return {'tf_score': float(torch.sigmoid(det).item()), 'tf_map_mean': float(mp.mean()), 'tf_map_p99': float(torch.quantile(mp.flatten()[::7], .99)),
                'tf_frac_05': float((mp > .5).float().mean()), 'tf_conf_mean': float(cf.mean())}

    FEAT = OUT / 'features'; FEAT.mkdir(exist_ok=True)
    def done(name):
        p = FEAT / f'{name}.csv'; return set(pd.read_csv(p).image_id) if p.exists() else set()
    COLS = {'props': ['image_id', 'format', 'width', 'height', 'mode', 'exif', 'icc', 'jpeg_q_est', 'subsampling', 'bytes'],
            'FL': ['image_id', 'global_logit'] + [f'patch_{k}' for k in range(9)] + ['official_canonical_logit', 'official_native_logit'],
            'TF': ['image_id', 'tf_score', 'tf_map_mean', 'tf_map_p99', 'tf_frac_05', 'tf_conf_mean', 'skipped']}
    def append(name, recs):
        p = FEAT / f'{name}.csv'; cols = COLS['FL' if name.startswith('FL') else 'TF' if name.startswith('TF') else 'props']
        pd.DataFrame(recs).reindex(columns=cols).to_csv(p, mode='a', header=not p.exists(), index=False, float_format='%.10g')
    def record(iid, v):
        return {'image_id': iid, 'global_logit': v[0], **{f'patch_{k}': v[k + 1] for k in range(9)},
                'official_canonical_logit': v[5], 'official_native_logit': v[-1]}
    def fetch(paths):
        folder = CACHE / 'fb'
        for a in range(10):
            try:
                snapshot_download(REPO, repo_type='dataset', revision=rev, allow_patterns=list(paths), local_dir=str(folder), token=token, max_workers=4); return folder
            except Exception as e:
                if a == 9: raise
                log('download retry: ' + str(e)[:200]); time.sleep(60 * (a + 1))

    models, tf = {}, None
    def fl(name):
        if name not in models:
            s = M.MODELS[name]; repo = M.official_source()
            path = M.download_file(s['id'], CACHE / (name + '.pth'), s['bytes'], s['sha256'])
            models[name] = M.load_detector(path, s, repo, device)
        return models[name]
    TASKS = ['props', 'FL_GenImage_norm', 'FL_ProGAN1600_norm', 'TF_norm', 'TF_original']
    # TruFor on original files: all genuine photos + 150 fakes per generator (time budget); seed fixed
    rs = np.random.default_rng(2026); keep = set(ev.loc[ev.kind != 'fake_damage', 'image_id'])
    for g, gp in ev[ev.kind == 'fake_damage'].groupby('generator'): keep |= set(rs.choice(gp.image_id.to_numpy(), 150, replace=False))
    ev['tf_orig_subset'] = ev.image_id.isin(keep); ev.to_csv(OUT / 'evaluation_set.csv', index=False)
    def scope(t, part): return part[part.tf_orig_subset] if t == 'TF_original' else part
    for cat, part in ev.groupby('category'):
        if all(scope(t, part).image_id.isin(done(t)).all() for t in TASKS): continue
        if not time_left(): raise M.BudgetStop('session limit')
        folder = fetch(part.path)
        if tf is None:
            # ForgeLens and TruFor both ship a top-level package called 'models': load ForgeLens first,
            # run it once, move its modules out of sys.modules, then load TruFor.
            probe = [Image.new('RGB', (224, 224), (100, 120, 140))]
            for n in M.MODELS: M.infer_views(fl(n), probe, device)
            for k in [k for k in sys.modules if k == 'models' or k.startswith('models.')]: sys.modules.pop(k)
            try:
                tf = trufor_model(); trufor_run(tf, Image.new('RGB', (256, 256), (90, 90, 90))); log('TruFor loaded')
            except Exception as e: tf = False; log('TruFor unavailable: ' + traceback.format_exc()[-800:])
            for n in M.MODELS: M.infer_views(fl(n), probe, device)
            log('ForgeLens still runs after TruFor load')
        for t in TASKS:
            todo = scope(t, part); todo = todo[~todo.image_id.isin(done(t))]; recs = []
            if t.startswith('TF') and tf is False: continue
            for r in todo.itertuples():
                if not time_left(): break
                fp = folder / r.path
                try:
                    if t == 'props': recs.append({'image_id': r.image_id, **props(fp)}); continue
                    img = M.rgb(fp)
                    if t.startswith('FL_'):
                        name = 'ForgeLens_' + t.split('_')[1]
                        recs.append(record(r.image_id, M.infer_views(fl(name), M.image_views(norm(img), True, None), device)))
                    elif t == 'TF_norm': recs.append({'image_id': r.image_id, **trufor_run(tf, norm(img))})
                    elif t == 'TF_original':
                        if img.size[0] * img.size[1] > MAX_ORIG_PIXELS: recs.append({'image_id': r.image_id, 'skipped': 'too_large'}); continue
                        recs.append({'image_id': r.image_id, **trufor_run(tf, img)})
                except torch.cuda.OutOfMemoryError:
                    torch.cuda.empty_cache(); recs.append({'image_id': r.image_id, 'skipped': 'oom'})
                if len(recs) >= 50: append(t, recs); recs = []
            if recs: append(t, recs)
        shutil.rmtree(folder, ignore_errors=True); torch.cuda.empty_cache(); gc.collect()
        log(f'{cat} done ({len(done("props"))}/7928)'); pack('partial')
    pack('complete')
except Exception as e:
    (OUT / 'failure.txt').write_text(traceback.format_exc()); log(traceback.format_exc()[-2000:])
    pack('partial_time_limit' if type(e).__name__ == 'BudgetStop' else 'failed')
finally:
    print('OUTPUT ZIP:', ROOT / ZIP_NAME)
