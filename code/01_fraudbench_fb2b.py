# RefundProof - FraudBench v2 held-out validation (Kaggle, one cell)
#
# Attach as Kaggle inputs:
#   1. RefundProof_Code_Archive.zip   (as a Kaggle dataset; Kaggle extracts it)
#   2. RefundProof_Data_Archive.zip   (as a Kaggle dataset; needed for the S2 sanity check)
#   3. Optional: the ForgeLens checkpoints (GenImage.pth / training_setting_1.pth); otherwise
#      they are downloaded from the authors' Google Drive links, as in the original study.
#   4. To resume: this run's own output ZIP from a previous session.
# Settings: GPU T4, Internet ON. FraudBench is public; an HF_TOKEN secret is optional.
#
# Stage A (CPU, a few minutes): inventory of the current FraudBench revision via the Hub API,
#   compared byte-for-byte (LFS SHA-256) with the 5,590 images used in the submitted paper.
#   If the folder structure is not as expected, the run stops after Stage A. Send the ZIP.
# Stage B (GPU): frozen ForgeLens logits (same 11 views as the paper) for
#   B1 sanity check: 24 previously scored images must reproduce saved probabilities
#   B2 original images not scored before (new generators, new real-damaged photos, changed files)
#   B3 benign edits on every real-damaged photo (no synthesis; ordinary photo adjustments)
#   B4 transmission conditions on all real-damaged photos plus 100 fakes per generator
# No model fitting happens here. Metrics are computed afterwards from the saved logits.

RUN_NAME = "RefundProof_FB2b"
SESSION_HOURS = 11.5
BATCH_SIZE = 8
FAKES_PER_GENERATOR_FOR_CONDITIONS = 100
SEED = 2026

import os, sys, io, json, time, shutil, zipfile, hashlib, importlib.util, subprocess, traceback, gc
from pathlib import Path
from datetime import datetime, timezone
os.environ['HF_HUB_DISABLE_XET'] = '1'
os.environ['HF_HUB_DOWNLOAD_TIMEOUT'] = '120'
os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'
subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', '--disable-pip-version-check',
                'ftfy==6.3.1', 'setuptools==80.9.0', 'huggingface_hub==0.36.0', 'PyYAML>=6.0.2'], check=True)
import numpy as np, pandas as pd, torch, joblib
from PIL import Image, ImageEnhance, ImageFilter, ImageOps
from huggingface_hub import HfApi, snapshot_download

INPUTS = Path('/kaggle/input'); ROOT = Path('/kaggle/working') / RUN_NAME; OUT = ROOT / 'results'
CACHE = Path('/tmp/rp_fb2'); ZIP_NAME = RUN_NAME + '_OUTPUT.zip'
REPO = 'TristanYan/FraudBench'
for p in (OUT, CACHE): p.mkdir(parents=True, exist_ok=True)
DEADLINE = time.monotonic() + SESSION_HOURS * 3600 - 600

def log(msg):
    line = datetime.now(timezone.utc).strftime('%H:%M:%S UTC ') + str(msg); print(line, flush=True)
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
    (OUT / 'status.json').write_text(json.dumps({'status': status, 'utc': datetime.now(timezone.utc).isoformat()}, indent=2))
    tmp = ROOT / (ZIP_NAME + '.tmp')
    with zipfile.ZipFile(tmp, 'w', zipfile.ZIP_DEFLATED, compresslevel=1) as z:
        for p in sorted(OUT.rglob('*')):
            if p.is_file(): z.write(p, RUN_NAME + '/' + p.relative_to(OUT).as_posix())
    tmp.replace(ROOT / ZIP_NAME); log('Saved ' + ZIP_NAME + ' (' + status + ')')
def time_left(): return time.monotonic() < DEADLINE

# ---------- resume ----------
prev = [p for p in find(ZIP_NAME)]
if prev and not (OUT / 'inventory.csv').exists():
    with zipfile.ZipFile(prev[0]) as z:
        for e in z.infolist():
            if e.filename.startswith(RUN_NAME + '/') and not e.is_dir():
                t = (OUT / e.filename[len(RUN_NAME) + 1:]).resolve()
                assert t.is_relative_to(OUT.resolve())
                t.parent.mkdir(parents=True, exist_ok=True)
                with z.open(e) as s, t.open('wb') as d: shutil.copyfileobj(s, d)
    log('Resumed from ' + str(prev[0]))

try:
    token = None
    try:
        from kaggle_secrets import UserSecretsClient
        token = UserSecretsClient().get_secret('HF_TOKEN').strip() or None
    except Exception: pass
    log('HF token present: ' + str(token is not None))

    # ================= Stage A: inventory =================
    api = HfApi()
    if not (OUT / 'inventory.csv').exists():
        log('Stage A: listing FraudBench files at the current revision')
        info = api.dataset_info(REPO, token=token)
        commits = [{'commit': c.commit_id, 'date': str(c.created_at), 'title': c.title} for c in api.list_repo_commits(REPO, repo_type='dataset', token=token)]
        rows = []
        for f in api.list_repo_tree(REPO, repo_type='dataset', recursive=True, expand=True, revision=info.sha, token=token):
            if not hasattr(f, 'size') or f.path.endswith('/'): continue
            lfs = getattr(f, 'lfs', None)
            rows.append({'path': f.path, 'bytes': f.size, 'lfs_sha256': (lfs.sha256 if lfs else None)})
        inv = pd.DataFrame(rows)
        parts = inv.path.str.split('/')
        inv['category'] = parts.str[0]; inv['folder'] = parts.str[1]
        inv['generator'] = np.where(inv.folder == 'DeepFake', parts.str[2], inv.folder)
        inv['review'] = np.where(inv.folder == 'DeepFake', parts.str[3], parts.str[2])
        inv['is_image'] = inv.path.str.lower().str.endswith(('.jpg', '.jpeg', '.png', '.webp'))
        inv.to_csv(OUT / 'inventory.csv', index=False)
        (OUT / 'revision.json').write_text(json.dumps({'sha': info.sha, 'last_modified': str(info.last_modified), 'commits': commits}, indent=2))
        old = pd.read_csv(find('S2_External_Manifest.csv')[0])
        m = old.merge(inv[['path', 'lfs_sha256']], left_on='hf_relative', right_on='path', how='left')
        m['status'] = np.where(m.path.isna(), 'missing_now', np.where(m.lfs_sha256 == m.raw_sha256, 'same_bytes', 'bytes_changed'))
        m[['image_id', 'hf_relative', 'generator', 'label', 'status']].to_csv(OUT / 'frozen_5590_status.csv', index=False)
        im = inv[inv.is_image]
        summary = {'revision': info.sha, 'files': len(inv), 'images': len(im),
                   'images_by_folder': im.folder.value_counts().to_dict(),
                   'fakes_by_generator': im[im.folder == 'DeepFake'].generator.value_counts().to_dict(),
                   'categories': int(im.category.nunique()),
                   'non_image_files': inv[~inv.is_image].path.head(50).tolist(),
                   'frozen_5590_status': m.status.value_counts().to_dict()}
        (OUT / 'inventory_summary.json').write_text(json.dumps(summary, indent=2))
        log(json.dumps(summary, indent=1)); pack('stage_A_inventory_complete')
    inv = pd.read_csv(OUT / 'inventory.csv'); im = inv[inv.is_image].copy()
    folders = set(im.folder)
    if not {'DeepFake', 'Negative'} <= folders:
        log('STOP: unexpected FraudBench folders ' + str(sorted(folders)) + '. Send the output ZIP; the pipeline must be adapted.')
        pack('stopped_unexpected_structure'); raise SystemExit
    revision = json.loads((OUT / 'revision.json').read_text())['sha']

    # ---------- evaluation set ----------
    ev = im[im.folder.isin(['DeepFake', 'Negative', 'Positive'])].copy()
    ev['label'] = (ev.folder == 'DeepFake').astype(int)
    ev['kind'] = ev.folder.map({'DeepFake': 'fake_damage', 'Negative': 'real_damage', 'Positive': 'real_undamaged'})
    ev['group'] = ev.category + '/' + ev.review                       # a source photo and its fakes share a group
    ev.loc[ev.folder == 'Negative', 'group'] = ev.category + '/Negative/' + ev.review
    ev['image_id'] = ev.path.map(lambda s: hashlib.sha256(s.encode()).hexdigest()[:24])
    st = pd.read_csv(OUT / 'frozen_5590_status.csv').set_index('hf_relative').status
    ev['frozen_status'] = ev.path.map(st).fillna('new_in_v2')
    old_gens = set(pd.read_csv(OUT / 'frozen_5590_status.csv').generator) - {'real'}
    ev['generator_seen_before'] = ev.generator.isin(old_gens)
    rng = np.random.default_rng(SEED)
    pick = []
    for g, part in ev[ev.label == 1].groupby('generator'):
        pick += rng.choice(part.path.to_numpy(), min(FAKES_PER_GENERATOR_FOR_CONDITIONS, len(part)), replace=False).tolist()
    ev['condition_subset'] = (ev.label == 0) | ev.path.isin(pick)
    if not (OUT / 'metadata_done.txt').exists():
        try:   # optional; never stops the run
            snapshot_download(REPO, repo_type='dataset', revision=revision, allow_patterns=['*.json'], local_dir=str(OUT / 'metadata'), token=token, max_workers=2)
            shutil.rmtree(OUT / 'metadata' / '.cache', ignore_errors=True); (OUT / 'metadata_done.txt').write_text('ok')
        except Exception as e: log('metadata skipped: ' + str(e)[:200])
    ev.drop(columns=['is_image']).to_csv(OUT / 'evaluation_set.csv', index=False)

    # ---------- detector code from the archive ----------
    script = find('Reproduce_ForgeLens_comparison.py')[0]
    spec = importlib.util.spec_from_file_location('rp', script); M = importlib.util.module_from_spec(spec); spec.loader.exec_module(M)
    M.OUT = OUT; M.CACHE = CACHE; M.DEADLINE = DEADLINE; M.BATCH_SIZE = BATCH_SIZE
    heads_root = script.parent / 'fitted_heads'
    assert torch.cuda.is_available(), 'Enable a T4 GPU'
    torch.backends.cudnn.benchmark = False; torch.backends.cudnn.deterministic = True; torch.use_deterministic_algorithms(True)
    torch.backends.cuda.enable_flash_sdp(False); torch.backends.cuda.enable_mem_efficient_sdp(False); torch.backends.cuda.enable_math_sdp(True)
    device = torch.device('cuda')

    # ---------- conditions ----------
    def jpeg(img, q):
        b = io.BytesIO(); img.save(b, 'JPEG', quality=q); b.seek(0); return Image.open(b).convert('RGB')
    def longest(img, n):
        w, h = img.size; s = n / max(w, h)
        return img if s >= 1 else img.resize((round(w * s), round(h * s)), Image.Resampling.LANCZOS)
    def crop90(img):
        w, h = img.size; dx, dy = round(w * .05), round(h * .05); return img.crop((dx, dy, w - dx, h - dy))
    BENIGN = {   # applied to real-damaged photos only; saved as JPEG q95 like a phone export
        'brightness_120': lambda i: jpeg(ImageEnhance.Brightness(i).enhance(1.2), 95),
        'contrast_125':   lambda i: jpeg(ImageEnhance.Contrast(i).enhance(1.25), 95),
        'saturation_130': lambda i: jpeg(ImageEnhance.Color(i).enhance(1.3), 95),
        'sharpen':        lambda i: jpeg(i.filter(ImageFilter.UnsharpMask(2, 80, 2)), 95),
        'autocontrast':   lambda i: jpeg(ImageOps.autocontrast(i, cutoff=1), 95),
        'crop_90':        lambda i: jpeg(crop90(i), 95)}
    TRANSMIT = { # applied to the condition subset (all real-damaged + sampled fakes)
        'msg_1600_q85':   lambda i: jpeg(longest(i, 1600), 85),
        'msg_1280_q70':   lambda i: jpeg(longest(i, 1280), 70),
        'double_q75_q60': lambda i: jpeg(jpeg(longest(i, 1600), 75), 60)}
    LETTERBOX_JPEG = [95, 75, 50]  # identical to the paper's compression test

    # ---------- feature store ----------
    FEAT = OUT / 'features'; FEAT.mkdir(exist_ok=True)
    def store(model, cond): return FEAT / f'{model}__{cond}.csv'
    def done_ids(model, cond):
        p = store(model, cond); return set(pd.read_csv(p).image_id) if p.exists() else set()
    def append(model, cond, recs):
        p = store(model, cond); pd.DataFrame(recs).to_csv(p, mode='a', header=not p.exists(), index=False, float_format='%.17g')
    def views_for(img, cond):
        if cond.startswith('letterbox_q'): return M.image_views(img, True, int(cond[11:]))
        if cond in BENIGN: img = BENIGN[cond](img)
        elif cond in TRANSMIT: img = TRANSMIT[cond](img)
        return M.image_views(img, True, None)
    def record(iid, v):
        return {'image_id': iid, 'global_logit': v[0], **{f'patch_{k}': v[k + 1] for k in range(9)},
                'official_canonical_logit': v[5], 'official_native_logit': v[-1]}

    # job list in priority order: (condition, frame selector)
    jobs = [('original', ev)]
    jobs += [(c, ev[ev.kind == 'real_damage']) for c in BENIGN]
    jobs += [(c, ev[ev.condition_subset]) for c in list(TRANSMIT) + [f'letterbox_q{q}' for q in LETTERBOX_JPEG]]
    plan = pd.DataFrame([{'condition': c, 'images': len(f)} for c, f in jobs]); plan.to_csv(OUT / 'plan.csv', index=False); log('\n' + plan.to_string())

    def fetch(paths):
        folder = CACHE / 'fb'
        for attempt in range(10):
            try:
                snapshot_download(REPO, repo_type='dataset', revision=revision, allow_patterns=list(paths),
                                  local_dir=str(folder), token=token, max_workers=2 if token is None else 4); return folder
            except Exception as e:
                if attempt == 9: raise
                log('download retry: ' + str(e)[:200]); time.sleep(60 * (attempt + 1))

    models = {}
    def model(name):
        if name not in models:
            s = M.MODELS[name]; repo = M.official_source()
            att = M.input_files(name + '.pth') + M.input_files('GenImage.pth' if s['wsgm'] == 4 else 'training_setting_1.pth')
            path = att[0] if att else M.download_file(s['id'], CACHE / (name + '.pth'), s['bytes'], s['sha256'])
            assert M.sha(path) == s['sha256']
            models[name] = M.load_detector(path, s, repo, device)
        return models[name]

    # ---- B1 sanity check: re-score 24 frozen images, compare with the paper's saved probabilities ----
    if not (OUT / 'sanity_check.csv').exists():
        s2 = pd.read_csv(find('S2_External_Manifest.csv')[0])
        sample = s2[s2.hf_relative.isin(ev.loc[ev.frozen_status == 'same_bytes', 'path'])].groupby('label').sample(12, random_state=SEED)
        folder = fetch(sample.hf_relative); rows = []
        for name in M.MODELS:
            mdl = model(name)
            heads = sorted((heads_root / f'{name}_GlobalPatchFusion').glob('*/head.joblib'))
            assert len(heads) == 9
            for r in sample.itertuples():
                v = M.infer_views(mdl, views_for(M.rgb(folder / r.hf_relative), 'original'), device)
                f = pd.DataFrame([record(r.image_id, v)])
                p = np.mean([M.probability(*joblib.load(h), M.design(f, 'GlobalPatchFusion'))[0] for h in heads])
                rows.append({'model': name, 'image_id': r.image_id, 'saved': getattr(r, f'probability_{name}_GlobalPatchFusion'), 'rescored': p})
        sc = pd.DataFrame(rows); sc['abs_diff'] = (sc.saved - sc.rescored).abs(); sc.to_csv(OUT / 'sanity_check.csv', index=False)
        log('Sanity check max |diff| = %.5f' % sc.abs_diff.max())
        if sc.abs_diff.max() > 0.01:
            pack('stopped_sanity_check_failed'); raise SystemExit('Re-scored probabilities differ from the paper; send the ZIP.')
        pack('sanity_check_passed')

    # ---- B2-B4 ----
    for cond, frame in jobs:
        todo = {n: frame[~frame.image_id.isin(done_ids(n, cond))] for n in M.MODELS}
        need = pd.concat(todo.values()).drop_duplicates('image_id')
        if need.empty: continue
        for cat, part in need.groupby('category'):
            if not time_left(): raise M.BudgetStop('session limit')
            folder = fetch(part.path)
            for name in M.MODELS:
                mdl = model(name); recs = []
                for r in part[part.image_id.isin(todo[name].image_id)].itertuples():
                    if not time_left(): break
                    recs.append(record(r.image_id, M.infer_views(mdl, views_for(M.rgb(folder / r.path), cond), device)))
                    if len(recs) == 50: append(name, cond, recs); recs = []
                if recs: append(name, cond, recs)
            shutil.rmtree(folder, ignore_errors=True)
            log(f'{cond}: {cat} done ({len(done_ids(list(M.MODELS)[0], cond))}/{len(frame)})')
            pack('partial_' + cond)
        torch.cuda.empty_cache(); gc.collect()
    pack('complete')
except SystemExit as e:
    log(str(e))
except Exception as e:
    (OUT / 'failure.txt').write_text(traceback.format_exc()); log(traceback.format_exc())
    pack('partial_time_limit' if type(e).__name__ == 'BudgetStop' else 'failed')
finally:
    print('OUTPUT ZIP:', ROOT / ZIP_NAME)
    print('If not complete: save version, add this output ZIP as an input, rerun the same cell.')
