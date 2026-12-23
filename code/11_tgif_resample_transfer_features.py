# RefundProof S11 (Addendum M3): ForgeLens view logits on the redrawn TGIF subsets under FraudBench NORM, for the transfer heads.
# Run after S10 part A in the same Colab runtime (uses its manifest and ForgeLens cache).
import os, sys, io, time, zipfile, urllib.request
from pathlib import Path
import numpy as np, pandas as pd, torch
from PIL import Image
ROOT = Path(os.environ.get('RP_OUT', '/content')); OUT = Path(os.environ.get('RP_SAVE', str(ROOT / 'RefundProof_S10'))); WORK = ROOT / 's10_work'
def log(*a): print(time.strftime('%H:%M:%S'), *a, flush=True)
def norm(img):
    w, h = img.size; s = 1024 / max(w, h)
    img = img.resize((max(1, round(w * s)), max(1, round(h * s))), Image.Resampling.LANCZOS)
    b = io.BytesIO(); img.save(b, 'JPEG', quality=90, subsampling=2); b.seek(0); return Image.open(b).convert('RGB')
sys.path.insert(0, str(WORK)); import fl_module as FM
FM.DEADLINE = time.monotonic() + 10 ** 9; FM.CACHE = WORK / 'fl_cache'; FM.CACHE.mkdir(exist_ok=True)
dev = torch.device('cuda'); M = pd.read_csv(OUT / 'manifest_tgif.csv'); files = sorted(set(M.file)); repo = FM.official_source()
for n, s in FM.MODELS.items():
    path = OUT / f'FL_{n}_norm_s11.csv'; done = set(pd.read_csv(path).file) if path.exists() else set()
    m = FM.load_detector(FM.download_file(s['id'], FM.CACHE / (n + '.pth'), s['bytes'], s['sha256']), s, repo, dev); log('loaded', n); buf = []
    for i, f in enumerate(files):
        if f in done: continue
        try:
            v = FM.infer_views(m, FM.image_views(norm(FM.rgb(f)), True, None), dev)
            buf.append({'file': f, 'global_logit': v[0], **{f'patch_{k}': v[k + 1] for k in range(9)}, 'official_canonical_logit': v[5], 'official_native_logit': v[-1]})
        except Exception as e: buf.append({'file': f, 'error': repr(e)[:150]})
        if len(buf) >= 200 or i == len(files) - 1:
            pd.DataFrame(buf).to_csv(path, mode='a', header=not path.exists(), index=False); buf = []; log(n, i + 1, '/', len(files))
    del m; torch.cuda.empty_cache()
z = ROOT / 'RefundProof_S11_OUTPUT.zip'
with zipfile.ZipFile(z, 'w', zipfile.ZIP_DEFLATED) as zf:
    for p in list(OUT.glob('FL_*_s11.csv')) + [OUT / 'manifest_tgif.csv']: zf.write(p, 'RefundProof_S10/' + p.name)
log('DONE')
try:
    from google.colab import files as cf; cf.download(str(z))
except Exception as e: log("download skipped", repr(e)[:80])
