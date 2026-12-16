# RefundProof S8: B-Free on S4 images under six conditions (Addendum K). Colab T4 GPU.
import os, sys, io, time, hashlib, zipfile, subprocess, urllib.request
import os, io, re, sys, time, hashlib, zipfile, tarfile, subprocess, urllib.parse, urllib.request
from pathlib import Path
import numpy as np, pandas as pd
from PIL import Image, ImageOps
ROOT = Path(os.environ.get('RP_OUT', '/content')); RUN = 'RefundProof_S4'; S4OUT = ROOT / RUN; S4OUT.mkdir(parents=True, exist_ok=True)
DATA = ROOT / 's4_data'; DATA.mkdir(exist_ok=True); WORK = ROOT / 's4_work'; WORK.mkdir(exist_ok=True)
N_FAKE, N_SID = 600, 600
LOGF = open(S4OUT / 'log.txt', 'a')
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
    man = S4OUT / 'manifest.csv'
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

from pathlib import Path
import numpy as np, pandas as pd
from PIL import Image, ImageOps
ROOT = Path(os.environ.get('RP_OUT', '/content')); OUT = ROOT / 'RefundProof_S8'; OUT.mkdir(parents=True, exist_ok=True)
REPO = ROOT / 'bfree'; MD5 = 'f3f53fa647848b16cf81c913f148a198'
URL = 'https://web.archive.org/web/20260311035529id_/https://www.grip.unina.it/download/prog/B-Free/weights/BFREE_dino2reg4.zip'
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
if os.environ.get('RP_CONDS'): CONDS = {k: CONDS[k] for k in os.environ['RP_CONDS'].split(',')}
def load_rgb(f):
    with Image.open(f) as im: return ImageOps.exif_transpose(im).convert('RGB')
def setup():
    if not REPO.exists(): subprocess.run(['git', 'clone', '-q', '--depth', '1', 'https://github.com/grip-unina/B-Free', str(REPO)], check=True)
    z = ROOT / 'BFREE_dino2reg4.zip'
    if not z.exists():
        for t in range(5):
            try: urllib.request.urlretrieve(URL, z); break
            except Exception as e: log('download retry', repr(e)[:100]); time.sleep(20 * (t + 1))
    md5 = hashlib.md5(z.read_bytes()).hexdigest(); log('zip md5', md5, 'bytes', z.stat().st_size)
    if md5 != MD5: raise SystemExit('MD5 mismatch: weights not used (Addendum K)')
    with zipfile.ZipFile(z) as zf: zf.extractall(REPO / 'code' / 'weights')
    return REPO / 'code'
def main():
    import torch, yaml
    code = setup(); sys.path.insert(0, str(code)); os.chdir(code)
    from networks import get_network, load_weights
    from utils.normalization import get_list_norm
    from torchvision.transforms import Compose
    cfg = yaml.safe_load(open(code / 'weights' / 'BFREE_dino2reg4' / 'config.yaml')); log('config', cfg)
    dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = load_weights(get_network(cfg['arch']), str(code / 'weights' / 'BFREE_dino2reg4' / cfg['weights_file'])).to(dev).eval()
    tf = Compose(get_list_norm(cfg['norm_type']))
    M = build_data(); files = sorted(set(M.file))
    path = OUT / 'scores_bfree.csv'; done = set(map(tuple, pd.read_csv(path)[['file', 'cond']].values)) if path.exists() else set(); buf = []
    with torch.no_grad():
        for i, f in enumerate(files):
            for cond, fn in CONDS.items():
                if (f, cond) in done: continue
                try:
                    o = model(tf(fn(load_rgb(f))).unsqueeze(0).to(dev)).cpu().numpy()
                    s = float(o[0, 0]) if o.shape[1] == 1 else float(o[0, 1] - o[0, 0]); buf.append(dict(file=f, cond=cond, BFree=s))
                except Exception as e: buf.append(dict(file=f, cond=cond, error=repr(e)[:150]))
            if (i + 1) % 100 == 0 or i == len(files) - 1:
                pd.DataFrame(buf).to_csv(path, mode='a', header=not path.exists(), index=False); buf = []; log('scored', i + 1, '/', len(files))
if __name__ == '__main__':
    main()
    (OUT / 'manifest.csv').write_bytes((ROOT / 'RefundProof_S4' / 'manifest.csv').read_bytes())
    z = ROOT / ('RefundProof_S8_OUTPUT_' + os.environ.get('RP_CONDS', 'all').replace(',', '_') + '.zip')
    with zipfile.ZipFile(z, 'w', zipfile.ZIP_DEFLATED) as zf:
        for p in OUT.rglob('*'): zf.write(p, p.relative_to(ROOT).as_posix())
    log('DONE')
    try:
        from google.colab import files; files.download(str(z))
    except Exception as e: log('auto-download skipped', repr(e)[:100])
