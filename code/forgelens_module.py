import os,sys,time,hashlib,zipfile,shutil,urllib.request,io,gc
from pathlib import Path
from types import SimpleNamespace
from datetime import datetime,timezone
import numpy as np,torch
from PIL import Image,ImageOps
class BudgetStop(Exception):pass
DEADLINE=0;STAGE='';OUT=Path('/nonexistent');CACHE=Path('/content/s4_work/fl_cache')
BATCH_SIZE = 4
REPO_COMMIT='9660c91d0c40dcdf3bef5155bd1c38ec866db13e'
REPO_ARCHIVE_SHA='c73c0b1958ded88a9a983c9cb4cf152275eebabf5f509d8d3c81859fe04a8276'
MODELS={
 'ForgeLens_GenImage':{'id':'1ZGmFPDJFtiJBxe3_mQGP_ZKPO_XXzjWc','bytes':1816067013,'wsgm':4,
  'sha256':'05a8b0ac9a36f4ebf4ce7b0031471326463acff3955be462251f2fe13808ce8f'},
 'ForgeLens_ProGAN1600':{'id':'1JxfFqVrX50U5FFR_Wm1BGYVtIi-IX_sH','bytes':1835013669,'wsgm':12,
  'sha256':'968ee215ef4109eaa395a45612fe0273196c92f3d072d6b47b378e90ddd1766d'}}
def say(message):
    global STAGE
    STAGE=str(message);line=datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M:%S UTC')+' '+STAGE
    print(line,flush=True)
    if OUT.exists():
        with (OUT/'run.log').open('a',encoding='utf-8') as stream:stream.write(line+'\n')
def check():
    if time.monotonic()>DEADLINE:raise BudgetStop('Session allowance reached; this ZIP can resume the same cell.')
def sha(path):
    digest=hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda:stream.read(1024*1024),b''):digest.update(chunk)
    return digest.hexdigest()
def safe_extract(archive,destination,prefix='',allow=None):
    destination=Path(destination).resolve()
    for entry in archive.infolist():
        if entry.is_dir() or not entry.filename.startswith(prefix):continue
        relative=entry.filename[len(prefix):]
        if allow is not None and not allow(relative):continue
        target=(destination/relative).resolve()
        if not target.is_relative_to(destination):raise ValueError('Unsafe archive path')
        target.parent.mkdir(parents=True,exist_ok=True)
        with archive.open(entry) as source,target.open('wb') as result:shutil.copyfileobj(source,result)
def download_file(identifier,path,size,expected):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    if path.exists() and path.stat().st_size==size and sha(path)==expected:return path
    partial=path.with_suffix('.part')
    for attempt in range(5):
        check();offset=partial.stat().st_size if partial.exists() else 0
        if offset==size:
            partial.replace(path)
            if sha(path)==expected:return path
            path.unlink();offset=0
        url='https://drive.usercontent.google.com/download?id='+identifier+'&export=download&confirm=t&rp_offset='+str(offset)
        headers={'Range':'bytes='+str(offset)+'-'} if offset else {}
        try:
            say('Downloading author checkpoint '+path.name+f' from byte {offset:,}; attempt {attempt+1}/5')
            with urllib.request.urlopen(urllib.request.Request(url,headers=headers),timeout=120) as response:
                if 'application/octet-stream' not in response.headers.get('Content-Type',''):raise RuntimeError('Google Drive returned HTML instead of weights; attach the author checkpoint manually.')
                if offset and response.status!=206:offset=0
                if offset and not response.headers.get('Content-Range','').startswith('bytes '+str(offset)+'-'):
                    raise RuntimeError('Unexpected resumed-download byte range')
                mode='ab' if offset else 'wb';last=offset
                with partial.open(mode) as stream:
                    while True:
                        check();chunk=response.read(4*1024*1024)
                        if not chunk:break
                        stream.write(chunk);offset+=len(chunk)
                        if offset-last>=128*1024*1024:say(f'Checkpoint {path.name}: {offset/size:.1%}');last=offset
            if partial.stat().st_size!=size:raise RuntimeError('Checkpoint download is incomplete')
            partial.replace(path)
            if sha(path)!=expected:path.unlink();raise RuntimeError('Checkpoint SHA256 differs from the author file audited locally')
            return path
        except BudgetStop:raise
        except Exception as error:
            say('Checkpoint retry: '+str(error))
            if attempt==4:raise
            time.sleep(min(30,5*(attempt+1)))
def official_source():
    path=CACHE/'ForgeLens-source.zip';directory=CACHE/'ForgeLens';directory.mkdir(parents=True,exist_ok=True)
    if not path.exists() or sha(path)!=REPO_ARCHIVE_SHA:
        say('Downloading pinned official ForgeLens implementation.')
        with urllib.request.urlopen('https://codeload.github.com/Yingjian-Chen/ForgeLens/zip/'+REPO_COMMIT,timeout=120) as response,path.open('wb') as stream:shutil.copyfileobj(response,stream)
    if sha(path)!=REPO_ARCHIVE_SHA:raise RuntimeError('Official repository archive hash changed.')
    with zipfile.ZipFile(path) as archive:safe_extract(archive,directory,'ForgeLens-'+REPO_COMMIT+'/',lambda r:'__pycache__' not in r)
    sys.path.insert(0,str(directory));return directory
def load_detector(path,settings,repo,device):
    # Full checkpoint contains the CLIP backbone: no redundant CLIP download.
    state=torch.load(str(path),map_location='cpu',weights_only=True,mmap=True)['model_state_dict']
    arguments=sys.argv;sys.argv=['forgelens_inference','--WSGM_count',str(settings['wsgm']),'--WSGM_reduction_factor','4']
    try:
        from models.network.clip import clip as clip_module
        from models.network.clip import model as clip_model
        from models.network.net_stage2 import net_stage2
    finally:sys.argv=arguments
    if not Path(clip_model.__file__).resolve().is_relative_to(repo.resolve()):raise RuntimeError('Conflicting models module in this session; use a fresh Kaggle notebook.')
    clip_model.opt.WSGM_count=settings['wsgm'];clip_model.opt.WSGM_reduction_factor=4
    prefix='backbone.backbone.'
    backbone_state={key[len(prefix):]:value for key,value in state.items() if key.startswith(prefix)}
    original_loader=clip_module.load
    clip_module.load=lambda *args,**kwargs:(clip_model.build_model(dict(backbone_state)).float(),None)
    try:model=net_stage2(SimpleNamespace(FAFormer_layers=2,FAFormer_head=2,FAFormer_reduction_factor=1),train=False)
    finally:clip_module.load=original_loader
    model=model.float();model.load_state_dict(state,strict=True);model.eval().to(device)
    for parameter in model.parameters():parameter.requires_grad_(False)
    del state,backbone_state;gc.collect()
    return model
MEAN=np.array([.48145466,.4578275,.40821073],dtype=np.float32)[:,None,None]
STD=np.array([.26862954,.26130258,.27577711],dtype=np.float32)[:,None,None]
def rgb(path):
    with Image.open(path) as image:return ImageOps.exif_transpose(image).convert('RGB')
def square(image):return ImageOps.pad(image,(512,512),method=Image.Resampling.LANCZOS,color=(127,127,127),centering=(.5,.5))
def native_crop(image):
    # Author translate_duplicate + Torchvision CenterCrop; round-half-to-even offsets.
    width,height=image.size
    if min(width,height)<224:
        w=width*int(np.ceil(224/width));h=height*int(np.ceil(224/height));expanded=Image.new('RGB',(w,h))
        for x in range(0,w,width):
            for y in range(0,h,height):expanded.paste(image,(x,y))
        image=expanded;width,height=image.size
    x=int(round((width-224)/2));y=int(round((height-224)/2));return image.crop((x,y,x+224,y+224))
def tensor(image):
    values=np.asarray(image,dtype=np.float32).transpose(2,0,1)/255
    return torch.from_numpy(((values-MEAN)/STD).copy())
def image_views(image,external=False,quality=None):
    normalized=square(image)
    if quality is not None:
        stream=io.BytesIO();normalized.save(stream,format='JPEG',quality=int(quality));stream.seek(0);normalized=Image.open(stream).convert('RGB')
    views=[normalized.resize((224,224),Image.Resampling.BICUBIC)]
    views += [normalized.crop((x,y,x+224,y+224)) for y in [0,144,288] for x in [0,144,288]]
    if external:views.append(native_crop(image))
    return views
def infer_views(model,views,device):
    outputs=[]
    with torch.inference_mode():
        for start in range(0,len(views),BATCH_SIZE):
            check();batch=torch.stack([tensor(image) for image in views[start:start+BATCH_SIZE]]).to(device)
            with torch.autocast(device_type='cuda',dtype=torch.float16,enabled=device.type=='cuda'):z=model(batch)
            z=z.detach().float().cpu().numpy().reshape(-1).astype(np.float64)
            if not np.isfinite(z).all():raise RuntimeError('Nonfinite detector output; no fabricated score will be substituted.')
            outputs.extend(z.tolist())
    return np.asarray(outputs,dtype=np.float64)
