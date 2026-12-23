import os
RP=os.environ.get('RP_ROOT',os.path.join(os.path.dirname(os.path.abspath(__file__)),'..','data'))
import sys; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__))); import style
import pandas as pd, numpy as np, matplotlib.pyplot as plt
O=RP+'/figs/v3/'; os.makedirs(O,exist_ok=True)
# ---------- Fig 2: file-property leakage ----------
C=pd.read_csv(RP+'/fb2/out_c/results_c.csv'); T=pd.read_csv(RP+'/s3a/RefundProof_S3a/results_tgif.csv')
gen=['gpt-image-2','grok-imagine-image','nano-banana-2','qwen-image-2.0-pro','qwen-image-edit-max','wan2.7-image-pro']
rows=[]
for g in gen:
    m=C[(C.model=='A2_Metadata_orig')&(C.heldout==g)&(C.task=='T1')].iloc[0]; s=C[(C.model=='A2_FileSize_only_orig')&(C.heldout==g)&(C.task=='T1')].iloc[0]
    rows.append(('FraudBench',g,m.auc,m.lo,m.hi,s.auc,'size'))
for t in ['PS-sp','SD2-sp','SD2-fr','SDXL-fr']:
    m=T[(T.model=='file_properties_LOGO')&(T.heldout==t)].iloc[0]; s=T[T.model.str.startswith('single')&(T.heldout==t)].auc.max()
    rows.append(('TGIF',t,m.auc,m.lo,m.hi,s,'best'))
rows+=[('SID-Set','synthetic',0.999,0.998,1.000,1.000,'best'),('SID-Set','tampered',0.632,0.623,0.640,0.887,'best')]
D=pd.DataFrame(rows,columns=['bench','type','auc','lo','hi','single','kind'])
fig,ax=plt.subplots(figsize=(6.5,4.6)); y=0; ticks=[]; labels=[]; seen=set()
for b in ['FraudBench','TGIF','SID-Set']:
    for _,r in D[D.bench==b].iterrows():
        ax.plot([r.lo,r.hi],[y-0.15,y-0.15],color='#1f5fa8',lw=2.2,solid_capstyle='round',zorder=2)
        ax.scatter(r.auc,y-0.15,s=38,color='#1f5fa8',marker='o',edgecolor='white',lw=1,zorder=3,label=None if 'c' in seen else 'File-property classifier, type held out (95% CI)'); seen.add('c')
        if r.kind=='size':
            ax.scatter(r.single,y+0.15,s=36,facecolor='white',edgecolor='#c4501b',marker='s',lw=1.4,zorder=3,label=None if 's' in seen else 'File size alone (FraudBench)'); seen.add('s')
        else:
            ax.scatter(r.single,y+0.15,s=36,color='#c4501b',marker='s',edgecolor='white',lw=1,zorder=3,label=None if 'b' in seen else 'Strongest single file property (TGIF, SID-Set)'); seen.add('b')
        ticks.append(y); labels.append(f'{b}: {r.type}'); y+=1
    ax.axhline(y-0.2,color='#dddddd',lw=0.8); y+=0.6
ax.axvline(0.5,color='#555555',lw=1,ls='--',zorder=0)
ax.set_yticks(ticks); ax.set_yticklabels(labels); ax.invert_yaxis(); ax.set_xlim(0.45,1.02)
ax.set_xlabel('AUROC, fake type vs. real images (file properties only)'); ax.grid(axis='x',color='#eeeeee',lw=0.6); ax.set_axisbelow(True)
for sp in ('top','right','left'): ax.spines[sp].set_visible(False)
ax.tick_params(axis='y',length=0); ax.legend(loc='lower left',bbox_to_anchor=(0,1.0),frameon=False,fontsize=8.5)
fig.tight_layout(); fig.savefig(O+'Fig2_file_property_bias.pdf'); fig.savefig(O+'Fig2_file_property_bias.png',dpi=300); plt.close()
# ---------- Fig 3: FraudBench detectors (joint group bootstrap, Addendum L) ----------
EE=pd.read_csv(RP+'/fb2/out_e/results_e.csv')
if os.path.exists(RP+'/s10b/results_m2.csv'): EE=pd.concat([EE,pd.read_csv(RP+'/s10b/results_m2.csv')])  # Addendum M2
EE=EE[EE.task=='T1'].drop_duplicates('model').set_index('model')
g=lambda m: EE.loc[m,['pooled','pooled_lo','pooled_hi']].tolist() if m in EE.index else [np.nan]*3
models=[('Z0_GenImage','Zero-shot GenImage','Z0_GenImage_hist'),('Z0_ProGAN','Zero-shot ProGAN1600','Z0_ProGAN1600_hist'),('H1_GenImage','H1 GenImage','H1_GenImage_hist'),('H1_ProGAN','H1 ProGAN1600','H1_ProGAN_hist'),('H2_GenImage','H2 GenImage','H2_GenImage_hist'),('H2_ProGAN','H2 ProGAN1600','H2_ProGAN_hist'),('H3_Both','H3 both','H3_Both_hist')]
rows=[(lab,*g(m+'_orig'),*g(m+'_norm'),*g(hm)) for m,lab,hm in models]
rows.append(('TruFor zero-shot',*g('A4_TruFor_zero_orig_subset'),*g('A4_TruFor_zero_norm'),np.nan,np.nan,np.nan))
for d,lab in (('NPR','NPR zero-shot'),('UnivFD','UnivFD zero-shot'),('BFree','B-Free zero-shot')):
    if 'Z0_'+d+'_orig' in EE.index: rows.append((lab,*g('Z0_'+d+'_orig'),*g('Z0_'+d+'_norm'),*g('Z0_'+d+'_hist')))
F=pd.DataFrame(rows,columns=['model','o','olo','ohi','n','nlo','nhi','h','hlo','hhi']); F.round(3).to_csv(O+'Fig3_data.csv',index=False)
fig,ax=plt.subplots(figsize=(6.5,5.0)); cond=[('o','Original files','#1f5fa8','o'),('n','Normalized','#c4501b','s'),('h','History-matched','#2a9d5c','D')]
for i,r in F.iterrows():
    for j,(k,lab,col,mk) in enumerate(cond):
        if np.isnan(r[k]): continue
        y=i+(j-1)*0.24; ax.plot([r[k+'lo'],r[k+'hi']],[y,y],color=col,lw=1.6,zorder=2)
        ax.scatter(r[k],y,s=30,color=col,marker=mk,edgecolor='white',lw=0.8,zorder=3,label=lab if i==0 else None)
ax.axvline(0.995,color='#333333',lw=1,ls='-.',zorder=0); ax.text(0.99,-0.75,'File-property\nclassifier 0.995',ha='right',va='bottom',fontsize=7.5)
ax.axvline(0.5,color='#555555',lw=1,ls='--',zorder=0)
ax.set_yticks(range(len(F))); ax.set_yticklabels(F.model); ax.invert_yaxis(); ax.set_xlim(0.25,1.02); ax.set_ylim(len(F)-0.4,-1.05)
ax.set_xlabel('AUROC, fabricated vs. genuine damage (T1; pooled held-out generators, 95% CI)')
ax.grid(axis='x',color='#eeeeee',lw=0.6); ax.set_axisbelow(True)
for sp in ('top','right','left'): ax.spines[sp].set_visible(False)
ax.tick_params(axis='y',length=0); ax.legend(loc='lower left',bbox_to_anchor=(0,1.0),ncol=3,frameon=False,fontsize=8.5)
fig.tight_layout(); fig.savefig(O+'Fig3_fraudbench_detectors.pdf'); fig.savefig(O+'Fig3_fraudbench_detectors.png',dpi=300); plt.close()
# ---------- Fig 4: controls 2x2 ----------
R4=pd.read_csv(RP+'/s4b/RefundProof_S4/results_s4b.csv'); B=pd.read_csv(RP+'/s8/results_s8.csv')
P={'NPR':'NPR','UnivFD':'UnivFD','ForgeLens_GenImage_native':'ForgeLens GenImage','ForgeLens_ProGAN1600_native':'ForgeLens ProGAN1600','BFree':'B-Free'}
S={'SID-synthetic':'(a) SID-Set synthetic','TGIF-SDXL':'(b) TGIF SDXL-fr','SID-tampered':'(c) SID-Set tampered','TGIF-SD2sp':'(d) TGIF SD2-sp (control)'}
A=pd.concat([R4[R4.detector.isin(P)],B])
Cc=[('original','Original','#1f5fa8','o'),('format','Format only','#c4501b','s'),('resize','Resize only','#2a9d5c','^'),('matched','Matched','#7a4fa0','D')]
fig,axes=plt.subplots(2,2,figsize=(6.6,6.4),sharex=True,sharey=True); dets=list(P); off=[-0.3,-0.1,0.1,0.3]
for ax,(s,title) in zip(axes.flat,S.items()):
    q=A[A.subset==s]
    for i,d in enumerate(dets):
        r=q[q.detector==d]; o=r.iloc[0]
        for j,(k,lab,col,m) in enumerate(Cc):
            if k=='original': v,lo,hi=o.auc_original,o.lo_o,o.hi_o
            else: rr=r[r['compare']==k].iloc[0]; v,lo,hi=rr.auc_compared,rr.lo_c,rr.hi_c
            y=i+off[j]; ax.plot([lo,hi],[y,y],color=col,lw=1.3,zorder=2)
            ax.scatter(v,y,s=22,color=col,marker=m,edgecolor='white',lw=0.6,zorder=3,label=lab if (i==0 and s=='SID-synthetic') else None)
    ax.axvline(0.5,color='#333333',lw=1.1,ls='--',zorder=0)
    for b in range(1,len(dets)): ax.axhline(b-0.5,color='#e6e6e6',lw=0.6,zorder=0)
    ax.set_title(title,loc='left'); ax.set_xlim(0.15,1.02); ax.set_xticks([0.2,0.4,0.6,0.8,1.0]); ax.grid(axis='x',color='#eeeeee',lw=0.6); ax.set_axisbelow(True)
    for sp in ('top','right','left'): ax.spines[sp].set_visible(False)
    ax.tick_params(axis='y',length=0)
axes[0,0].set_yticks(range(len(dets))); axes[0,0].set_yticklabels([P[d] for d in dets]); axes[0,0].invert_yaxis()
fig.supxlabel('AUROC (fake vs. real), 95% CI; dashed line marks chance',fontsize=9)
fig.legend(loc='upper center',ncol=4,frameon=False,bbox_to_anchor=(0.55,1.0),fontsize=8.5)
fig.tight_layout(rect=(0,0,1,0.96)); fig.savefig(O+'Fig4_detector_controls.pdf'); fig.savefig(O+'Fig4_detector_controls.png',dpi=300); plt.close()
# ---------- Fig 5: transfer heatmap ----------
H=[('H1 GenImage',[0.703,0.612,0.286,0.565]),('H1 ProGAN1600',[0.116,0.700,0.580,0.444]),('H2 GenImage',[0.414,0.675,0.368,0.540]),('H2 ProGAN1600',[0.201,0.613,0.566,0.477]),('H3 both',[0.239,0.711,0.340,0.528]),('Zero-shot GenImage',[0.819,0.696,0.464,0.601]),('Zero-shot ProGAN1600',[0.807,0.557,0.674,0.590])]
M=np.array([h[1] for h in H]); fig,ax=plt.subplots(figsize=(5.6,3.6))
im=ax.imshow(M,cmap='RdBu_r',vmin=0,vmax=1,aspect='auto')
for i in range(M.shape[0]):
    for j in range(M.shape[1]): ax.text(j,i,f'{M[i,j]:.3f}',ha='center',va='center',fontsize=8,color='white' if abs(M[i,j]-0.5)>0.3 else 'black')
ax.set_xticks(range(4)); ax.set_xticklabels(['TGIF\nSDXL-fr','SID-Set\nsynthetic','SID-Set\ntampered','TGIF SD2-sp\n(control)']); ax.set_yticks(range(len(H))); ax.set_yticklabels([h[0] for h in H])
ax.axhline(4.5,color='black',lw=1.2); cb=fig.colorbar(im,ax=ax,fraction=0.04,pad=0.02); cb.set_label('AUROC (0.5 = chance)')
ax.tick_params(length=0); fig.tight_layout(); fig.savefig(O+'Fig5_transfer_heatmap.pdf'); fig.savefig(O+'Fig5_transfer_heatmap.png',dpi=300); plt.close()
print(F.round(3).to_string())
