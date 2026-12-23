# Addendum M3: build analysis inputs in which the TGIF detector subsets are the hash-drawn S10/S11 subsets
# (600 fakes per type over all 13 COCO categories, same 686 real images); SID-Set inputs are unchanged.
# Writes data/m3/ with the same layout as data/ so that a4-a7 run unchanged with RP_ROOT=data/m3.
import os, glob
import pandas as pd
RP = os.environ.get('RP_DATA', os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'data'))
M3 = os.path.join(RP, 'm3'); N = os.path.join(RP, 's10')
def mk(p): os.makedirs(p, exist_ok=True); return p
sid = lambda d: d[~d.file.str.contains('/tgif_')]
man_new = pd.read_csv(f'{N}/manifest_tgif.csv', dtype={'group': str})[['file', 'subset', 'kind', 'group']]
M0 = pd.read_csv(f'{RP}/s4b/RefundProof_S4/manifest.csv', dtype={'group': str})
M = pd.concat([sid(M0), man_new], ignore_index=True)
S0 = pd.read_csv(f'{RP}/s4b/RefundProof_S4/scores.csv'); Sn = pd.read_csv(f'{N}/scores_tgif_s10.csv')
d = mk(f'{M3}/s4b/RefundProof_S4'); M.to_csv(f'{d}/manifest.csv', index=False)
pd.concat([sid(S0), Sn[S0.columns.intersection(Sn.columns)]], ignore_index=True)[S0.columns].to_csv(f'{d}/scores.csv', index=False)
B0 = pd.concat([pd.read_csv(f) for f in glob.glob(f'{RP}/s8/*/RefundProof_S8/scores_bfree.csv')]).dropna(subset=['BFree']).drop_duplicates(['file', 'cond'], keep='last')
d = mk(f'{M3}/s8/m3/RefundProof_S8'); M.to_csv(f'{d}/manifest.csv', index=False)
pd.concat([sid(B0)[['file', 'cond', 'BFree']], Sn[['file', 'cond', 'BFree']]], ignore_index=True).to_csv(f'{d}/scores_bfree.csv', index=False)
F0 = pd.read_csv(f'{RP}/s5/RefundProof_S5/features_s5.csv'); Fn = pd.read_csv(f'{N}/features_tgif_s10.csv')
d = mk(f'{M3}/s5/RefundProof_S5'); pd.concat([sid(F0), Fn[F0.columns]], ignore_index=True).to_csv(f'{d}/features_s5.csv', index=False)
d = mk(f'{M3}/s6in/RefundProof_S6'); M.to_csv(f'{d}/manifest.csv', index=False)
for k in ('GenImage', 'ProGAN1600'):
    o = pd.read_csv(f'{RP}/s6/RefundProof_S6/FL_ForgeLens_{k}_norm_s6.csv'); n = pd.read_csv(f'{N}/FL_ForgeLens_{k}_norm_s11.csv')
    pd.concat([sid(o), n], ignore_index=True).to_csv(f'{d}/FL_ForgeLens_{k}_norm_s6.csv', index=False)
for l in ('fb2c', 'fb2d_in'):
    if not os.path.exists(f'{M3}/{l}'): os.symlink(os.path.abspath(f'{RP}/{l}'), f'{M3}/{l}')
print(M.groupby(['subset', 'kind']).size())
