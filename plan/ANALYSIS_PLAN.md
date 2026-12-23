# RefundProof FB2 analysis plan (fixed 2026-12-01, before any result was computed)

Data: FraudBench revision 27d94c1a; 29 categories; 5,928 fabricated-damage edits (6 generators x 988),
1,012 genuine-damage customer photos, 988 genuine undamaged source photos. Frozen ForgeLens
(GenImage and ProGAN1600 checkpoints) logits: global view + 9 tiles + official crops.

Groups: a source photo and all of its fakes share one group (category/review). Genuine-damage
photos form their own groups. No group ever appears in both training and test data.

Primary task (T1): fabricated damage (label 1) vs genuine damage (label 0).
Secondary task (T2): fabricated damage vs its own untouched source (paired).

Models compared (same splits for all):
- Z0: zero-shot frozen detector, official canonical crop logit, no fitting (each checkpoint)
- H1: logistic head on global logit (each checkpoint)
- H2: logistic head on 5 fusion features (global, tile mean, sd, top-2 mean, min) (each checkpoint)
- H3: logistic head on both checkpoints' fusion features (10 features)
Heads: StandardScaler + LogisticRegression(C=0.1, class_weight=balanced); training negatives are
genuine-damage photos only (task-matched).

Evaluation: leave-one-generator-out x 5-fold grouped cross-validation. For held-out generator g and
fold k: train on fakes of the other 5 generators and genuine-damage photos whose groups are outside
fold k; test on fakes of g and genuine-damage photos in fold k (groups unseen). Each test image gets
exactly one prediction per held-out generator. Seed 2026.

Primary metric: AUROC per held-out generator and pooled, 95% CI by group bootstrap (1,000 resamples).
Operating points: thresholds fixed on training predictions at 5% and 10% training FPR; report achieved
test FPR and TPR. The 1% FPR target is not used (too few negatives per fold).

Benign edits: six ordinary edits of each genuine-damage photo, scored by the fold heads that never saw
that photo. Report alert rate at the 10%-FPR threshold vs the unedited photo's alert rate.
Transmission: messaging resize+JPEG (3 settings) and letterbox JPEG q95/q75/q50 on the condition
subset (all genuine photos + 100 fakes per generator); AUROC T1 under each condition, heads unchanged.
T2: AUROC fake vs untouched source, and the share of pairs in which the fake scores above its source.

No result-dependent changes to models, thresholds, splits or metrics. Anything added later is labelled
exploratory.

## Addendum A (fixed 2026-12-02, before FB2c results were computed)
Motivation: FB2b showed AUROC collapse under any shared re-encoding and a file-size-only AUROC of 0.928
(the file-size result was exploratory). FB2c adds a format-matched condition NORM (longest side resized
to 1024 px, JPEG q90 4:2:0, metadata stripped) for all 7,928 images, TruFor, and per-image file properties.
Folds: fold = SHA-256(group) mod 5 (deterministic); the FB2b 'original' analysis is recomputed with the
same folds so original and NORM are compared on identical splits.
Analyses:
A1 File properties by class and generator (format, pixels, bytes, estimated JPEG quality, subsampling,
   EXIF/ICC): descriptive.
A2 Metadata-only baseline (log bytes, log pixels, aspect ratio, JPEG quality, is-PNG, EXIF) with the same
   logistic head and LOGO x 5-fold protocol, on original files.
A3 ForgeLens Z0/H1/H2/H3 on NORM features, heads fitted and tested on NORM (primary format-controlled result),
   T1 and T2, per held-out generator and pooled, group-bootstrap CIs.
A4 TruFor zero-shot integrity score: T1/T2 AUROC on NORM (all images) and on original files (sampled subset:
   all genuine photos + 150 fakes per generator; images skipped for size or memory are reported and excluded).
A5 TruFor head (score, map mean, map p99, fraction > 0.5, confidence mean) on NORM, same protocol.
Interpretation rule: a detector is considered to carry edit-specific signal only if its NORM AUROC CI excludes 0.5.

## Addendum B (fixed 2026-12-06, before FB2d results were computed)
Motivation: after format matching (NORM), the best head reaches AUROC 0.662, but genuine photos carry a prior
resize + JPEG q75 history that fakes lack. FB2d gives every fake that history (HIST: longest side 1,600 px Lanczos,
JPEG q75 4:2:0, then NORM). Genuine photos keep their FB2c NORM features (their history is already real).
Analyses (same folds, heads, LOGO x 5-fold protocol and bootstrap as Addendum A):
B1 ForgeLens Z0/H1/H2/H3 and TruFor zero-shot and head, fakes HIST vs genuine NORM, T1 and T2.
B2 Difference NORM minus HIST AUROC per model with paired group-bootstrap 95% CI.
Interpretation rule: if the HIST AUROC CI includes 0.5, the NORM signal is attributed to compression history and
Study 1 reports no edit-specific signal; if it excludes 0.5, a residual edit signal is reported with its size.
Deviation (recorded 2026-12-06, before analysis): the TruFor weight server (grip.unina.it) was unreachable during the
FB2d run (URLError, no route to host), so TF_hist was not computed. B1/B2 are reported for ForgeLens only; TruFor HIST
is deferred to a later run and labelled as such.

## Addendum C (fixed 2026-12-06, before any TGIF or SID-Set data was downloaded)
Purpose: test generality of the file-property shortcut (Blueprint v3, RQ1/RQ3). FraudBench results are known, so
H1-H3 are confirmatory only for TGIF and SID-Set.
Data: TGIF test split (Mareen et al. 2024; CC BY-SA 4.0): authentic MS-COCO/Flickr images and four manipulation
types (SD2-sp, PS-sp = Adobe Firefly spliced, SD2-fr, SDXL-fr). Real images for fr types are the size-matched
original crops ({id}_orig_{crop}.png); for sp types the full original ({id}_orig.png). Group = COCO id.
File-property features (no detector, no semantic content): log bytes, bytes per pixel, width, height, aspect,
PNG text-chunk presence, JPEG-grid blockiness (mean |difference| across 8-px boundaries / mean |difference|
elsewhere, luminance, both axes), high-frequency residual energy (Laplacian variance on luminance).
Model: StandardScaler + LogisticRegression(C=0.1, balanced); leave-one-manipulation-type-out x 5-fold grouped CV
(fold = SHA-256(group) mod 5); AUROC with group-bootstrap 95% CI (1,000 resamples, seed 2026), per held-out type
and pooled. Also each single feature as a zero-shot score (AUROC, sign free: reported as max(AUC, 1-AUC) with
direction).
H1 (per benchmark): file-property AUROC (pooled) > 0.9.
Reporting: all results reported whether or not H1 holds. Any deviation is recorded here before analysis.
Result C (recorded 2026-12-06 after analysis): H1 not supported on TGIF (pooled LOGO AUROC 0.641, CI 0.629-0.653).
Per type: PS-sp 0.525, SD2-sp 0.523, SD2-fr 0.755, SDXL-fr 0.954. Pre-registered single features: has_text = 1.000
for PS-sp (all Photoshop outputs carry a PNG text chunk, no real image does; LOGO cannot learn a cue unique to the
held-out type); blockiness 0.828 and Laplacian variance 0.718 for SDXL-fr. Exploratory label for any follow-up.

## Addendum D (fixed 2026-12-06, before any SID-Set data was downloaded)
Data: SID-Set (Huang et al., CVPR 2025; CC BY 4.0), public validation split (all rows). label 0 = real (OpenImages
V7), 1 = fully synthetic, 2 = tampered. Fake types: synthetic, tampered. Group = image id column if present, else row.
Features: Addendum C set plus format (is-JPEG, is-PNG), estimated JPEG quality (IJG inversion of the luminance
table; 100 if not JPEG) and EXIF presence, because SID-Set may mix formats (FraudBench A2 set).
Model and protocol as Addendum C, with leave-one-fake-type-out (train on one type, test on the other) and
group-bootstrap CIs; single-feature AUROCs per type. H1: pooled file-property AUROC > 0.9.
Result D (recorded 2026-12-07 after analysis; values read from the run log, output file lost when the Colab VM was
recycled): SID-Set validation, 30,000 images (10,000 per class), 0 feature errors. Formats: real JPEG 9,997 (+3 MPO),
median est. quality 94, median 1024x768; synthetic PNG 10,000, 1024x1024; tampered JPEG 9,322 / PNG 678, median
quality 74.8, 1024x1024. H1 not supported: pooled LOGO AUROC 0.858 (0.855-0.862). Synthetic held out 0.999
(0.998-1.000); tampered held out 0.632 (0.623-0.640). Single features: synthetic is_jpeg 1.000, jpeg_q 1.000,
bytes 0.993, height 0.887; tampered height 0.887, blockiness 0.874, jpeg_q 0.867, bpp 0.834. EXIF absent in all classes.

## Addendum E (fixed 2026-12-07, before any detector was run on TGIF or SID-Set)
RQ2/H2: do pixel detectors exploit the leaks? Zero-shot scores, no fitting.
Subsets: TGIF test: SDXL-fr (first 600 in archive order) vs orig_1024 (all 343); SD2-sp (first 600) vs orig full
(all 343, control: no file shortcut found). SID-Set validation: real, synthetic, tampered, 600 each (rows with SHA-256(img_id) mod 3 = 0,
in shard order until quota). Conditions: ORIGINAL (file as distributed) and MATCHED (centre square crop, resize to
512 px Lanczos, JPEG q90 4:2:0, no metadata; applied to every image).
Detectors: ForgeLens GenImage and ProGAN1600 (official native-crop logit; global-view logit secondary), UnivFD
(CLIP ViT-L/14 + released linear head, centre crop 224), NPR (released NPR.pth, resize 256). Score = fake logit.
Metric: AUROC per detector x subset x condition; difference ORIGINAL minus MATCHED with paired group-bootstrap 95% CI
(1,000 resamples, seed 2026; group = COCO id for TGIF, image id for SID-Set).
H2': for subsets with a file shortcut (TGIF-SDXL, SID-synthetic, SID-tampered), AUROC falls by at least 0.1 for at
least two of four detectors; for the control (TGIF-SD2sp) the drop is smaller than in the shortcut subsets.

## Result E (S4 detector run, Colab T4, 2026-12-08; 3,686 images x 2 conditions, 0 scoring errors)
Values transcribed from results_s4.csv as printed in the notebook (3 decimals); file copy: s4/results_s4_screen.csv.
Primary detectors (NPR, UnivFD, ForgeLens GenImage native, ForgeLens ProGAN1600 native), AUROC drop ORIGINAL - MATCHED [95% CI]:
- SID-synthetic: NPR 0.985->0.410, 0.576 [0.542, 0.611]; UnivFD 0.071 [0.044, 0.099]; FL-GenImage 0.963->0.726, 0.238 [0.211, 0.267]; FL-ProGAN 0.865->0.493, 0.372 [0.340, 0.409]. 3/4 >= 0.1.
- SID-tampered: NPR -0.192 [-0.227, -0.157] (original AUROC 0.223, below chance); UnivFD 0.115 [0.091, 0.140]; FL-GenImage 0.067 [0.032, 0.101]; FL-ProGAN 0.122 [0.090, 0.155]. 2/4 >= 0.1 on point estimates, 0/4 on lower CI bound.
- TGIF-SDXL: NPR -0.015 [-0.077, 0.048]; UnivFD -0.002 [-0.037, 0.033]; FL-GenImage 0.992->0.778, 0.215 [0.175, 0.251]; FL-ProGAN 0.033 [-0.019, 0.085]. 1/4 >= 0.1.
- TGIF-SD2sp (control): 0.027, 0.016, 0.044, 0.026; all CIs include 0; original AUROCs 0.46-0.64 (near chance).
H2' verdict: supported for SID-synthetic; met on point estimates only for SID-tampered; not supported for TGIF-SDXL. Control clause not
operationalised in Addendum E (no aggregation rule); mean primary drop control 0.028 vs SID-tampered 0.028, TGIF-SDXL 0.058, SID-synthetic 0.314.
Exploratory, not pre-registered: several original AUROCs are below 0.5 (SID-tampered NPR 0.223, FL-GenImage global 0.215; SID-synthetic
FL-ProGAN global 0.415), so a negative "drop" there means matching moved an inverted detector toward chance.
Confound: MATCHED changes resolution (crop + 512 resize) as well as format, so a drop cannot be attributed to the file shortcut alone;
a format-only condition is needed (see Addendum F, to be fixed before running).

## Addendum F (fixed 2026-12-08, after Result E, before any FORMAT or RESIZE score was computed)
Purpose: separate the two changes bundled in MATCHED. Same images, detectors, scoring, metric and bootstrap as Addendum E.
New conditions: FORMAT (native resolution, no crop, re-encoded JPEG q90 4:2:0, no metadata) and RESIZE (centre square crop,
512 px Lanczos, kept lossless in memory, no re-encoding). Each compared with ORIGINAL (AUROC drop, paired group-bootstrap CI).
Decision rule per detector x subset where the MATCHED drop was >= 0.1:
- format-driven: FORMAT drop >= 0.1 and its 95% CI excludes 0;
- resize-driven: RESIZE drop >= 0.1 with CI excluding 0, and FORMAT drop < 0.1;
- both / neither: reported as such.
H2F: for the shortcut subsets, at least half of the detector x subset cells with a MATCHED drop >= 0.1 are format-driven.
Note fixed in advance: NPR resizes every input to 256 x 256 internally, so for NPR RESIZE differs from ORIGINAL mainly by the crop.

## Result F (S4b run, 2026-12-08; FORMAT and RESIZE added to the same 3,686 images, 0 scoring errors)
Source: RefundProof_S4b_OUTPUT.zip (results_s4b.csv). The MATCHED rows reproduce Result E exactly, so the Result E transcription is confirmed.
The six cells with a MATCHED drop >= 0.1 (primary detectors). Each shows the FORMAT drop, then the RESIZE drop [95% CI]:
- SID-synthetic NPR: FORMAT 0.336 [0.308, 0.367] (0.985->0.649); RESIZE -0.003 [-0.006, -0.001]. Format-driven.
- SID-synthetic FL-GenImage: FORMAT 0.237 [0.212, 0.265]; RESIZE 0.099 [0.082, 0.116]. Format-driven.
- SID-synthetic FL-ProGAN: FORMAT 0.397 [0.369, 0.427]; RESIZE 0.198 [0.172, 0.223]. Both.
- TGIF-SDXL FL-GenImage: FORMAT 0.184 [0.150, 0.218] (0.992->0.808); RESIZE 0.002 [-0.002, 0.008]. Format-driven.
- SID-tampered UnivFD: FORMAT 0.003; RESIZE 0.078 [0.055, 0.102]. Neither.
- SID-tampered FL-ProGAN: FORMAT -0.083; RESIZE 0.073 [0.043, 0.101]. Neither.
H2F: supported. 3 of 6 cells are format-driven only, and 4 of 6 count the "both" cell. The tampered-subset MATCHED drops are not format-driven.
Not pre-registered as qualifying cells: TGIF-SDXL NPR FORMAT drop 0.106 [0.061, 0.156], although its MATCHED drop was -0.015.
On SID-tampered, FORMAT raises AUROC for NPR (+0.152), FL-GenImage (+0.161) and FL-ProGAN (+0.083). Control TGIF-SD2sp: all
|FORMAT|, |RESIZE| drops <= 0.066.

## Addendum G (fixed 2026-12-08, before any S5 feature was computed)
RQ4: does the MATCHED protocol (centre square crop, 512 px Lanczos, JPEG q90 4:2:0, no metadata) remove file-level cues?
Data: the S4 images and subsets (Addendum E). Features (Addendum C/D set): log bytes, bpp, width, height, aspect, is-PNG,
JPEG quality, PNG text chunk, blockiness, log Laplacian variance, computed on ORIGINAL files and on MATCHED bytes.
Constant features are dropped per subset x condition. Model: same logistic head, 5-fold grouped CV within each subset
(fold = SHA-256(group) mod 5), group-bootstrap 95% CI (1,000, seed 2026); single-feature AUROCs (sign free).
H4: for each shortcut subset (TGIF-SDXL, SID-synthetic, SID-tampered), the file-property AUROC on MATCHED is < 0.70.
Interpretation fixed in advance: under MATCHED, bytes, bpp and Laplacian variance also index image content (texture,
smoothness), so residual AUROC from them is not a file-format cue; blockiness on MATCHED indexes prior compression history
(as in FraudBench HIST). Each is reported separately.

## Result G (S5, 2026-12-08; 3,686 images x 2 conditions, 0 feature errors)
File-property AUROC (5-fold grouped CV) [95% CI], first ORIGINAL then MATCHED:
- SID-synthetic: 1.000 [1.000, 1.000] then 0.889 [0.869, 0.907]
- SID-tampered: 0.998 [0.995, 1.000] then 0.603 [0.573, 0.636]
- TGIF-SDXL: 0.984 [0.973, 0.992] then 0.804 [0.772, 0.836]
- TGIF-SD2sp: 0.493 then 0.532
H4 not supported: MATCHED stays >= 0.70 for SID-synthetic and TGIF-SDXL; it is below 0.70 only for SID-tampered.
MATCHED removes every format and metadata cue: is-PNG, JPEG quality, width, height, aspect and the text chunk are constant, AUROC 0.5.
Residual single features under MATCHED:
- SID-synthetic: bytes/bpp 0.759 (fake smaller); blockiness 0.504; Laplacian variance 0.513.
- TGIF-SDXL: Laplacian variance 0.756 (fake smoother); bytes 0.671; blockiness 0.698 (fake higher).
Pre-registered reading: the bytes and Laplacian residuals index image content (generated images are smoother and more
compressible). The TGIF-SDXL blockiness residual indexes compression history and is near the 0.70 line.
Exploratory, not a fair comparison (the baseline is fitted in-distribution, the detectors are zero-shot): on MATCHED SID-synthetic,
the 4-feature baseline (0.889) exceeds every primary detector (best 0.726).

## Addendum H (fixed 2026-12-08, before any S6 feature was computed)
RQ4 as stated in Blueprint v3: do detector heads fitted on history-matched FraudBench data recover edit signal that
transfers to an unseen generator and an unseen data set? The unseen-generator part is FB2d (leave-one-generator-out,
history-matched T1). S6 adds the unseen data sets. Result G (S5) is reported separately as a protocol check.
Training: heads H1_GenImage, H1_ProGAN, H2_GenImage, H2_ProGAN and H3_Both (Addendum A definitions), fitted once on ALL
FraudBench fabricated-damage images in the HIST condition vs all genuine-damage photographs in NORM (primary). The same heads
fitted on NORM fakes are secondary.
Test: the S4 images (TGIF-SDXL, TGIF-SD2sp, SID-synthetic, SID-tampered), each put through FraudBench NORM (longest side
1,024 px Lanczos, JPEG q90 4:2:0), with ForgeLens global, 9 tile and official crop logits computed exactly as in FB2c/FB2d.
Zero-shot comparison: official canonical logit (Z0) on the same images.
Metric: AUROC per head x subset, group-bootstrap 95% CI (1,000, seed 2026).
H5: transfer is claimed only if a history-matched head reaches AUROC >= 0.70 with CI lower bound > 0.5 on at least two of
the three shortcut subsets (TGIF-SDXL, SID-synthetic, SID-tampered). Otherwise RQ4 is answered as no transfer.
Known confound, fixed in advance: the target real images keep their own compression history (e.g. SID real JPEG q94), so
target AUROCs may still carry history cues. Any such reading is labelled exploratory.

## Result H (S6, 2026-12-08; 3,686 target images, 0 feature errors per checkpoint)
History-matched FraudBench heads (all FraudBench HIST fakes vs genuine-damage NORM) applied to S4 images under NORM. AUROC [95% CI]:
- TGIF-SDXL: H1_GenImage 0.703 [0.659, 0.748]; H1_ProGAN 0.116; H2_GenImage 0.414; H2_ProGAN 0.201; H3 0.239 [0.188, 0.293].
- SID-synthetic: H1_GenImage 0.612; H1_ProGAN 0.700 (0.6996) [0.668, 0.728]; H2_GenImage 0.675; H2_ProGAN 0.613; H3 0.711 [0.683, 0.739].
- SID-tampered: 0.286-0.580; best H1_ProGAN 0.580 [0.545, 0.615].
- TGIF-SD2sp (control): 0.444-0.565.
- Zero-shot canonical logit, same images: GenImage 0.819 (TGIF-SDXL), 0.696 (SID-synthetic), 0.464 (SID-tampered);
  ProGAN1600 0.807, 0.557, 0.674.
H5: no single head met the criterion on two shortcut subsets; the maximum was one (H1_GenImage on TGIF-SDXL, H3 on SID-synthetic).
Wording note, recorded after the results: Addendum H did not say whether the two subsets had to be met by the same head. Under the
same-head reading H5 is not supported. Under an any-head reading the two subsets are met by different heads. Both readings are
reported; the paper uses the same-head reading because a transfer claim concerns one fitted model.
Heads reverse direction across data sets: H1_ProGAN 0.700 on SID-synthetic but 0.116 on TGIF-SDXL; H3 0.711 vs 0.239. On every
shortcut subset the best zero-shot score is at least as high as the best history-matched head, except SID-synthetic
(H3 0.711 vs Z0 GenImage 0.696, overlapping CIs).

## Addendum I (fixed 2026-12-08, before any S7 model was fitted)
Purpose: a fair comparison of detectors and file properties, both fitted in-distribution (replaces the exploratory note in Result G).
Data: S4 subsets; S4b detector scores (NPR, UnivFD, ForgeLens GenImage/ProGAN1600 native and global: 6 scores); S5 file
properties. Conditions: ORIGINAL and MATCHED. Same logistic head, 5-fold grouped CV within subset (fold = SHA-256(group) mod 5),
group-bootstrap CIs (1,000, seed 2026), paired bootstrap for differences.
Models: F = file properties (non-constant), D = 6 detector scores, F+D = both.
H6: under MATCHED, F+D exceeds F by at least 0.05 AUROC with the paired CI excluding 0 in each shortcut subset (TGIF-SDXL,
SID-synthetic, SID-tampered). Also reported: D under MATCHED vs D under ORIGINAL.

## Result I (S7, 2026-12-08; local, from S4b scores and S5 features)
The F-model values reproduce Result G exactly. Under MATCHED, AUROC [95% CI]:
- TGIF-SDXL: F 0.804; D 0.939 [0.916, 0.962]; F+D 0.958; F+D minus F 0.154 [0.120, 0.186].
- SID-tampered: F 0.603; D 0.730 [0.702, 0.758]; F+D 0.760; F+D minus F 0.157 [0.123, 0.189].
- SID-synthetic: F 0.889; D 0.761 [0.735, 0.787]; F+D 0.914; F+D minus F 0.025 [0.014, 0.035].
- Control TGIF-SD2sp: F 0.532; D 0.638; F+D minus F 0.113 [0.061, 0.168].
H6 not supported as stated: it is met for TGIF-SDXL and SID-tampered, but not for SID-synthetic (+0.025).
Under ORIGINAL, F >= 0.984 in all three shortcut subsets. F+D minus F there: 0.000 (SID-synthetic), 0.000 (SID-tampered), 0.013 (TGIF-SDXL).
Under MATCHED, D falls below F only on SID-synthetic (-0.128 [-0.158, -0.098]). Result G's exploratory comparison
(fitted baseline vs zero-shot detectors) is superseded by this one.

## Addendum J (fixed 2026-12-08, before any S4c score was computed)
Sensitivity of the MATCHED result to the JPEG quality: MATCHED_Q75 and MATCHED_Q95 (same crop and 512 px resize, JPEG q75 or q95,
4:2:0), same images, detectors and paired bootstrap as Addendum E. Reported for every detector x subset as the AUROC drop from
ORIGINAL. Decision rule: the RQ2 conclusion is called stable if every cell with a MATCHED drop >= 0.1 also shows a drop >= 0.1 at
both q75 and q95.

## Result J (S4c, 2026-12-08; matched rows reproduce Result E exactly)
AUROC drop from ORIGINAL at q90 / q75 / q95 for the six cells with a q90 drop >= 0.1 (95% CI lower bound in brackets):
- SID-synthetic NPR: 0.576 / 0.502 [0.469] / 0.558 [0.525]
- SID-synthetic FL-GenImage: 0.238 / 0.325 [0.295] / 0.252 [0.223]
- SID-synthetic FL-ProGAN: 0.372 / 0.449 [0.414] / 0.385 [0.352]
- SID-tampered UnivFD: 0.115 / 0.124 [0.100] / 0.115 [0.091]
- SID-tampered FL-ProGAN: 0.122 / 0.115 [0.083] / 0.135 [0.102]
- TGIF-SDXL FL-GenImage: 0.215 / 0.263 [0.223] / 0.131 [0.097]
Rule met: all six cells drop >= 0.1 at both q75 and q95, so the RQ2 conclusion is stable.
Other cells: TGIF-SDXL NPR drops 0.247 [0.190] at q75, against -0.015 at q90 and -0.027 at q95. Control TGIF-SD2sp: all drops <= 0.053.

## Addendum K (fixed 2026-12-09, before any B-Free score was computed)
B-Free (Guillaro et al., CVPR 2025; official code, weights BFREE_dino2reg4). The grip.unina.it server is unreachable, so the
weights come from the Internet Archive copy of the official URL (snapshot 20260311035529). They are used only if the zip's MD5
equals the one published in the official README (f3f53fa647848b16cf81c913f148a198). Inference follows the official
main_bfree.py: full image, model's 5-crop wrapper, the one logit as score.
Data and conditions: the S4 images under ORIGINAL, MATCHED, FORMAT, RESIZE, MATCHED_Q75 and MATCHED_Q95.
Analysis: B-Free is added as a fifth primary detector, with the decision rules of Addenda E (H2'), F (format/resize
attribution) and J (stability). Results are reported both with and without B-Free so that the earlier verdicts stay traceable.

## Result K (S8 B-Free, runs of Dec 10, 11 and 15; weights MD5 matched; 3,686 images x 6 conditions, 0 errors; manifest identical to S4)
B-Free AUROC on ORIGINAL files, then the drop under MATCHED / FORMAT / RESIZE / q75 / q95 [95% CI of each drop]:
- SID-synthetic: 0.951; drops 0.404 [0.374, 0.433] / 0.020 [0.015, 0.025] / 0.353 [0.324, 0.380] / 0.391 / 0.386
- SID-tampered: 0.933; drops 0.143 [0.123, 0.166] / 0.012 / 0.114 [0.097, 0.134] / 0.167 / 0.131
- TGIF-SDXL: 0.999; drops 0.025 / 0.000 / 0.014 / 0.051 / 0.019
- TGIF-SD2sp (control): 0.901; drops 0.107 [0.070, 0.144] / -0.014 / 0.099 [0.064, 0.136] / 0.130 / 0.107
Addendum E (H2') with B-Free as a fifth primary detector: SID-synthetic 4/5 drops >= 0.1; SID-tampered 3/5; TGIF-SDXL 1/5. The verdicts are unchanged.
The control subset also drops >= 0.1 for B-Free.
Addendum F attribution: both B-Free cells (SID-synthetic, SID-tampered) are resize-driven (FORMAT < 0.1, RESIZE >= 0.1 with CI excluding 0;
SID-tampered RESIZE 0.114, lower bound 0.097). H2F recount over 8 qualifying cells: 3 format-only + 1 both + 2 resize + 2 neither.
The strict reading gives 3/8 (not supported); counting "both" gives 4/8 (exactly half). Both readings are reported.
Addendum J: the B-Free cells drop >= 0.1 at q75 and q95, so the result is stable.
Exploratory (Addendum I not extended to B-Free in advance): with B-Free added to D under MATCHED, F+D minus F is 0.025 (SID-synthetic),
0.259 (SID-tampered), 0.188 (TGIF-SDXL) and 0.329 (TGIF-SD2sp).

## Addendum L (2026-12-15, reporting analyses added after external review; no new model fitting or detector scoring)
1. FraudBench pooled AUROC intervals recomputed with source groups resampled jointly across all held-out runs (1,000 resamples,
   seed 2026; predictions fixed), replacing resampling of groups within each run.
2. Macro-average AUROC over the six held-out generators reported beside pooled AUROC, with the same joint bootstrap.
3. Transmission subset: original-file AUROC recomputed on exactly the images of the transmission subset.
4. Transfer criterion: outcome reported at AUROC thresholds 0.60 and 0.65 in addition to the predefined 0.70.
All four are labeled exploratory reporting analyses. Script: analysis/a8_joint_bootstrap_macro.py.

## Addendum M (2026-12-22, written before any of the analyses below were run; prompted by pre-submission review)
1. FraudBench file properties after normalization and history matching (CPU). Every FraudBench image is re-created with the
   exact FB2c/FB2d operations (EXIF transpose, longest side 1,024 px Lanczos, JPEG q90 4:2:0; fakes first 1,600 px q75 for history
   matching). File properties are measured on the encoded bytes. The FraudBench file-property classifier (log bytes, log pixel count,
   aspect ratio; quality, format and EXIF are constant after normalization and are dropped) and an extended set adding JPEG-grid
   blockiness and log Laplacian variance are evaluated with the leave-one-generator-out folds of Result B, pooled and macro-average
   AUROC, joint group bootstrap (1,000 resamples, seed 2026). T1 and T2.
2. UnivFD, NPR and B-Free on all FraudBench images (Colab, S10 part B), original, normalized and history-matched (real images use the
   normalized file in the history-matched condition, as in FB2d). Zero-shot pooled and macro-average AUROC per condition with the
   joint bootstrap, so that every detector of the study is evaluated on FraudBench.
3. TGIF detector subsets redrawn (S10 part A). The earlier subsets took the first 600 fakes in archive order, which covers 3-4 of 13
   COCO object categories. New rule: the 600 SDXL-fr and 600 SD2-sp fakes with the smallest SHA-256(file name); authentic images
   unchanged (all 343 size-matched per subset). All TGIF detector analyses (Addenda E, F, G, I, J, K and the TGIF part of H) are
   recomputed with the same decision rules and replace the archive-order results in the main text; the archive-order results are
   kept in the supplement. SID-Set subsets (hash-sampled) are unchanged.
Scripts: code/10_tgif_resample_fraudbench_detectors.py; analysis/a10_*.py (written after this addendum).

## Result M (2026-12-23)
- Execution. S10 part A and S11 ran on Colab T4 (log in data/s10/log.txt). S10 part B ran on Kaggle (two T4 GPUs, images split
  by image_id mod 2; the shard patch is recorded in data/s10b/s10_sharded.py) after a first Colab run was stopped by the GPU usage
  limit at 7,670 of 7,928 images and lost. All 21,784 FraudBench scorings completed without errors.
- M1 (analysis/a10). T1 file-property classifier: original 0.995; normalized 0.591 (0.552-0.630); history-matched 0.592
  (0.553-0.631). File size alone 0.559 and 0.561; extended set 0.589 and 0.612. T2 between 0.47 and 0.51 (results/results_m1.csv).
- M2 (analysis/a13). T1 pooled AUROC, original / normalized / history-matched: NPR 0.949 / 0.714 / 0.564; UnivFD 0.457 / 0.422 /
  0.388; B-Free 0.623 / 0.558 / 0.550. T2: NPR 0.935 / 0.682 / 0.531; UnivFD 0.618 / 0.628 / 0.596; B-Free 0.662 / 0.653 / 0.648
  (results/results_m2.csv).
- M3 (analysis/a11, a12; then a4-a7 and figures/v3_figs.py with RP_ROOT=data/m3). The hash-drawn subsets cover all 13 COCO
  categories per type. SID-Set results reproduce exactly. Every decision of Addenda E-K keeps its outcome: Table 6 has the same
  eight cases and classifications (TGIF SDXL-fr ForgeLens GenImage 0.995 -> 0.781, format-sensitive); H4 not supported (matched
  file-property AUROC 0.788 for SDXL-fr); H6 met for SDXL-fr (0.181, 0.153-0.208) and SID-tampered (0.157); no transfer head met the
  criterion (H1 GenImage 0.723 on SDXL-fr, 0.612 on SID-synthetic, 0.286 on SID-tampered). Deviation: the archive-order results are
  kept in results/archive_order/ rather than in the supplement.
