# Auditing file-property bias in AI-generated and manipulated image detection benchmarks

Code, image manifests and the dated analysis plan for the manuscript "Auditing file-property bias in AI-generated and manipulated image detection benchmarks".

## Contents
- `plan/ANALYSIS_PLAN.md`: hypotheses and decision rules (Addenda A to L), each written before the corresponding data were analysed, followed by the dated results. Exploratory analyses are marked.
- `code/`: data acquisition, feature extraction and detector scoring. Scripts 01 to 03 run on Kaggle (GPU T4) and need a Hugging Face token stored as the Kaggle secret `HF_TOKEN`. Scripts 04 to 09 run on Google Colab (`RP_OUT` sets the working folder, default `/content`).
- `analysis/`: analyses run on the outputs of the code scripts. Inputs are read from `data/` (override with the environment variable `RP_ROOT`).
- `data/` (unpack with `cat archive/data.tar.xz.part* | tar -xJ`): intermediate outputs of the code scripts used by the analyses: detector scores and features, file-property features, out-of-fold predictions and fold assignments. Large prediction files are xz-compressed. Addendum M inputs and outputs (`data/s10`, `data/s10b`, `data/m3`, `data/s6`, `data/fb2/out_m`, `data/fbm`): `cat archive/data_m.tar.xz.part* | tar -xJ`.
- `manifests/`: the exact images used. `fraudbench_evaluation_set.csv` lists FraudBench image identifiers (Hugging Face revision 27d94c1a). `tgif_sid_detector_subsets.csv` lists the TGIF and SID-Set files of the detector analyses with subset, class and group: 4,286 evaluation records representing 3,686 unique files, since the 600 SID-Set real images serve as negatives for both the synthetic and tampered subsets. `sid_file_property_set_sha256.csv` gives the SHA-256 of each of the 30,000 SID-Set images in the file-property analysis.
- `figures/`: scripts, sources and data for Figures 1 to 4.
- `results/`: result tables behind every number in the manuscript and supplementary material.

## Data sources
- FraudBench: https://huggingface.co/datasets/TristanYan/FraudBench (revision 27d94c1a)
- TGIF test split: public share of the dataset authors (CC BY-SA 4.0)
- SID-Set validation split: https://huggingface.co/datasets/saberzl/SID_Set (CC BY 4.0)

## Detectors
ForgeLens (official repository, GenImage and ProGAN1600 checkpoints), UnivFD, NPR, TruFor and B-Free, each with the weights published by its authors. Licences of the detectors apply to their weights; B-Free and TruFor weights are for non-commercial research use.

## Protocol in brief
A. File-property baseline under grouped leave-one-generator-out evaluation (feature sets per benchmark in Table S8).
B. Detector scores on original files and under controlled re-encodings: format only, resize only (center crop and 512 px resize), and matched (crop, 512 px, JPEG q90; q75 and q95 as sensitivity checks).
C. Incremental AUROC of detector scores over the file-property baseline on identical folds of matched files.
D. Transfer of heads fitted on approximately history-matched FraudBench data to held-out generators, TGIF and SID-Set.

All AUROCs carry 95% group-bootstrap confidence intervals (1,000 resamples, seed 2026). On FraudBench, source groups are resampled jointly across held-out runs (analysis/a8).

## Results files
- `fraudbench_fb2b_results.csv`, `fraudbench_fb2c_results.csv`, `fraudbench_fb2d_results.csv`: FraudBench original, normalized and history-matched analyses (Addenda A and B).
- `fraudbench_joint_bootstrap_macro.csv`: pooled and macro-average AUROC with joint group bootstrap (Addendum L).
- `results_tgif.csv`, `results_sid.csv`: TGIF and SID-Set file-property analyses.
- `results_f_TGIF.csv`, `results_f_SID.csv`: pooled and macro-average AUROC with joint group bootstrap for TGIF and SID-Set (Addendum L).
- `results_s4b.csv`, `results_s8.csv`: detector controls (Addenda E, F, J, K).
- `results_s5.csv`: file properties on original and matched files (Addendum G).
- `results_s6.csv`: transfer of FraudBench heads (Addendum H).
- `results_s7.csv`, `results_s7_with_bfree.csv`: incremental AUROC (Addendum I).
- `results_m1.csv`, `results_m2.csv`: Addendum M1 and M2. The TGIF rows of `results_s4b.csv`, `results_s6.csv`, `results_s7*.csv` and `results_s8.csv` use the hash-drawn subsets of Addendum M3; the earlier archive-order results are in `results/archive_order/`.


## Execution order
| Step | Script | Environment | Output folder in `data/` |
| --- | --- | --- | --- |
| 1 | `code/01_fraudbench_fb2b.py`, `02_fraudbench_fb2c_norm.py`, `03_fraudbench_fb2d_hist.py` | Kaggle | `fb2/raw/RefundProof_FB2b`, `fb2c/raw/RefundProof_FB2c`, `fb2d_in/RefundProof_FB2d` |
| 2 | `analysis/a1_fb2b.py`, `a2_fb2c.py`, `a3_fb2d.py` (arguments: input folder, output folder) | Local | `fb2/out`, `fb2/out_c`, `fb2/out_d` |
| 3 | `code/04_tgif_file_properties.py`, `05b_sid_file_properties_rerun.py` | Colab | `s3a/RefundProof_S3a`, `sid` |
| 4 | `code/06_detectors_controls.py`, `07_matched_file_properties.py`, `09_bfree_controls.py` | Colab | `s4b/RefundProof_S4`, `s5/RefundProof_S5`, `s8/*/RefundProof_S8` |
| 5 | `code/08_transfer_features.py`, then `analysis/a4_transfer.py` | Colab, local | `fb2c`, `fb2d_in` |
| 6 | `analysis/a5` to `a7` | Local | `s6`, `s8` |
| 7 | `analysis/a8_joint_bootstrap_macro.py`; `a9_joint_bootstrap_tgif_sid.py <predictions> <name>` | Local | `fb2/out_e`, `fb2/out_f` |
| 8 | `code/10_tgif_resample_fraudbench_detectors.py` (part A), `code/11_tgif_resample_transfer_features.py` | Colab | `s10` |
| 9 | `code/10_tgif_resample_fraudbench_detectors.py` (part B, two shards; patch in `data/s10b/s10_sharded.py`) | Kaggle | `s10b` |
| 10 | `analysis/a10_fraudbench_props_norm_hist.py` (Addendum M1), `a13_fraudbench_other_detectors.py` (M2) | Local | `fb2/out_m`, `s10b` |
| 11 | `analysis/a11_build_m3_inputs.py`, then with `RP_ROOT=data/m3`: `a12_detector_controls_m3.py`, `a4_transfer.py data/m3/s6in/RefundProof_S6 data/m3/s6out`, `a5` to `a7` (Addendum M3) | Local | `m3` |
| 12 | `figures/v3_figs.py` with `RP_ROOT=data/m3` (figures of the manuscript) | Local | `m3/figs/v3` |
