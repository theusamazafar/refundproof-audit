# Auditing file-property bias in AI-generated and manipulated image detection benchmarks

Code, image manifests and the dated analysis plan for the manuscript "Auditing file-property bias in AI-generated and manipulated image detection benchmarks".

## Contents
- `plan/ANALYSIS_PLAN.md`: hypotheses and decision rules (Addenda A to L), each written before the corresponding data were analysed, followed by the dated results. Exploratory analyses are marked.
- `code/`: data acquisition, feature extraction and detector scoring. Scripts 01 to 03 run on Kaggle (GPU T4) and need a Hugging Face token stored as the Kaggle secret `HF_TOKEN`. Scripts 04 to 09 run on Google Colab (`RP_OUT` sets the working folder, default `/content`).
- `analysis/`: analyses run on the outputs of the code scripts (paths at the top of each file).
- `manifests/`: the exact images used. `fraudbench_evaluation_set.csv` lists FraudBench image identifiers (Hugging Face revision 27d94c1a). `tgif_sid_detector_subsets.csv` lists the 3,686 TGIF and SID-Set files of the detector analyses with subset, class and group.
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
- `results_tgif.csv`: TGIF file-property analysis. SID-Set file-property values (Result D) were transcribed from the run log, as recorded in the plan.
- `results_s4b.csv`, `results_s8.csv`: detector controls (Addenda E, F, J, K).
- `results_s5.csv`: file properties on original and matched files (Addendum G).
- `results_s6.csv`: transfer of FraudBench heads (Addendum H).
- `results_s7.csv`, `results_s7_with_bfree.csv`: incremental AUROC (Addendum I).
Figure scripts read these files; paths at the top of each script point to the local layout used for the manuscript.
