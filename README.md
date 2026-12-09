## RECIST target lesion robustness

This repository contains the code used for the article 'Diametric and volumetric RECIST performance in mixed response melanoma patients: investigation of target lesion robustness'.
Analyses can be rerun using 'Analysis.ipynb'.

To be able to run the code, the added dockerfile can be used. More information on docker is provided below. Furthermore, the Longitudinal CT dataset must be placed in this repo too. This dataset can be found [here](https://fdat.uni-tuebingen.de/records/75kj1-64747). Unzip the v2 file, and simply place it in the root directory.

## Utils

**utils/eligibility.py**: Loads per-patient CSV files and builds `eligibility_df`. Computes lesion-level eligibility flags (RECIST diameter thresholds), tumor burden, growth metrics, and mixed response categories.

**utils/lesion_measurements.py**: Image-level computations. Reads segmentation files, measures in-plane long and short axis diameters, and parses voxel spacing.

**utils/recist_calculation.py**: Generates all valid target lesion combinations per patient and computes RECIST outcomes (diametric and volumetric) for each combination, producing `recist_results_df`.

**utils/statistics.py**: Computes patient-level statistics from `recist_results_df`: modal predictions, modal accuracy, within-patient agreement probabilities, and percentage metrics, producing `agreement_df`.

**utils/plotting.py**: Plots confusion matrices, combination histograms, and prints accuracy and agreement summaries.

## Dataframes

The code generates a few dataframes. The columns of these are explained below.

**eligibility_df: lesion level**

- lesion_id: unique identifier for the lesion
- cog_bl: coordinates of lesion in baseline
- cog_backpropagated: backpropagated coordinates of lesion in baseline if it's a new lesion
- img_id_bl: id of the image the lesion was found on bl
- cog_propagated: propagated coordinates of lesion in follow-up
- cog_fu: coordinates of lesion in follow-up
- img_id_fu: id of the image the lesion was found on fu
- lesion_type: type of lesion (e.g., target, non-target)
- topology_class: what happened to lesion (unchanged, disappearing, new, etc.)
- merged_into: lesion_id that the lesion merged into
- volume_bl: volume of baseline lesion
- volume_fu: volume of follow-up lesion
- target_lesion: used as target lesion in original study
- use_for_challenge: used for autopet challenge or not
- linking_unclear: unclear which lesion it connects to
- patient_id: unique identifier for the patient
- long_axis_points_bl: points to measure long axis diameter from
- short_axis_points_bl: points to measure short axis diameter from
- long_axis_points_fu: points to measure long axis diameter from
- short_axis_points_fu: points to measure short axis diameter from
- max_long_diam_bl: long axis in plane diameter
- max_short_diam_bl: short axis in plane diameter
- max_long_diam_fu: long axis in plane diameter
- max_short_diam_fu: short axis in plane diameter
- spacing_bl: full 3D voxel spacing of baseline image
- spacing_fu: full 3D voxel spacing of follow-up image
- eligible: recist eligible using inplane diameters
- eligibility_final: eligibility based on eligible OR target_lesion columns
- eligibility_final_large: recist eligibility based on eligibility_final and 5 largest lesions per organ
- diam_growth: absolute diametric growth
- vol_growth: absolute volumetric growth
- diam_growth_percent: diametric growth in percentage
- vol_growth_percent: volumetric growth in percentage
- tb_bl: baseline full tumor burden
- tb_fu: follow-up full tumor burden
- tb_change_percent: change in full tumor burden
- has_new_lesion: whether patient has a new lesion
- has_large_vol_growth: whether patient has a lesion with large volumetric growth
- override_pd: whether outcome is overridden to PD
- tb_outcome: recist outcome based on full tumor burden
- mixed_response: does patient have mixed response or not

**recist_results_df: combination level**

- patient_id: unique identifier for the patient
- lesion_combo: set of lesion IDs used as target lesions in this combination
- sum_bl_inplane: sum of baseline in-plane diameters for the combination
- sum_fu_inplane: sum of follow-up in-plane diameters for the combination
- pct_change_diam: percentage change in sum of diameters from baseline to follow-up
- sum_bl_vol: sum of baseline volumes for the combination
- sum_fu_vol: sum of follow-up volumes for the combination
- pct_change_vol: percentage change in sum of volumes from baseline to follow-up
- recist_diam: RECIST category based on diametric measurement
- recist_vol: RECIST category based on volumetric measurement
- recist_with_nontarget_diam: diametric RECIST category, overridden to PD if patient has new non-target lesions
- recist_with_nontarget_vol: volumetric RECIST category, overridden to PD if patient has new non-target lesions
- mixed_response: whether patient has a mixed response

**agreement_df: patient level**

- patient_id: unique identifier for the patient
- modal_pred_vol_4cat: modal (most frequent) volumetric RECIST prediction across all combinations
- modal_pred_diam_4cat: modal (most frequent) diametric RECIST prediction across all combinations
- tb_outcome: RECIST outcome based on full tumor burden
- mixed_response: whether patient has a mixed response
- modal_accuracy_vol_4cat: whether the modal volumetric prediction matches tb_outcome
- modal_accuracy_diam_4cat: whether the modal diametric prediction matches tb_outcome
- agreement_vol_4cat: probability that two randomly selected combinations give the same volumetric RECIST category
- agreement_diam_4cat: probability that two randomly selected combinations give the same diametric RECIST category
- n_combinations: number of valid target lesion combinations for the patient
- percent_most_common_diam_4cat: percentage of combinations with the most common diametric RECIST category
- percent_most_common_vol_4cat: percentage of combinations with the most common volumetric RECIST category
- concordance_diam_4cat: percentage of combinations where the diametric RECIST category matches tb_outcome
- concordance_vol_4cat: percentage of combinations where the volumetric RECIST category matches tb_outcome

## Docker

A Dockerfile is included for a reproducible Python environment.

Build the image from the repository root:

```bash
docker build -t lesion-robustness .
```

Run an interactive shell with the project mounted:

```bash
docker run --rm -it -v "$(pwd)":/app -w /app lesion-robustness
```

If you want to launch Jupyter Notebook from the container:

```bash
docker run --rm -it -p 8888:8888 -v "$(pwd)":/app -w /app lesion-robustness jupyter notebook --ip=0.0.0.0 --allow-root --no-browser
```

## Attribution and contact

This research is part of the Oncology Research Group at the Diagnostic Image Analysis Group (DIAG), Radboud University Medical Center ([visit our group page](https://diagnijmegen.nl/research/oncology "https://diagnijmegen.nl/research/oncology")). For questions, please send an email to rianne.weber@radboudumc.nl and alessa.hering@radboudumc.nl.

## License

Copyright 2026 Radboud University Medical Center, Nijmegen, The Netherlands. Licensed under the Apache License 2.0; see [LICENSE](LICENSE).
