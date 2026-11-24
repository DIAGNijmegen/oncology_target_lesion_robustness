import pandas as pd
import numpy as np


def _mode_or_na(series):
    mode = series.mode()
    return mode.iloc[0] if len(mode) else pd.NA


def _merge_tb_outcome(recist_results_df, eligibility_df):
    bad_patients = eligibility_df.groupby("patient_id")["tb_outcome"].nunique()
    if (bad_patients > 1).any():
        raise ValueError("Conflicting tb_outcome values for at least one patient_id.")

    agg_kwargs = {
        "tb_outcome": ("tb_outcome", "first"),
    }
    if "mixed_response" in eligibility_df.columns:
        agg_kwargs["mixed_response"] = ("mixed_response", "first")

    eligibility_patient = eligibility_df.groupby("patient_id", as_index=False).agg(
        **agg_kwargs
    )
    return recist_results_df.merge(eligibility_patient, on="patient_id", how="left")


def _proportion_confidence_interval(successes, n, alpha=0.05):
    if n == 0:
        return np.nan, np.nan

    p = successes / n
    se = np.sqrt(p * (1 - p) / n)
    z = 1.96
    return max(p - z * se, 0), min(p + z * se, 1)


def _add_modal_accuracy_flags(patient_accuracy):
    patient_accuracy["modal_accuracy_vol_4cat"] = (
        patient_accuracy["modal_pred_vol_4cat"] == patient_accuracy["tb_outcome"]
    )
    patient_accuracy["modal_accuracy_diam_4cat"] = (
        patient_accuracy["modal_pred_diam_4cat"] == patient_accuracy["tb_outcome"]
    )
    return patient_accuracy


def _accuracy_summary(patient_accuracy, alpha=0.05):
    n_patients = len(patient_accuracy)
    accuracy_vol = patient_accuracy["modal_accuracy_vol_4cat"].mean()
    accuracy_diam = patient_accuracy["modal_accuracy_diam_4cat"].mean()

    vol_successes = patient_accuracy["modal_accuracy_vol_4cat"].sum()
    diam_successes = patient_accuracy["modal_accuracy_diam_4cat"].sum()
    ci_vol_lower, ci_vol_upper = _proportion_confidence_interval(
        vol_successes, n_patients, alpha=alpha
    )
    ci_diam_lower, ci_diam_upper = _proportion_confidence_interval(
        diam_successes, n_patients, alpha=alpha
    )

    return pd.DataFrame(
        [
            {
                "n_patients": n_patients,
                "accuracy_vol_4cat": accuracy_vol,
                "ci_vol_4cat_lower": ci_vol_lower,
                "ci_vol_4cat_upper": ci_vol_upper,
                "accuracy_diam_4cat": accuracy_diam,
                "ci_diam_4cat_lower": ci_diam_lower,
                "ci_diam_4cat_upper": ci_diam_upper,
            }
        ]
    )


def _count_patient_combinations(recist_results_df):
    return recist_results_df.groupby("patient_id").size().rename("n_combinations")


def compute_modal_predictions(recist_results_df):
    """
    Compute patient-level modal RECIST predictions for volumetric and diametric outcomes.
    """
    return recist_results_df.groupby("patient_id", as_index=False).agg(
        modal_pred_vol_4cat=("recist_vol", _mode_or_na),
        modal_pred_diam_4cat=("recist_diam", _mode_or_na),
    )


def compute_modal_accuracy(recist_results_df, eligibility_df, alpha=0.05):
    """
    Compute modal accuracy for each patient and a summary confidence interval.

    Accuracy is the fraction of patients whose modal RECIST prediction matches tb_outcome.

    Parameters
    ----------
    recist_results_df : pd.DataFrame
        Must contain 'patient_id', 'recist_vol', and 'recist_diam'.
    eligibility_df : pd.DataFrame
        Must contain 'patient_id' and 'tb_outcome'.
    alpha : float
        Significance level for the confidence interval.

    Returns
    -------
    tuple
        patient_accuracy_df, accuracy_summary_df
    """
    patient_modal = compute_modal_predictions(recist_results_df)
    patient_accuracy = _merge_tb_outcome(patient_modal, eligibility_df)
    patient_accuracy = _add_modal_accuracy_flags(patient_accuracy)
    accuracy_summary = _accuracy_summary(patient_accuracy, alpha=alpha)
    return patient_accuracy, accuracy_summary


def pairwise_agreement_probability(series):
    """
    Compute the probability that two randomly selected outcomes from the same patient agree.
    """
    counts = series.value_counts(dropna=True)
    n = counts.sum()
    if n < 2:
        return 1.0

    p = counts / n
    return np.sum(p**2)


def compute_within_patient_agreement(recist_results_df):
    """
    Compute patient-level within-patient agreement for volumetric and diametric outcomes.

    Agreement is the probability that two random eligible target lesion selections for the
    same patient result in the same RECIST category.

    Returns
    -------
    tuple
        patient_agreement_df, agreement_summary_df
    """
    agreement_vol = (
        recist_results_df.groupby("patient_id")["recist_vol"]
        .apply(pairwise_agreement_probability)
        .rename("agreement_vol_4cat")
    )

    agreement_diam = (
        recist_results_df.groupby("patient_id")["recist_diam"]
        .apply(pairwise_agreement_probability)
        .rename("agreement_diam_4cat")
    )

    patient_agreement = pd.concat([agreement_vol, agreement_diam], axis=1).reset_index()

    agreement_summary = pd.DataFrame(
        [
            {
                "n_patients": len(patient_agreement),
                "agreement_vol_4cat_mean": patient_agreement[
                    "agreement_vol_4cat"
                ].mean(),
                "agreement_vol_4cat_std": patient_agreement["agreement_vol_4cat"].std(
                    ddof=0
                ),
                "agreement_diam_4cat_mean": patient_agreement[
                    "agreement_diam_4cat"
                ].mean(),
                "agreement_diam_4cat_std": patient_agreement["agreement_diam_4cat"].std(
                    ddof=0
                ),
            }
        ]
    )

    return patient_agreement, agreement_summary


def compute_patient_accuracy_and_agreement(
    recist_results_df, eligibility_df, alpha=0.05
):
    """
    Compute patient-level modal accuracy and within-patient agreement together.

    Returns
    -------
    tuple
        merged_patient_df, summary_df
    """
    patient_accuracy, accuracy_summary = compute_modal_accuracy(
        recist_results_df, eligibility_df, alpha=alpha
    )
    patient_agreement, agreement_summary = compute_within_patient_agreement(
        recist_results_df
    )

    patient_summary = pd.concat([accuracy_summary, agreement_summary], axis=1)
    combination_counts = _count_patient_combinations(recist_results_df)
    patient_details = patient_accuracy.merge(
        patient_agreement, on="patient_id", how="left"
    ).merge(combination_counts.reset_index(), on="patient_id", how="left")

    return patient_details, patient_summary


def _melt_recist_long(recist_results_df, include_tb=False, eligibility_df=None):
    """
    Helper to produce a long-form dataframe with columns ['patient_id', 'modality', 'recist_category']
    Optionally includes 'tb_outcome' if `include_tb` is True (requires `eligibility_df`).
    """
    value_vars = ["recist_vol", "recist_diam"]
    if include_tb:
        if eligibility_df is None:
            raise ValueError("eligibility_df must be provided when include_tb is True")
        merged = recist_results_df.merge(
            eligibility_df[["patient_id", "tb_outcome"]],
            on="patient_id",
            how="left",
        )
        df_long = merged.melt(
            id_vars=["patient_id", "tb_outcome"],
            value_vars=value_vars,
            var_name="modality",
            value_name="recist_category",
        )
    else:
        df_long = recist_results_df.melt(
            id_vars=["patient_id"],
            value_vars=value_vars,
            var_name="modality",
            value_name="recist_category",
        )

    df_long["modality"] = df_long["modality"].map(
        {"recist_vol": "Volumetric", "recist_diam": "Diametric"}
    )

    return df_long


def compute_agreement_df(recist_results_df, eligibility_df):
    """
    Compute the patient-level agreement dataframe expected by plotting and confusion utilities.

    This returns the same merged DataFrame that contains modal predictions, tb_outcome,
    accuracy flags, agreement probabilities, combination counts, and percentages of occurrence
    for modal predictions and concordance with tb_outcome.
    """
    patient_details, _ = compute_patient_accuracy_and_agreement(
        recist_results_df,
        eligibility_df,
        alpha=0.05,
    )

    # Add percentage of occurrence for modal predictions
    percent_most_common_df = compute_most_common_categories(recist_results_df)
    patient_details = patient_details.merge(
        percent_most_common_df, on="patient_id", how="left"
    )

    # Add percentage of combinations that match the patient's tb_outcome
    concordance_df = compute_percent_tb_outcome_categories(
        recist_results_df, eligibility_df
    )
    patient_details = patient_details.merge(
        concordance_df, on="patient_id", how="left"
    )

    return patient_details


def compute_most_common_categories(recist_results_df):
    """
    Compute the percent of combinations where the most common RECIST category appears.

    Returns
    -------
    pd.DataFrame
        One row per patient with percent_most_common_vol_4cat and percent_most_common_diam_4cat.
    """
    df_long = _melt_recist_long(recist_results_df)
    df_long = df_long.dropna(subset=["recist_category"])

    most_common = (
        df_long.groupby(["patient_id", "modality"])["recist_category"]
        .value_counts(normalize=True)
        .groupby(level=[0, 1])
        .max()
        .reset_index(name="percent_most_common")
    )

    most_common["percent_most_common"] *= 100
    most_common_wide = most_common.pivot(
        index="patient_id", columns="modality", values="percent_most_common"
    ).reset_index()
    most_common_wide = most_common_wide.rename(
        columns={
            "Volumetric": "percent_most_common_vol_4cat",
            "Diametric": "percent_most_common_diam_4cat",
        }
    )

    return most_common_wide


def compute_percent_tb_outcome_categories(recist_results_df, eligibility_df):
    """
    Compute the percent of combinations where the RECIST category matches tb_outcome.

    Returns
    -------
    pd.DataFrame
        One row per patient with concordance_vol_4cat and concordance_diam_4cat.
    """
    df_long = _melt_recist_long(
        recist_results_df, include_tb=True, eligibility_df=eligibility_df
    )
    df_long = df_long.dropna(subset=["recist_category", "tb_outcome"])
    df_long["match_tb_outcome"] = df_long["recist_category"] == df_long["tb_outcome"]

    concordance = (
        df_long.groupby(["patient_id", "modality"])["match_tb_outcome"]
        .mean()
        .reset_index(name="concordance")
    )
    concordance["concordance"] *= 100

    concordance_wide = concordance.pivot(
        index="patient_id", columns="modality", values="concordance"
    ).reset_index()
    concordance_wide = concordance_wide.rename(
        columns={
            "Volumetric": "concordance_vol_4cat",
            "Diametric": "concordance_diam_4cat",
        }
    )

    return concordance_wide


def _build_confusion_matrix(reference, prediction, categories):
    """Build a confusion matrix for the observed RECIST categories."""
    confusion = pd.crosstab(reference, prediction, dropna=True)
    return confusion.reindex(
        index=[cat for cat in categories if cat in confusion.index],
        columns=[cat for cat in categories if cat in confusion.columns],
        fill_value=0,
    )


def compute_confusion_matrices(agreement_df):
    """
    Compute confusion matrices for modal RECIST predictions versus tb_outcome.

    Parameters
    ----------
    agreement_df : pd.DataFrame
        Must contain 'tb_outcome', 'modal_pred_vol_4cat', and
        'modal_pred_diam_4cat'.

    Returns
    -------
    tuple
        (confusion_vol_counts, confusion_vol_pct, confusion_diam_counts, confusion_diam_pct)
    """
    recist_categories = ["CR", "PR", "SD", "PD"]

    confusion_vol_counts = _build_confusion_matrix(
        agreement_df["tb_outcome"],
        agreement_df["modal_pred_vol_4cat"],
        recist_categories,
    )
    confusion_vol_pct = (
        confusion_vol_counts.div(confusion_vol_counts.sum(axis=1), axis=0) * 100
    )

    confusion_diam_counts = _build_confusion_matrix(
        agreement_df["tb_outcome"],
        agreement_df["modal_pred_diam_4cat"],
        recist_categories,
    )
    confusion_diam_pct = (
        confusion_diam_counts.div(confusion_diam_counts.sum(axis=1), axis=0) * 100
    )

    return (
        confusion_vol_counts,
        confusion_vol_pct,
        confusion_diam_counts,
        confusion_diam_pct,
    )


def accuracy_with_ci(y_true, y_pred, alpha=0.05):
    """
    Compute accuracy and a binomial confidence interval.

    Parameters
    ----------
    y_true : array-like
        True labels.
    y_pred : array-like
        Predicted labels.
    alpha : float
        Significance level (default 0.05 for 95% CI).

    Returns
    -------
    tuple
        (accuracy, ci_lower, ci_upper)
    """
    y_true = np.array(y_true)
    y_pred = np.array(y_pred)

    n = len(y_true)
    if n == 0:
        return np.nan, np.nan, np.nan

    correct = (y_true == y_pred).sum()
    acc = correct / n

    se = np.sqrt(acc * (1 - acc) / n)
    z = 1.96

    ci_lower = max(acc - z * se, 0)
    ci_upper = min(acc + z * se, 1)

    return acc, ci_lower, ci_upper
