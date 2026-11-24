import pandas as pd
import numpy as np

from collections import Counter
from itertools import combinations


def _is_combo_valid(type_counts, max_per_type):
    return all(c <= max_per_type for c in type_counts.values())


def _is_combo_maximal(
    combo_indices, lesion_types, type_counts, max_per_type, max_total
):
    if len(combo_indices) >= max_total:
        return True

    for i, lesion_type in enumerate(lesion_types):
        if i in combo_indices:
            continue
        if type_counts[lesion_type] < max_per_type:
            return False

    return True


def get_all_valid_combinations_maximal(
    df, max_total=5, max_per_type=2, larger_lesions_only=False
):
    """
    Generate all RECIST-valid and RECIST-maximal lesion combinations per patient.

    A combination is kept only if no additional eligible lesion can be added
    without violating:
      - max_total lesions
      - max_per_type lesions per lesion_type

    Parameters
    ----------
    df : pd.DataFrame
        Must contain columns:
        'patient_id', 'lesion_id', 'eligibility_final', 'lesion_type'
    max_total : int
    max_per_type : int
    larger_lesions_only : bool

    Returns
    -------
    dict
        patient_id -> list of tuples of lesion_ids
    """

    result = {}

    if larger_lesions_only:
        column = "eligibility_final_large"
    else:
        column = "eligibility_final"

    for patient_id, patient_df in df.groupby("patient_id"):
        patient_df = patient_df[patient_df[column]]
        if patient_df.empty:
            result[patient_id] = []
            continue

        lesion_ids = patient_df["lesion_id"].tolist()
        lesion_types = patient_df["lesion_type"].tolist()
        n = len(lesion_ids)

        valid_combos = []

        for r in range(1, min(max_total, n) + 1):
            for combo_indices in combinations(range(n), r):
                combo_types = [lesion_types[i] for i in combo_indices]
                type_counts = Counter(combo_types)

                if not _is_combo_valid(type_counts, max_per_type):
                    continue

                if _is_combo_maximal(
                    combo_indices, lesion_types, type_counts, max_per_type, max_total
                ):
                    valid_combos.append(tuple(lesion_ids[i] for i in combo_indices))

        result[patient_id] = valid_combos

    return result


def get_recist_diameter(row, timepoint="bl", dimension="diam"):
    """
    Returns the RECIST-compliant in-plane diameter for a lesion.
    timepoint: "bl" or "fu", dimension: "diam" or "vol".
    """
    if dimension == "diam":
        side = (
            "short"
            if str(row.get("lesion_type", "")).lower() == "lymph node"
            else "long"
        )
        field = f"max_{side}_diam_{timepoint}"
        return row.get(field, np.nan)
    if dimension == "vol":
        return row.get("volume_bl" if timepoint == "bl" else "volume_fu", np.nan)


def _safe_sum(value):
    return 0.0 if pd.isna(value) else value


def _percent_change(current, baseline):
    return np.nan if baseline == 0 else (current - baseline) / baseline * 100.0


def _is_complete_response_target(row):
    if row is None:
        return False

    if str(row.get("lesion_type", "")).lower() == "lymph node":
        fu_diameter = row.get("max_short_diam_fu", np.nan)
        return not pd.isna(fu_diameter) and fu_diameter <= 10

    fu_diameter = row.get("max_long_diam_fu", np.nan)
    return not pd.isna(fu_diameter) and fu_diameter == 0


def _recist_diameter_category(
    sum_fu_diam, pct_change_diam, sum_bl_diam, complete_response
):
    if complete_response:
        return "CR"
    if pct_change_diam <= -30:
        return "PR"
    if pct_change_diam >= 20 and (sum_fu_diam - sum_bl_diam) >= 5:
        return "PD"
    return "SD"


def _recist_volume_category(sum_fu_vol, pct_change_vol, complete_response):
    if complete_response:
        return "CR"
    if pct_change_vol <= -65:
        return "PR"
    if pct_change_vol >= 73:
        return "PD"
    return "SD"


def _resolve_fu_lesion_id(row):
    return row["lesion_id"] if pd.isna(row["merged_into"]) else row["merged_into"]


def recist_for_combinations_inplane_with_topology(df, combos_dict):
    """
    Compute RECIST for all combinations using in-plane diameters,
    corrects for merging lesions so FU diameters are counted only once,
    and also computes RECIST including newly appearing non-target lesions
    using the 'topology_class' column.

    df must contain:
        'patient_id', 'lesion_id', 'lesion_type',
        'max_long_diam_bl', 'max_short_diam_bl',
        'max_long_diam_fu', 'max_short_diam_fu',
        'volume_bl', 'volume_fu',
        'merged_into', 'topology_class'
    """
    results = []

    for patient_id, combos in combos_dict.items():
        patient_df = df[df["patient_id"] == patient_id]
        if patient_df.empty:
            continue

        # Quick lookup by lesion_id to avoid repeated DataFrame slicing
        rows_by_id = {int(r["lesion_id"]): r for _, r in patient_df.iterrows()}

        new_lesions_ids = set(
            int(x)
            for x in patient_df.loc[
                patient_df["topology_class"] == "NEWLYAPPEARING", "lesion_id"
            ].values
            if not pd.isna(x)
        )

        patient_metadata = {}
        if "mixed_response" in patient_df.columns:
            patient_metadata["mixed_response"] = bool(
                patient_df["mixed_response"].iloc[0]
            )

        for combo in combos:
            sum_bl_diam = 0.0
            sum_fu_diam = 0.0
            sum_bl_vol = 0.0
            sum_fu_vol = 0.0
            fu_target_rows = []

            seen_merged = set()

            for lesion_id in combo:
                lesion_id_int = int(lesion_id)
                row = rows_by_id.get(lesion_id_int)
                if row is None:
                    continue

                # ---- baseline ----
                sum_bl_diam += _safe_sum(
                    get_recist_diameter(row, timepoint="bl", dimension="diam")
                )
                sum_bl_vol += _safe_sum(
                    get_recist_diameter(row, timepoint="bl", dimension="vol")
                )

                # ---- follow-up ----
                fu_id_raw = row.get("merged_into")
                fu_lesion_id = (
                    int(fu_id_raw) if (not pd.isna(fu_id_raw)) else lesion_id_int
                )

                if fu_lesion_id in seen_merged:
                    continue
                seen_merged.add(fu_lesion_id)

                fu_row = rows_by_id.get(int(fu_lesion_id))
                if fu_row is not None:
                    fu_target_rows.append(fu_row)
                    sum_fu_diam += _safe_sum(
                        get_recist_diameter(fu_row, timepoint="fu", dimension="diam")
                    )
                    sum_fu_vol += _safe_sum(
                        get_recist_diameter(fu_row, timepoint="fu", dimension="vol")
                    )

            complete_response = bool(
                fu_target_rows
                and all(_is_complete_response_target(row) for row in fu_target_rows)
            )

            # ---- percent change ----
            pct_change_diam = _percent_change(sum_fu_diam, sum_bl_diam)
            pct_change_vol = _percent_change(sum_fu_vol, sum_bl_vol)

            recist_diam = _recist_diameter_category(
                sum_fu_diam, pct_change_diam, sum_bl_diam, complete_response
            )
            recist_vol = _recist_volume_category(
                sum_fu_vol, pct_change_vol, complete_response
            )

            # ---- RECIST including newly appearing non-target lesions ----
            # If any NEWLYAPPEARING lesion exists in this patient outside the combo → PD
            has_new_nontarget = len(new_lesions_ids - set(combo)) > 0
            recist_with_nontarget_diam = "PD" if has_new_nontarget else recist_diam
            recist_with_nontarget_vol = "PD" if has_new_nontarget else recist_vol

            record = {
                "patient_id": patient_id,
                "lesion_combo": combo,
                "sum_bl_inplane": sum_bl_diam,
                "sum_fu_inplane": sum_fu_diam,
                "pct_change_diam": pct_change_diam,
                "sum_bl_vol": sum_bl_vol,
                "sum_fu_vol": sum_fu_vol,
                "pct_change_vol": pct_change_vol,
                "recist_diam": recist_diam,
                "recist_vol": recist_vol,
                "recist_with_nontarget_diam": recist_with_nontarget_diam,
                "recist_with_nontarget_vol": recist_with_nontarget_vol,
            }
            record.update(patient_metadata)
            results.append(record)

    return pd.DataFrame(results)
