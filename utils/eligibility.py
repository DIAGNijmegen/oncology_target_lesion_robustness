import os
import pandas as pd
import numpy as np
from utils.lesion_measurements import read_and_calculate_diameters


def create_dataframe_from_csvs(path):
    """
    Concatenate all CSV files in the given directory into one big dataframe.
    """

    all_files = [f for f in os.listdir(path) if f.endswith(".csv")]
    df_list = []
    for file in all_files:
        df = pd.read_csv(os.path.join(path, file))
        df["patient_id"] = file.replace(".csv", "")
        df_list.append(df)
    big_df = pd.concat(df_list, ignore_index=True)
    return big_df


def calculate_eligibility_flags(
    lesion_type,
    long_axis_diam,
    short_axis_diam,
    longaxmax=10.0,
    shortaxmax=15.0,
):
    """
    Determine eligibility of a lesion based on its type and long and short axis diameters.
    """

    if lesion_type == "lymph node":
        return short_axis_diam >= shortaxmax
    return long_axis_diam >= longaxmax


def diameters_and_eligibility(df):
    """
    Calculate baseline and follow-up lesions' long and short axis diameters, and calculate
    target lesion eligibility of the baseline lesions.
    """

    for index, row in df.iterrows():
        patient_id = row["patient_id"]
        topology = str(row.get("topology_class", "")).upper()

        # Initialize columns with default values
        df.at[index, "long_axis_points_bl"] = None
        df.at[index, "short_axis_points_bl"] = None
        df.at[index, "long_axis_points_fu"] = None
        df.at[index, "short_axis_points_fu"] = None
        df.at[index, "max_long_diam_bl"] = np.nan
        df.at[index, "max_short_diam_bl"] = np.nan
        df.at[index, "max_long_diam_fu"] = np.nan
        df.at[index, "max_short_diam_fu"] = np.nan
        df.at[index, "spacing_bl"] = None
        df.at[index, "spacing_fu"] = None
        df.at[index, "eligible"] = False

        # Baseline calculations
        img_id_bl = "0" + str(row["img_id_bl"])
        mask_path_bl = os.path.join(
            "Longitudinal_CT_v2/inputsTr/",
            f"{patient_id}_BL_mask_{img_id_bl}.nii.gz",
        )

        # if there is no baseline lesion or no mask, it is not eligible by default
        if pd.isna(row["cog_bl"]) or not os.path.exists(mask_path_bl):
            pass
        else:
            lesion_id_bl = int(row["lesion_id"])
            (
                max_long_diam_bl,
                max_short_diam_bl,
                long_axis_points_bl,
                short_axis_points_bl,
                spacing_bl,
            ) = read_and_calculate_diameters(mask_path_bl, lesion_id_bl)

            # determine eligibility based on lesion type
            is_eligible = calculate_eligibility_flags(
                row["lesion_type"].lower(),
                max_long_diam_bl,
                max_short_diam_bl,
            )

            df.at[index, "long_axis_points_bl"] = long_axis_points_bl
            df.at[index, "short_axis_points_bl"] = short_axis_points_bl
            df.at[index, "max_long_diam_bl"] = max_long_diam_bl
            df.at[index, "max_short_diam_bl"] = max_short_diam_bl
            df.at[index, "spacing_bl"] = spacing_bl
            df.at[index, "eligible"] = is_eligible

        if topology == "NEWLYAPPEARING":
            df.at[index, "max_long_diam_bl"] = 0.0
            df.at[index, "max_short_diam_bl"] = 0.0
            df.at[index, "long_axis_points_bl"] = None
            df.at[index, "short_axis_points_bl"] = None
            df.at[index, "spacing_bl"] = None
            df.at[index, "eligible"] = False
            df.at[index, "volume_bl"] = 0.0

        # Follow-up calculation
        img_id_fu = "0" + str(row["img_id_fu"])
        mask_path_fu = os.path.join(
            "Longitudinal_CT_v2/targetsTr/",
            f"{patient_id}_FU_mask_{img_id_fu}.nii.gz",
        )

        # if there is no follow-up lesion, handle disappearing lesions explicitly
        if pd.isna(row["cog_fu"]) or not os.path.exists(mask_path_fu):
            if topology == "DISAPPEARING":
                df.at[index, "max_long_diam_fu"] = 0.0
                df.at[index, "max_short_diam_fu"] = 0.0
                df.at[index, "long_axis_points_fu"] = None
                df.at[index, "short_axis_points_fu"] = None
                df.at[index, "spacing_fu"] = None
                df.at[index, "volume_fu"] = 0.0
            continue

        # use the lesion_id column to find the specific lesion in the mask
        if not pd.isna(row["merged_into"]):
            lesion_id_fu = int(row["merged_into"])
        else:
            lesion_id_fu = int(row["lesion_id"])

        (
            max_long_diam_fu,
            max_short_diam_fu,
            long_axis_points_fu,
            short_axis_points_fu,
            spacing_fu,
        ) = read_and_calculate_diameters(mask_path_fu, lesion_id_fu)

        df.at[index, "max_long_diam_fu"] = max_long_diam_fu
        df.at[index, "max_short_diam_fu"] = max_short_diam_fu
        df.at[index, "long_axis_points_fu"] = long_axis_points_fu
        df.at[index, "short_axis_points_fu"] = short_axis_points_fu
        df.at[index, "spacing_fu"] = spacing_fu

    return df


def finalize_eligibility(df, top_n=5):
    """
    Set final eligibility flags and exclude patients without eligible lesions.
    """
    df["eligibility_final"] = df["eligible"] | df["target_lesion"]
    has_eligible_lesion = df.groupby("patient_id")["eligibility_final"].transform("any")
    df = df.loc[has_eligible_lesion].copy()
    df["eligibility_final_large"] = df.apply(
        lambda row: determine_eligibility_final_large(df, row, top_n=top_n), axis=1
    )
    return df


def calculate_response_measures(df):
    """
    Add growth, tumor burden, and mixed response metrics.
    """
    df["diam_growth"] = df.apply(calculate_diam_growth, axis=1)
    df["vol_growth"] = df.apply(calculate_vol_growth, axis=1)

    def compute_diam_growth_percent(row):
        topology = str(row.get("topology_class", "")).upper()
        if topology == "NEWLYAPPEARING":
            return 100.0
        if topology == "DISAPPEARING":
            return -100.0

        if row["lesion_type"].lower() == "lymph node":
            baseline = row.get("max_short_diam_bl", np.nan)
        else:
            baseline = row.get("max_long_diam_bl", np.nan)

        if (
            pd.isna(row.get("diam_growth", np.nan))
            or pd.isna(baseline)
            or baseline == 0
        ):
            return np.nan

        return (row["diam_growth"] / baseline) * 100.0

    def compute_vol_growth_percent(row):
        topology = str(row.get("topology_class", "")).upper()
        if topology == "NEWLYAPPEARING":
            return 100.0
        if topology == "DISAPPEARING":
            return -100.0

        baseline = row.get("volume_bl", np.nan)
        if pd.isna(row.get("vol_growth", np.nan)) or pd.isna(baseline) or baseline == 0:
            return np.nan

        return (row["vol_growth"] / baseline) * 100.0

    df["diam_growth_percent"] = df.apply(compute_diam_growth_percent, axis=1)
    df["vol_growth_percent"] = df.apply(compute_vol_growth_percent, axis=1)
    df = tumor_burden(df)
    df = mixed_response(df)
    return df


def determine_eligibility_final_large(df, row, top_n=5):
    """
    Determine lesion eligibility based on the following criteria: 1. eligibility_final is true, 2. the lesion part of the top n largest lesions of its type at baseline (largest by volume).
    """
    if not row["eligibility_final"]:
        return False

    patient_id = row["patient_id"]
    lesion_type = str(row.get("lesion_type", "")).lower()

    # Get all lesions of the same (normalized) type for the patient
    patient_lesions = df[
        (df["patient_id"] == patient_id)
        & (df["lesion_type"].astype(str).str.lower() == lesion_type)
    ]

    # Sort lesions by baseline volume and get the top n
    top_lesions = patient_lesions.sort_values(by="volume_bl", ascending=False).head(
        top_n
    )

    # Check if the current lesion is in the top n
    return row["lesion_id"] in top_lesions["lesion_id"].values


def calculate_diam_growth(row):
    """
    Calculate diametric growth in all lesions.
    """

    topology = str(row.get("topology_class", "")).upper()
    if topology == "DISAPPEARING":
        return -100

    if row["lesion_type"].lower() == "lymph node":
        if pd.isna(row["max_short_diam_fu"]) or pd.isna(row["max_short_diam_bl"]):
            return np.nan
        return row["max_short_diam_fu"] - row["max_short_diam_bl"]
    else:
        if pd.isna(row["max_long_diam_fu"]) or pd.isna(row["max_long_diam_bl"]):
            return np.nan
        return row["max_long_diam_fu"] - row["max_long_diam_bl"]


def calculate_vol_growth(row):
    """
    Calculate volumetric growth for all lesions.
    """

    topology = str(row.get("topology_class", "")).upper()
    if topology == "DISAPPEARING":
        return -100

    if pd.isna(row.get("volume_fu", np.nan)) or pd.isna(row.get("volume_bl", np.nan)):
        return np.nan

    return row["volume_fu"] - row["volume_bl"]


def _has_complete_response_targets(group):
    targets = group[group["eligibility_final"].fillna(False)]
    if targets.empty:
        return False

    for _, row in targets.iterrows():
        if row["lesion_type"].lower() == "lymph node":
            if pd.isna(row["max_short_diam_fu"]) or row["max_short_diam_fu"] > 10:
                return False
        elif pd.isna(row["max_long_diam_fu"]) or row["max_long_diam_fu"] != 0:
            return False

    return True


def tumor_burden(df):
    """
    Calculate whole tumor burden change of baseline and follow-up per patient, along with the recist outcome based on this change.
    Some lesions have merged into one, which is indicatd by the merged_into column. In this case, we count the volume of the lesion id
    that it merged into. If multiple lesions merge into the same one, we only count that volume once, so we have to keep track if that volume
    is counted already.
    """

    # First normally get the baseline volumes
    df["tb_bl"] = df.groupby("patient_id")["volume_bl"].transform("sum")

    # get the follow-up tumor burden by summing the volumes of all lesions for each patient, but if there are merged lesions, only count the volume of the lesion they merged into once
    def calculate_tb_fu(group):
        seen_merged = set()
        tb_fu = 0.0

        for _, row in group.iterrows():
            if not pd.isna(row["merged_into"]):
                merged_id = row["merged_into"]
                if merged_id not in seen_merged:
                    merged_row = group[group["lesion_id"] == int(merged_id)]
                    if not merged_row.empty:
                        merged_volume = merged_row.iloc[0]["volume_fu"]
                        if (
                            pd.isna(merged_volume)
                            and merged_row.iloc[0]["topology_class"] == "DISAPPEARING"
                        ):
                            tb_fu += 0.0
                        else:
                            tb_fu += merged_volume
                    seen_merged.add(merged_id)
            else:
                volume_fu = row["volume_fu"]
                if pd.isna(volume_fu) and row["topology_class"] == "DISAPPEARING":
                    tb_fu += 0.0
                else:
                    tb_fu += volume_fu

        return tb_fu

    tb_fu = df.groupby("patient_id").apply(calculate_tb_fu).reset_index()
    tb_fu.columns = ["patient_id", "tb_fu"]
    df = df.merge(tb_fu, on="patient_id", how="left")
    # calculate percentage change in tumor burden
    df["tb_change_percent"] = ((df["tb_fu"] - df["tb_bl"]) / df["tb_bl"]) * 100
    df.loc[df["tb_bl"] == 0, "tb_change_percent"] = np.nan

    def has_new_lesion(group):
        return bool(
            (group["topology_class"].astype(str).str.upper() == "NEWLYAPPEARING").any()
        )

    def has_large_vol_growth(group):
        eligible = group["eligibility_final"].fillna(False).astype(bool)
        growth = pd.to_numeric(group["vol_growth_percent"], errors="coerce")
        return bool(((eligible) & (growth >= 73)).any())

    patient_overrides = (
        df.groupby("patient_id")
        .apply(
            lambda group: pd.Series(
                {
                    "has_new_lesion": has_new_lesion(group),
                    "has_large_vol_growth": has_large_vol_growth(group),
                }
            )
        )
        .reset_index()
    )
    df = df.merge(patient_overrides, on="patient_id", how="left")

    complete_response = (
        df.groupby("patient_id")
        .apply(_has_complete_response_targets)
        .rename("complete_response")
    )
    df = df.merge(complete_response, on="patient_id", how="left")

    df["override_pd"] = df["has_large_vol_growth"]

    # Determine outcome from tumor burden change, with a large-growth override.
    df["tb_outcome"] = np.select(
        [
            df["override_pd"],
            df["complete_response"],
            df["tb_change_percent"] <= -65,
            df["tb_change_percent"] >= 73,
        ],
        ["PD", "CR", "PR", "PD"],
        default="SD",
    )

    return df


def mixed_response(df):
    """
    Determine whether a patient has mixed response: at least one eligible lesion shrinks by
    30% or more and at least one eligible lesion grows by 20% or more. The response thresholds
    are computed relative to each lesion's baseline diameter.
    """

    def classify_response(group):
        eligible = group[group["eligibility_final"]]

        if eligible.empty:
            return pd.Series({"mixed_response": False})

        growth_responses = []
        shrinkage_responses = []

        for _, row in eligible.iterrows():
            relative_change = row.get("diam_growth_percent", np.nan)
            if pd.isna(relative_change):
                continue

            if relative_change >= 20.0:
                growth_responses.append(relative_change)
            elif relative_change <= -30.0:
                shrinkage_responses.append(relative_change)

        has_growth = bool(growth_responses)
        has_shrinkage = bool(shrinkage_responses)

        return pd.Series({"mixed_response": has_growth and has_shrinkage})

    patient_response = df.groupby("patient_id").apply(classify_response).reset_index()
    df = df.merge(
        patient_response[["patient_id", "mixed_response"]],
        on="patient_id",
        how="left",
    )
    return df


def mixed_response_overview(df):
    """
    Print the number of patients with mixed response.
    """
    patient_count = df.groupby("patient_id")["mixed_response"].first().eq(True).sum()
    print(f"Mixed response patient count: {patient_count}")


def sanity_check(df):
    """
    Perform a sanity check. For each row, the max_long_diam should be larger than or equal to max_short_diam.
    """

    for index, row in df.iterrows():

        if not pd.isna(row["max_long_diam_bl"]) and not pd.isna(
            row["max_short_diam_bl"]
        ):
            if round(row["max_long_diam_bl"], 3) < round(row["max_short_diam_bl"], 3):
                print(row["lesion_id"], row["patient_id"], "\n1")

        if not pd.isna(row["max_long_diam_fu"]) and not pd.isna(
            row["max_short_diam_fu"]
        ):
            if round(row["max_long_diam_fu"], 3) < round(row["max_short_diam_fu"], 3):
                print(row["lesion_id"], row["patient_id"], "\n2")


def wrapper_eligibility(
    read_path="Longitudinal_CT_v2/inputsTr/",
    save_path="eligibility.csv",
):
    # read in all csv files and concatenate them into one big dataframe
    print("Reading CSV files and creating dataframe...")
    total_df = create_dataframe_from_csvs(read_path)
    # normalize lesion type casing for consistent downstream processing
    if "lesion_type" in total_df.columns:
        total_df["lesion_type"] = total_df["lesion_type"].astype(str).str.lower()

    # calculate diameters and eligibility
    print("Calculating diameters and eligibility...")
    df = diameters_and_eligibility(total_df)

    print("Finalizing eligibility flags...")
    df = finalize_eligibility(df)

    print("Calculating growth, tumor burden, and mixed response...")
    df = calculate_response_measures(df)

    sanity_check(df)
    df.to_csv(save_path, index=False)
