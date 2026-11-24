import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import seaborn as sns
from scipy.stats import bootstrap
from scipy.stats import t as student_t

from utils.statistics import (
    compute_confusion_matrices,
    accuracy_with_ci,
)


def plot_overview(agreement_df):
    """
    Plot the main agreement and accuracy overview from RECIST and eligibility data.
    """
    plot_combinations_histogram(agreement_df)
    plot_confusion_matrices(agreement_df)
    print_accuracy_summary(agreement_df)
    print_within_patient_agreement_summary(agreement_df)


def compute_category_summary(agreement_df):
    """
    Compute a simple category summary for the agreement dataframe.
    """
    summary = {
        "n_patients": len(agreement_df),
        "tb_outcome_counts": agreement_df["tb_outcome"].value_counts().to_dict(),
        "vol_modal_counts": agreement_df["modal_pred_with_nontarget_vol_4cat"]
        .value_counts()
        .to_dict(),
        "diam_modal_counts": agreement_df["modal_pred_with_nontarget_diam_4cat"]
        .value_counts()
        .to_dict(),
    }
    return summary


def plot_confusion_matrices(agreement_df):
    counts_vol, pct_vol, counts_diam, pct_diam = compute_confusion_matrices(
        agreement_df
    )

    plt.figure(figsize=(12, 5))

    plt.subplot(1, 2, 1)
    plot_confusion_matrix(counts_vol, pct_vol, "Volumetric", cbar=True)

    plt.subplot(1, 2, 2)
    plot_confusion_matrix(counts_diam, pct_diam, "Diametric", cbar=True)

    plt.tight_layout()
    plt.show()


def plot_confusion_matrix(counts, pct, title, cbar=True):
    """
    Plot a confusion matrix using counts and percentages.
    """
    # Work on copies
    counts = counts.copy()
    pct = pct.copy()

    # Ensure indices and columns are strings
    counts.index = counts.index.astype(str)
    counts.columns = counts.columns.astype(str)
    pct.index = pct.index.astype(str)
    pct.columns = pct.columns.astype(str)

    # Keep the original row/column order and fill any missing cells with zeros.
    pct = pct.reindex(index=counts.index, columns=counts.columns, fill_value=0.0)

    # Remove any empty rows or columns introduced by padding.
    empty_rows = counts.sum(axis=1) == 0
    empty_cols = counts.sum(axis=0) == 0
    if empty_rows.any():
        counts = counts.loc[~empty_rows]
    if empty_cols.any():
        counts = counts.loc[:, ~empty_cols]
    pct = pct.reindex(index=counts.index, columns=counts.columns, fill_value=0.0)

    # Ensure percent matrix is numeric and has no NaNs (coerce if needed)
    pct = pct.apply(pd.to_numeric, errors="coerce").fillna(0.0)

    # Prepare string annotations with counts and percent (0 represented explicitly)
    annotations = counts.copy().astype(str)
    for row_label in counts.index:
        for col_label in counts.columns:
            count_val = counts.loc[row_label, col_label]
            pct_val = pct.loc[row_label, col_label]
            try:
                annotations.loc[row_label, col_label] = (
                    f"{int(count_val)}\n({pct_val:.1f}%)"
                )
            except Exception:
                annotations.loc[row_label, col_label] = f"0\n(0.0%)"

    sns.heatmap(
        pct,
        annot=annotations,
        fmt="s",
        cmap="Blues",
        cbar=cbar,
        linewidths=0.5,
        linecolor="gray",
        vmin=0,
        vmax=max(1.0, pct.values.max()),
        annot_kws={"fontsize": 11},
    )
    plt.title(title)
    plt.ylabel("Whole tumor burden outcome")
    plt.xlabel("Modal prediction")
    plt.yticks(rotation=0)
    plt.xticks(rotation=45)


def plot_lesion_sizes_histogram(eligibility_df):
    """
    Plot cleaner histograms of lesion sizes for lymph nodes and non-nodal lesions.

    - Lymph nodes: short-axis diameters with a 15 mm cutoff
    - Non-nodal lesions: long-axis diameters with a 10 mm cutoff
    """

    # Styling
    sns.set_style("whitegrid")
    sns.set_context("talk", font_scale=0.9)

    # Newly appearing lesions have no baseline measurement
    eligibility_df = eligibility_df[
        eligibility_df["topology_class"].astype(str).str.upper() != "NEWLYAPPEARING"
    ]

    # Be robust to different capitalizations in `lesion_type`
    lesion_type_lower = eligibility_df["lesion_type"].astype(str).str.lower()
    lymph_nodes = eligibility_df[lesion_type_lower == "lymph node"]
    non_nodal_lesions = eligibility_df[lesion_type_lower != "lymph node"]

    sizes_ln = lymph_nodes["max_short_diam_bl"].dropna()
    sizes_non_nodal = non_nodal_lesions["max_long_diam_bl"].dropna()

    if sizes_ln.empty and sizes_non_nodal.empty:
        raise ValueError("eligibility_df contains no lesion size data for plotting.")

    fig, axes = plt.subplots(1, 2, figsize=(14, 5), constrained_layout=True)

    plots = [
        {
            "ax": axes[0],
            "data": sizes_ln,
            "cutoff": 15,
            "color": "#4C72B0",
            "title": "Lymph node short-axis diameters",
            "xlabel": "Short-axis diameter (mm)",
            "minor_step": 2.5,
            "bin_width": 2,
        },
        {
            "ax": axes[1],
            "data": sizes_non_nodal,
            "cutoff": 10,
            "color": "#55A868",
            "title": "Non-nodal lesion long-axis diameters",
            "xlabel": "Long-axis diameter (mm)",
            "minor_step": 5,
            "bin_width": 3,
        },
    ]

    for p in plots:
        ax = p["ax"]
        data = p["data"]
        cutoff = p["cutoff"]
        bin_width = p["bin_width"]

        # Align bins with cutoff
        data_min = np.floor(data.min() / bin_width) * bin_width
        data_max = np.ceil(data.max() / bin_width) * bin_width

        # Create bins centered around cutoff
        bins_left = np.arange(cutoff, data_min - bin_width, -bin_width)[::-1]
        bins_right = np.arange(cutoff + bin_width, data_max + bin_width, bin_width)
        bins = np.concatenate([bins_left, bins_right])

        # Histogram
        ax.hist(
            data,
            bins=bins,
            color=p["color"],
            alpha=0.85,
            edgecolor="white",
            linewidth=0.7,
        )

        # Threshold line
        ax.axvline(cutoff, color="crimson", linestyle="--", linewidth=2.5, zorder=10)

        # Counts
        below_count = (data < cutoff).sum()
        above_count = (data >= cutoff).sum()

        # Larger annotation box
        stats_text = f"< {cutoff} mm: {below_count}\n" f"≥ {cutoff} mm: {above_count}"

        ax.text(
            0.98,
            0.95,
            stats_text,
            transform=ax.transAxes,
            ha="right",
            va="top",
            fontsize=12,
            bbox=dict(
                boxstyle="round,pad=0.5",
                facecolor="white",
                edgecolor="lightgray",
                alpha=0.95,
            ),
        )

        # Labels and title
        ax.set_title(p["title"], fontsize=15, weight="bold")
        ax.set_xlabel(p["xlabel"])
        ax.set_ylabel("Number of lesions")

        # Ticks
        ax.xaxis.set_minor_locator(mticker.MultipleLocator(p["minor_step"]))
        ax.yaxis.set_minor_locator(mticker.AutoMinorLocator())

        ax.grid(False)
        ax.yaxis.grid(True, which="major", alpha=0.25)
        ax.xaxis.grid(False)

        # Remove top/right spines
        sns.despine(ax=ax)

    plt.show()


def print_accuracy_summary(agreement_df):
    """
    Print the modal accuracy summary for volumetric and diametric predictions.
    """
    acc_vol, ci_vol_lower, ci_vol_upper = accuracy_with_ci(
        agreement_df["tb_outcome"], agreement_df["modal_pred_with_nontarget_vol_4cat"]
    )
    acc_diam, ci_diam_lower, ci_diam_upper = accuracy_with_ci(
        agreement_df["tb_outcome"], agreement_df["modal_pred_with_nontarget_diam_4cat"]
    )

    print(
        f"Volumetric accuracy: {acc_vol:.3f} (95% CI: {ci_vol_lower:.3f} – {ci_vol_upper:.3f})"
    )
    print(
        f"Diametric accuracy: {acc_diam:.3f} (95% CI: {ci_diam_lower:.3f} – {ci_diam_upper:.3f})"
    )


def print_within_patient_agreement_summary(agreement_df):
    """
    Print the within-patient agreement summary for volumetric and diametric outcomes.
    """
    agreement_vol = agreement_df["agreement_vol_4cat"]
    agreement_diam = agreement_df["agreement_diam_4cat"]

    print(
        f"Volumetric agreement: {agreement_vol.mean():.3f} (std: {agreement_vol.std(ddof=0):.3f})"
    )
    print(
        f"Diametric agreement: {agreement_diam.mean():.3f} (std: {agreement_diam.std(ddof=0):.3f})"
    )


def plot_combinations_histogram(agreement_df):
    """
    Plot logarithmic histogram of number of valid combinations per patient.
    """
    import matplotlib.ticker as mticker

    sns.set_style("whitegrid")
    sns.set_context("talk", font_scale=0.9)

    data = agreement_df["n_combinations"].dropna()
    data = data[data > 0]

    max_value = data.max()
    bins = np.logspace(np.log10(data.min()), np.log10(max_value * 1.000001), 40)

    plt.figure(figsize=(8, 8))
    ax = plt.gca()
    ax.hist(
        data,
        bins=bins,
        color="#4C72B0",
        alpha=0.85,
        edgecolor="white",
        linewidth=0.8,
    )
    ax.set_xscale("log")

    ax.set_box_aspect(1.2)

    def log_tick_formatter(x, pos):
        if x <= 0 or not np.isfinite(x):
            return ""
        exponent = int(np.round(np.log10(x)))
        if np.isclose(x, 10**exponent, atol=1e-8 * x):
            if exponent <= 2:
                return str(int(round(x)))
            return f"1e{exponent}"
        return str(int(round(x)))

    ax.xaxis.set_major_locator(mticker.LogLocator(base=10))
    ax.xaxis.set_major_formatter(mticker.FuncFormatter(log_tick_formatter))
    ax.yaxis.set_minor_locator(mticker.AutoMinorLocator())

    ax.grid(False)
    ax.yaxis.grid(
        True, which="major", color="lightgrey", linestyle="-", linewidth=0.8, alpha=0.7
    )
    ax.xaxis.grid(False)
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    ax.set_xlim(left=bins[0], right=bins[-1] * 1.01)

    plt.xlabel("Number of combinations")
    plt.ylabel("Number of patients")
    plt.title(
        "Logarithmic histogram of number of eligible target lesion selections per patient"
    )
    plt.tight_layout()
    plt.show()


def plot_agreement_boxplot(agreement_df, exclude_single_combos=True):
    """
    Plot within-patient agreement probabilities by modality.
    """
    df_plot = (
        agreement_df[agreement_df["n_combinations"] > 1].copy()
        if exclude_single_combos
        else agreement_df.copy()
    )

    df_long = df_plot.melt(
        id_vars=["patient_id"],
        value_vars=["agreement_vol_4cat", "agreement_diam_4cat"],
        var_name="modality",
        value_name="agreement_probability",
    )

    df_long["modality"] = df_long["modality"].map(
        {
            "agreement_vol_4cat": "Volumetric",
            "agreement_diam_4cat": "Diametric",
        }
    )

    plt.figure(figsize=(8, 6), dpi=150)
    sns.boxplot(x="modality", y="agreement_probability", data=df_long)
    sns.stripplot(
        x="modality",
        y="agreement_probability",
        data=df_long,
        color="black",
        alpha=0.6,
        jitter=0.15,
        size=4,
    )
    plt.ylabel("Within-patient agreement probability")
    plt.title("Agreement of random lesion selections within each patient")
    plt.ylim(0, 1.02)
    plt.tight_layout()
    plt.show()


def plot_consistency_boxplot(agreement_df):
    """
    Plot how consistent the patient modal predictions are across combinations.
    """
    if "percent_most_common_vol_4cat" not in agreement_df.columns:
        raise ValueError(
            "agreement_df must include percent_most_common_vol_4cat and percent_most_common_diam_4cat"
        )

    df_long = agreement_df.melt(
        id_vars=["patient_id"],
        value_vars=["percent_most_common_vol_4cat", "percent_most_common_diam_4cat"],
        var_name="modality",
        value_name="percent_most_common",
    )

    df_long["modality"] = df_long["modality"].map(
        {
            "percent_most_common_vol_4cat": "Volumetric",
            "percent_most_common_diam_4cat": "Diametric",
        }
    )

    plt.figure(figsize=(8, 6), dpi=150)
    sns.boxplot(x="modality", y="percent_most_common", data=df_long)
    plt.ylabel("Percent of combinations in modal category")
    plt.title("Patient-level consistency of RECIST categories")
    plt.ylim(0, 100)
    plt.tight_layout()
    plt.show()


def plot_tb_outcome_overlap_cdf(agreement_df, bins=100):
    """
    Plot the cumulative distribution of concordance with tb_outcome by patient count.

    The x-axis is the cumulative number of patients, and the y-axis is the percentage of
    combinations where the predicted RECIST category matches the patient's tb_outcome.
    """
    import matplotlib.ticker as mticker

    required_cols = [
        "concordance_vol_4cat",
        "concordance_diam_4cat",
    ]
    missing = [col for col in required_cols if col not in agreement_df.columns]
    if missing:
        raise ValueError(
            f"agreement_df must include columns: {', '.join(required_cols)}"
        )

    df_plot = agreement_df.dropna(subset=required_cols).copy()
    if df_plot.empty:
        raise ValueError(
            "agreement_df contains no rows with concordance data."
        )

    sns.set_style("whitegrid")
    sns.set_context("talk", font_scale=0.9)

    plt.figure(figsize=(10, 6), dpi=150)
    ax = plt.gca()
    for column, label, color in [
        ("concordance_vol_4cat", "Volumetric", "#4C72B0"),
        ("concordance_diam_4cat", "Diametric", "#55A868"),
    ]:
        values = np.sort(df_plot[column].astype(float).values)
        counts = np.arange(1, len(values) + 1)
        ax.step(
            counts,
            values,
            where="post",
            label=label,
            color=color,
            linewidth=2,
            alpha=0.7,
        )

    ax.yaxis.set_minor_locator(mticker.AutoMinorLocator())
    ax.xaxis.set_minor_locator(mticker.AutoMinorLocator())

    ax.grid(False)
    ax.yaxis.grid(
        True, which="major", color="lightgrey", linestyle="-", linewidth=0.8, alpha=0.7
    )
    ax.xaxis.grid(False)
    ax.set_axisbelow(True)
    sns.despine(ax=ax, left=False)

    plt.xlabel("Cumulative number of patients")
    plt.ylabel("Concordance with tb_outcome (%)")
    plt.xlim(1, len(df_plot))
    plt.ylim(-5, 105)
    plt.legend(
        title="Method",
        loc="lower right",
        fontsize=13,
        title_fontsize=13,
        framealpha=0.95,
    )
    plt.tight_layout()
    plt.show()


def plot_mean_std_by_group(agreement_df):
    """Plot group means with standard-deviation error bars."""
    _plot_mean_by_group(agreement_df, error_type="std")


def plot_mean_95ci_by_group(agreement_df):
    """Plot group means with 95% confidence-interval error bars."""
    _plot_mean_by_group(agreement_df, error_type="95% CI")


def plot_median_95ci_by_group(agreement_df):
    """Plot group medians with bootstrap 95% confidence-interval error bars."""
    _plot_mean_by_group(agreement_df, error_type="95% CI", statistic="median")


def _plot_mean_by_group(agreement_df, error_type, statistic="mean"):
    """
    Plot group means or medians with standard deviations or 95% confidence intervals.
    """
    metrics = [
        ("Concordance", "concordance_diam_4cat", "concordance_vol_4cat", 100),
        ("Agreement probability", "agreement_diam_4cat", "agreement_vol_4cat", 1),
    ]
    mixed = agreement_df["mixed_response"].astype(bool)
    groups = [
        ("All", agreement_df, "#555555", 1),
        ("No mixed response", agreement_df[~mixed], "#4C72B0", 2),
        ("Mixed response", agreement_df[mixed], "#C44E52", 3),
    ]

    sns.set_style("white")
    sns.set_context("talk", font_scale=0.9)
    fig, axes = plt.subplots(1, 2, figsize=(13, 6), dpi=150, sharey=True)
    rng = np.random.default_rng(42)

    for ax, (ylabel, diam_col, vol_col, scale) in zip(axes, metrics):
        value_labels = ([], [])
        for label, data, color, z in groups:
            dx = 0 if statistic == "mean" else (z - 2) * 0.05
            xs = [0 + dx, 1 + dx]
            columns = (diam_col, vol_col)
            values_by_column = [data[column].dropna() for column in columns]
            centers = [
                (values.median() if statistic == "median" else values.mean()) / scale
                for values in values_by_column
            ]
            lower_bounds = []
            upper_bounds = []
            for values, center in zip(values_by_column, centers):
                n = len(values)
                if error_type == "95% CI" and statistic == "median" and n > 1:
                    interval = bootstrap(
                        (values.to_numpy(),),
                        np.median,
                        confidence_level=0.95,
                        n_resamples=5000,
                        method="percentile",
                        rng=rng,
                    ).confidence_interval
                    lower_bounds.append(interval.low / scale)
                    upper_bounds.append(interval.high / scale)
                elif error_type == "95% CI" and n > 1:
                    margin = student_t.ppf(0.975, n - 1) * values.std() / np.sqrt(n) / scale
                    lower_bounds.append(center - margin)
                    upper_bounds.append(center + margin)
                elif error_type == "std":
                    spread = values.std() / scale
                    lower_bounds.append(center - spread)
                    upper_bounds.append(center + spread)
                else:
                    lower_bounds.append(center)
                    upper_bounds.append(center)
            # Clip error bars to the [0, 1] range
            yerr = [
                [max(0, center - lower) for center, lower in zip(centers, lower_bounds)],
                [max(0, min(1, upper) - center) for center, upper in zip(centers, upper_bounds)],
            ]
            ax.errorbar(
                xs,
                centers,
                yerr=yerr,
                fmt="none",
                elinewidth=1,
                capsize=8,
                capthick=1,
                alpha=0.35,
                zorder=z,
                color=color,
            )
            ax.plot(
                xs,
                centers,
                marker="o",
                markersize=8,
                linewidth=2,
                alpha=0.85,
                zorder=z + 3,
                color=color,
                label=f"{label} (n={len(data)})",
            )
            for col, m in enumerate(centers):
                value_labels[col].append((m, color, xs[col]))
        for col, x, ha in [(0, -0.12, "right"), (1, 1.12, "left")]:
            entries = sorted(value_labels[col], key=lambda e: e[0])
            ys = [e[0] for e in entries]
            min_gap = 0.04
            for i in range(1, len(ys)):
                ys[i] = max(ys[i], ys[i - 1] + min_gap)
            # Shift the stack back down if it was pushed above the top
            overflow = ys[-1] - 0.98
            if overflow > 0:
                ys = [y - overflow for y in ys]
            for y, (m, color, dot_x) in zip(ys, entries):
                ax.text(x, y, f"{m:.2f}", ha=ha, va="center", fontsize=12, color=color)
        ax.set_xticks([0, 1])
        ax.set_xticklabels(["Diametric", "Volumetric"])
        ax.set_xlim(-0.5, 1.5)
        ax.set_ylim(0, 1)
        ax.set_yticks(np.arange(0, 1.01, 0.2))
        ax.set_title(ylabel, pad=12, fontweight="bold")
        ax.yaxis.grid(True, color="lightgrey", linewidth=0.8, alpha=0.7)
        ax.set_axisbelow(True)
        ax.tick_params(axis="x", length=0, pad=8)
        sns.despine(ax=ax, left=True)
        ax.tick_params(axis="y", length=0)

    if statistic == "median":
        axes[0].set_ylabel("Median (95% CI)")
    else:
        axes[0].set_ylabel("Mean \u00b1 SD" if error_type == "std" else "Mean \u00b1 95% CI")

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles[::-1],
        labels[::-1],
        loc="lower center",
        ncol=3,
        frameon=False,
        fontsize=15,
    )
    plt.tight_layout(rect=(0, 0.07, 1, 1))
    plt.show()
