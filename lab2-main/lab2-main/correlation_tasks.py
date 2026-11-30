"""Задачи второй части лабораторной: корреляционный анализ."""
from __future__ import annotations

import pandas as pd

from grader_contracts.correlation_tasks import BrainCorrelationSummary, BrainDataInput


FEATURES = ["FSIQ", "VIQ", "PIQ", "Weight", "Height"]


def _mri_correlations(group: pd.DataFrame) -> dict[str, float]:
    return {
        feature: float(group[feature].corr(group["MRI_Count"], method="pearson"))
        for feature in FEATURES
    }


def analyze_brain_correlations(data: BrainDataInput) -> BrainCorrelationSummary:
    df = pd.read_csv(data.csv_path, sep="\t", na_values="NA")

    men = df[df["Gender"] == "Male"]
    women = df[df["Gender"] == "Female"]

    men_corr = _mri_correlations(men)
    women_corr = _mri_correlations(women)

    combined = pd.DataFrame({"men": men_corr, "women": women_corr})
    strongest_mri_feature = str(combined.abs().max(axis=1).idxmax())

    return BrainCorrelationSummary(
        men_count=len(men),
        women_count=len(women),
        women_mri_correlation=women_corr,
        men_mri_correlation=men_corr,
        strongest_mri_feature=strongest_mri_feature,
    )
