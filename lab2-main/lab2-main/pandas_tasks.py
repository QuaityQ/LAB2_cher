"""Задачи первой части лабораторной: Pandas и Titanic."""
from __future__ import annotations

import pandas as pd

from grader_contracts.pandas_tasks import TitanicInput, TitanicSummary


def analyze_titanic(data: TitanicInput) -> TitanicSummary:
    df = pd.read_csv(data.csv_path)

    return TitanicSummary(
        row_count=df.shape[0],
        missing_by_column=df.isna().sum().to_dict(),
        adults_over_30_count=df[df["Age"] > 30].shape[0],
        mean_age_by_pclass=df.groupby("Pclass")["Age"].mean().to_dict(),
        survival_rate_by_pclass=df.groupby("Pclass")["Survived"].mean().to_dict(),
        highest_fares=df["Fare"].sort_values(ascending=False).iloc[:5].to_list()
    )
