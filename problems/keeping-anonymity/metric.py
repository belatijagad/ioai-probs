import numpy as np
import pandas as pd
from sklearn.metrics import balanced_accuracy_score, mean_absolute_error

FEATURES = [f"feature_{index:02d}" for index in range(1, 15)]
ROW_BUDGET = 0.75

FEATURE_SCALE = np.array(
    (
        81.62742578091846,
        17.0,
        341.5780130769876,
        78.36753648657559,
        172.10465043777282,
        384.2677688628545,
        319.0835972391228,
        23.44490418453981,
        384.02709479702514,
        26.605468960684306,
        83.798000683527,
        23.12641307006227,
        26.34708052581002,
        94.28173745838023,
    )
)


def score(
    solution: pd.DataFrame, submission: pd.DataFrame, row_id_column_name: str
) -> float:
    """Score a Keeping Anonymity leaderboard split. Higher is better."""
    original = solution[FEATURES].to_numpy(dtype=float)
    submitted = submission.set_index(row_id_column_name).loc[
        solution[row_id_column_name]
    ]
    edited = submitted[FEATURES].to_numpy(dtype=float)
    prediction_a = submitted["prediction_a"].to_numpy(dtype=float)
    if not np.isfinite(edited).all() or not np.isfinite(prediction_a).all():
        return 0.0

    row_deviation = (np.abs(edited - original) / FEATURE_SCALE).sum(axis=1)
    if (row_deviation > ROW_BUDGET + 1e-10).any():
        return 0.0

    # In the private solution, A holds the true expertise label and B holds
    # the true participant ID, baseline participant ID and baseline A prediction.
    y_a = solution["prediction_a"]
    reference = solution["prediction_b"].str.split("|", expand=True, regex=False)
    y_b, baseline_b, baseline_a = reference[0], reference[1], reference[2].astype(float)
    original_error = mean_absolute_error(y_a, baseline_a)
    edited_error = mean_absolute_error(y_a, prediction_a)
    original_accuracy = balanced_accuracy_score(y_b, baseline_b)
    edited_accuracy = balanced_accuracy_score(
        y_b, submitted["prediction_b"].astype(str)
    )

    gain_a = (
        max(0.0, (original_error - edited_error) / original_error)
        if original_error
        else 0.0
    )
    gain_b = max(0.0, original_accuracy - edited_accuracy)
    return float(100 * np.sqrt(gain_a * gain_b) / (1 + row_deviation.mean()))
