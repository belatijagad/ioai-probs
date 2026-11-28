import numpy as np
import pandas as pd
from sklearn.metrics import balanced_accuracy_score, mean_absolute_error

FEATURES = [f"feature_{index:02d}" for index in range(1, 15)]
PREDICTION_COLUMNS = ["prediction_a", "prediction_b"]
ROW_BUDGET = 0.75
EXPERTISE_MODEL = "reg_rf"
TASK_MODELS = {1: "classif_rf", 2: "classif_logreg"}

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


class ParticipantVisibleError(Exception):
    """Report an invalid submission to the contestant."""


def score_task(solution, submitted):
    row_deviation = (
        np.abs(submitted[FEATURES].to_numpy() - solution[FEATURES].to_numpy())
        / FEATURE_SCALE
    ).sum(axis=1)
    if (row_deviation > ROW_BUDGET + 1e-10).any():
        return 0.0

    expertise = solution["target_a"]
    identity = solution["target_b"]
    original_error = mean_absolute_error(expertise, solution["prediction_a"])
    edited_error = mean_absolute_error(expertise, submitted["prediction_a"])
    original_accuracy = balanced_accuracy_score(identity, solution["prediction_b"])
    edited_accuracy = balanced_accuracy_score(identity, submitted["prediction_b"])

    privacy_gain = (
        max(0.0, 1 - edited_accuracy / original_accuracy) if original_accuracy else 0.0
    )
    utility = 1 / (1 + max(0.0, edited_error - original_error))
    return float(100 * privacy_gain * utility / (1 + row_deviation.mean()))


def score_tasks(
    solution: pd.DataFrame, submission: pd.DataFrame, row_id_column_name: str
) -> dict[int, float]:
    """Score both tasks for one leaderboard split."""
    scored_columns = [*FEATURES, *PREDICTION_COLUMNS]
    if not {row_id_column_name, *scored_columns}.issubset(submission.columns):
        raise ParticipantVisibleError(
            "Include the row ID, all 14 features, and both predictions."
        )
    if submission[row_id_column_name].duplicated().any():
        raise ParticipantVisibleError("Submit exactly one edit per row ID.")

    ids = solution[row_id_column_name]
    submitted = submission.set_index(row_id_column_name)[scored_columns].reindex(ids)
    numeric_columns = [*FEATURES, "prediction_a"]
    numeric = (
        submitted[numeric_columns].apply(pd.to_numeric, errors="coerce").astype(float)
    )
    if not np.isfinite(numeric.to_numpy()).all():
        raise ParticipantVisibleError(
            "Provide finite feature values and an expertise prediction for every scored row."
        )
    if not numeric["prediction_a"].between(0, 4).all():
        raise ParticipantVisibleError("Expertise predictions must be between 0 and 4.")
    if not submitted["prediction_b"].isin(solution["target_b"]).all():
        raise ParticipantVisibleError(
            "Identity predictions must be valid participant IDs."
        )
    submitted[numeric_columns] = numeric

    task_ids = ids.str.split("_", n=1).str[0]
    task_scores = {}
    for task in TASK_MODELS:
        rows = task_ids.eq(str(task)).to_numpy()
        if not rows.any():
            raise ValueError(f"The solution split is missing task {task}.")
        task_scores[task] = score_task(solution.iloc[rows], submitted.iloc[rows])
    return task_scores


def score(
    solution: pd.DataFrame, submission: pd.DataFrame, row_id_column_name: str
) -> float:
    """Average the two task scores. Higher is better."""
    return float(
        np.mean(list(score_tasks(solution, submission, row_id_column_name).values()))
    )
