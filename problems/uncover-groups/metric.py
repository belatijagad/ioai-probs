import numpy as np
import pandas as pd
from sklearn.metrics import (
    adjusted_mutual_info_score,
    average_precision_score,
    f1_score,
)

TASK_2_GROUP_IDS = ("LTUZ", "QKYW", "BTCX", "EGSV")


class ParticipantVisibleError(Exception):
    """Report a submission validation error to the participant on Kaggle."""


def score(
    solution: pd.DataFrame, submission: pd.DataFrame, row_id_column_name: str
) -> float:
    """Score probabilities, four-letter group IDs, and arbitrary cluster labels."""
    if row_id_column_name not in submission or "prediction" not in submission:
        raise ParticipantVisibleError("Include the row ID and prediction columns.")
    if submission[row_id_column_name].duplicated().any():
        raise ParticipantVisibleError("Submit exactly one prediction per row ID.")

    ids = solution[row_id_column_name]
    predictions = submission.set_index(row_id_column_name)["prediction"].reindex(ids)
    if predictions.isna().any():
        raise ParticipantVisibleError("Provide a prediction for every scored row.")

    task_ids = ids.astype(str).str.split("_", n=1).str[0].to_numpy()
    labels = solution["prediction"]
    pairs = task_ids == "1"
    topics = task_ids == "2"
    groups = task_ids == "3"

    probabilities = pd.to_numeric(predictions[pairs], errors="coerce").to_numpy(
        dtype=float, na_value=np.nan
    )
    if (
        not np.isfinite(probabilities).all()
        or ((probabilities < 0) | (probabilities > 1)).any()
    ):
        raise ParticipantVisibleError(
            "Task 1 predictions must be probabilities from 0 to 1."
        )
    topic_ids = predictions[topics].astype(str)
    if not topic_ids.isin(TASK_2_GROUP_IDS).all():
        raise ParticipantVisibleError(
            "Task 2 predictions must be LTUZ, QKYW, BTCX, or EGSV."
        )
    cluster_names = predictions[groups].astype(str)
    if cluster_names.eq("").any():
        raise ParticipantVisibleError("Task 3 cluster names must be nonempty.")

    pair_score = average_precision_score(labels[pairs].astype(int), probabilities)
    topic_score = f1_score(
        labels[topics].astype(str),
        topic_ids,
        labels=TASK_2_GROUP_IDS,
        average="macro",
    )
    group_score = adjusted_mutual_info_score(
        pd.factorize(labels[groups])[0],
        pd.factorize(cluster_names)[0],
        average_method="arithmetic",
    )
    return float(20 * pair_score + 30 * topic_score + 50 * max(0.0, group_score))
