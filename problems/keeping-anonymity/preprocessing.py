import pickle
from argparse import ArgumentParser
from pathlib import Path
from random import Random
from shutil import copyfileobj
from tempfile import TemporaryDirectory
from urllib.request import urlopen

import pandas as pd
from metric import EXPERTISE_MODEL, PREDICTION_COLUMNS, TASK_MODELS
from metric import FEATURES as CONTEST_FEATURES
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

SOURCE_FILE = "preprocessed_query.csv"
SOURCE_URL = (
    "https://raw.githubusercontent.com/UbiquitousAILab/ExPerT/"
    "a7cb6277554d087329368688b427bdf034b7a8e1/data/" + SOURCE_FILE
)
FEATURES = [
    "Duration_key1_mean",
    "Duration_key1_std",
    "Duration_key2_mean",
    "Duration_key2_std",
    "DD_time_mean",
    "DD_time_std",
    "UD_time_mean",
    "UD_time_std",
    "UU_time_mean",
    "UU_time_std",
    "DU_time_mean",
    "DU_time_std",
    "Backspace_count",
    "Typing_speed_kpm",
]
TARGETS = ["expertise", "user_id"]
TARGET_NAMES = ["target_a", "target_b"]
EXPERTISE_LEVELS = ["Novice", "Beginner", "Intermediate", "Proficient", "Expert"]
SEED = 42
TEST_FRACTION = 0.30


def download_source(problem_dir):
    raw_data_dir = problem_dir / "raw_data"
    source_path = raw_data_dir / SOURCE_FILE
    if source_path.is_file():
        return source_path

    raw_data_dir.mkdir(exist_ok=True)
    with TemporaryDirectory(dir=raw_data_dir) as temporary_dir:
        temporary_path = Path(temporary_dir) / SOURCE_FILE
        with (
            urlopen(SOURCE_URL, timeout=30) as response,
            temporary_path.open("wb") as file,
        ):
            copyfileobj(response, file)
        temporary_path.replace(source_path)
    return source_path


def prepare_queries(source_path):
    queries = pd.read_csv(source_path, usecols=FEATURES + TARGETS)
    expertise_codes = {level: code for code, level in enumerate(EXPERTISE_LEVELS)}
    queries["expertise"] = queries["expertise"].map(expertise_codes).astype(int)

    queries = queries.sample(frac=1, random_state=SEED).reset_index(drop=True)
    queries.insert(0, "row_id", [f"q{index:04d}" for index in queries.index])

    feature_order = FEATURES.copy()
    Random(SEED).shuffle(feature_order)
    return queries[["row_id", *feature_order, *TARGETS]].rename(
        columns=dict(zip(feature_order + TARGETS, CONTEST_FEATURES + TARGET_NAMES))
    )


def split_queries(queries):
    train, test = train_test_split(
        queries,
        test_size=TEST_FRACTION,
        random_state=SEED,
        stratify=queries["target_b"],
    )
    holdout = test.sort_index().assign(Usage="Public")
    return train.sort_index(), holdout


def train_models(train):
    features = train[CONTEST_FEATURES]
    expertise = train["target_a"]
    identity = train["target_b"]
    return {
        EXPERTISE_MODEL: RandomForestRegressor(
            random_state=SEED, min_samples_leaf=2
        ).fit(features, expertise),
        TASK_MODELS[1]: RandomForestClassifier(
            random_state=SEED, min_samples_leaf=2
        ).fit(features, identity),
        TASK_MODELS[2]: make_pipeline(
            StandardScaler(), LogisticRegression(max_iter=2_000)
        ).fit(features, identity),
    }


def write_competition(train, holdout, models, data_dir):
    original_features = holdout[CONTEST_FEATURES]
    baseline_expertise = models[EXPERTISE_MODEL].predict(original_features)
    tasks = pd.concat(
        [
            holdout.assign(
                row_id=f"{task}_" + holdout["row_id"],
                task=task,
                prediction_a=baseline_expertise,
                prediction_b=models[identity_model].predict(original_features),
            )
            for task, identity_model in TASK_MODELS.items()
        ],
        ignore_index=True,
    )
    submission_columns = ["row_id", *CONTEST_FEATURES, *PREDICTION_COLUMNS]
    data_dir.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=data_dir) as temporary_dir:
        output_dir = Path(temporary_dir)
        train.to_csv(output_dir / "train.csv", index=False)
        tasks[["row_id", "task", *CONTEST_FEATURES]].to_csv(
            output_dir / "test.csv", index=False
        )
        tasks[submission_columns].to_csv(
            output_dir / "sample_submission.csv", index=False
        )
        tasks[submission_columns + TARGET_NAMES + ["Usage"]].to_csv(
            output_dir / "solution.csv", index=False
        )
        for name, model in models.items():
            with (output_dir / f"{name}.pkl").open("wb") as file:
                pickle.dump(model, file, protocol=pickle.HIGHEST_PROTOCOL)
        for path in output_dir.iterdir():
            path.replace(data_dir / path.name)


def main():
    problem_dir = Path(__file__).resolve().parent
    parser = ArgumentParser(description="Prepare the Keeping Anonymity contest CSVs.")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=problem_dir / "data",
        help="Directory for the competition CSVs and model pickles.",
    )
    args = parser.parse_args()
    queries = prepare_queries(download_source(problem_dir))
    train, holdout = split_queries(queries)
    write_competition(train, holdout, train_models(train), args.output_dir)


if __name__ == "__main__":
    main()
