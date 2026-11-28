from argparse import ArgumentParser
from pathlib import Path
from random import Random
from shutil import copyfileobj
from tempfile import TemporaryDirectory
from urllib.request import urlopen

import pandas as pd
from sklearn.model_selection import train_test_split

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
    feature_names = [f"feature_{index:02d}" for index in range(1, len(FEATURES) + 1)]
    return queries[["row_id", *feature_order, *TARGETS]].rename(
        columns=dict(zip(feature_order + TARGETS, feature_names + TARGET_NAMES))
    )


def write_splits(queries, data_dir):
    train, test = train_test_split(
        queries,
        test_size=TEST_FRACTION,
        random_state=SEED,
        stratify=queries["target_b"],
    )
    public, private = train_test_split(
        test, test_size=0.5, random_state=SEED, stratify=test["target_b"]
    )
    inputs = queries.columns.drop(TARGET_NAMES).tolist()
    test_inputs = test.sort_index()[inputs]
    solution = pd.concat(
        [public.assign(Usage="Public"), private.assign(Usage="Private")]
    )
    solution = solution.sort_index()[["row_id", *TARGET_NAMES, "Usage"]]

    data_dir.mkdir(exist_ok=True)
    with TemporaryDirectory(dir=data_dir) as temporary_dir:
        output_dir = Path(temporary_dir)
        train.sort_index()[inputs + TARGET_NAMES].to_csv(
            output_dir / "train.csv", index=False
        )
        test_inputs.to_csv(output_dir / "test.csv", index=False)
        for path in output_dir.iterdir():
            path.replace(data_dir / path.name)
    return test_inputs, solution


def write_kaggle_files(test, labels, kaggle_dir, baseline_path):
    baseline = pd.read_csv(baseline_path).set_index("row_id")
    predictions = baseline.loc[test["row_id"], ["prediction_a", "prediction_b"]]
    original = test.join(predictions, on="row_id")

    # The private solution uses the submission's columns. Its prediction slots
    # hold the true labels and baseline predictions needed for scoring.
    solution = original.merge(labels, on="row_id")
    solution["prediction_b"] = (
        solution["target_b"]
        + "|"
        + solution["prediction_b"]
        + "|"
        + solution["prediction_a"].astype(str)
    )
    solution["prediction_a"] = solution["target_a"].astype(float)
    solution = solution[[*original.columns, "Usage"]]

    kaggle_dir.mkdir(exist_ok=True)
    with TemporaryDirectory(dir=kaggle_dir) as temporary_dir:
        output_dir = Path(temporary_dir)
        original.to_csv(output_dir / "sample_submission.csv", index=False)
        solution.to_csv(output_dir / "solution.csv", index=False)
        for path in output_dir.iterdir():
            path.replace(kaggle_dir / path.name)


def main():
    parser = ArgumentParser(description="Prepare the Keeping Anonymity contest CSVs.")
    parser.add_argument(
        "--baseline",
        type=Path,
        help="Predictions on the unedited test rows, used to build the Kaggle CSVs.",
    )
    args = parser.parse_args()
    problem_dir = Path(__file__).resolve().parent
    data_dir = problem_dir / "data"
    queries = prepare_queries(download_source(problem_dir))
    test, labels = write_splits(queries, data_dir)
    if args.baseline is not None:
        write_kaggle_files(test, labels, problem_dir / "kaggle", args.baseline)


if __name__ == "__main__":
    main()
