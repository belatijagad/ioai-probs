import csv
from pathlib import Path
from random import Random
from tempfile import TemporaryDirectory

import duckdb
from huggingface_hub import hf_hub_download

DATASET_ID = "fddemarco/pushshift-reddit-comments"
SOURCE_FILE = "data/RC_2012-01.parquet"
SUBREDDITS = [
    "gaming",
    "politics",
    "leagueoflegends",
    "nfl",
    "worldnews",
    "Minecraft",
    "movies",
    "guns",
]
MIN_CHARACTERS = 75
MAX_COMMENTS = 112_000
MAX_LINKS_PER_POST = 16
SAMPLE_CLUSTER_COUNT = 8
SEED = 42


def download_source(problem_dir):
    raw_data_dir = problem_dir / "raw_data"
    source_path = raw_data_dir / Path(SOURCE_FILE).name
    if source_path.is_file():
        return source_path

    raw_data_dir.mkdir(exist_ok=True)
    previous_path = problem_dir / SOURCE_FILE
    if previous_path.is_file():
        return previous_path.replace(source_path)

    downloaded_path = Path(
        hf_hub_download(
            DATASET_ID, SOURCE_FILE, repo_type="dataset", local_dir=raw_data_dir
        )
    )
    return downloaded_path.replace(source_path)


def sample_comments(source_path):
    with duckdb.connect() as connection:
        (comments,) = connection.execute(
            """
            SELECT arg_min(
                struct_pack(
                    post_id := id,
                    body := trim(body),
                    subreddit_id := subreddit_id
                ),
                hash(id, $seed),
                $max_comments
            )
            FROM read_parquet($source)
            WHERE subreddit IN (SELECT unnest($subreddits))
              AND length(trim(body)) >= $min_characters
            """,
            {
                "source": str(source_path),
                "subreddits": SUBREDDITS,
                "seed": SEED,
                "max_comments": MAX_COMMENTS,
                "min_characters": MIN_CHARACTERS,
            },
        ).fetchone()
    return comments or []


def make_training_pairs(comments):
    rng = Random(SEED)
    link_limits = [rng.randint(1, MAX_LINKS_PER_POST) for _ in comments]
    linked_pairs = set()

    for round_number in range(1, MAX_LINKS_PER_POST + 1):
        eligible = [i for i, limit in enumerate(link_limits) if limit >= round_number]
        rng.shuffle(eligible)
        if round_number == 1 and len(eligible) > 2 and len(eligible) % 2:
            link_limits[eligible[0]] -= 1
            eligible.append(eligible[0])

        for first_index, second_index in zip(eligible[::2], eligible[1::2]):
            pair = tuple(sorted((first_index, second_index)))
            if pair in linked_pairs:
                continue
            linked_pairs.add(pair)

            first = comments[first_index]
            second = comments[second_index]
            label = int(first["subreddit_id"] == second["subreddit_id"])
            yield first["post_id"], second["post_id"], label


def write_csv(path, columns, rows):
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(columns)
        writer.writerows(rows)


def main():
    problem_dir = Path(__file__).resolve().parent
    source_path = download_source(problem_dir)
    data_dir = problem_dir / "data"
    data_dir.mkdir(exist_ok=True)
    comments = sample_comments(source_path)
    targets = [(comment["post_id"], comment["group_id"]) for comment in comments]

    with TemporaryDirectory(dir=data_dir) as temporary_dir:
        output_dir = Path(temporary_dir)
        write_csv(
            output_dir / "train.csv",
            ("post_1_id", "post_2_id", "label"),
            make_training_pairs(comments),
        )
        write_csv(
            output_dir / "posts.csv",
            ("post_id", "body"),
            ((comment["post_id"], comment["body"]) for comment in comments),
        )
        write_csv(
            output_dir / "test.csv",
            ("post_id",),
            ((post_id,) for post_id, _ in targets),
        )
        rng = Random(SEED)
        write_csv(
            output_dir / "sample_submission.csv",
            ("post_id", "group_id"),
            ((post_id, rng.randrange(SAMPLE_CLUSTER_COUNT)) for post_id, _ in targets),
        )
        write_csv(
            output_dir / "solution.csv",
            ("post_id", "group_id", "Usage"),
            ((post_id, subreddit_id, "Public") for post_id, subreddit_id in targets),
        )
        for path in output_dir.iterdir():
            path.replace(data_dir / path.name)


if __name__ == "__main__":
    main()
