import csv
import re
from collections import Counter, defaultdict
from itertools import chain, combinations_with_replacement
from math import comb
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
SEED = 42

TASK_2_LABELS = ("politics", "nfl", "movies", "gaming")
TASK_2_GROUP_IDS = ("LTUZ", "QKYW", "BTCX", "EGSV")
TASK_1_SIZES = {"train": 1080, "test_a": 252, "test_b": 504}
TASK_2_SIZES = {"train": 20, "test_a": 200, "test_b": 500, "extra_train": 480}
MAX_POSTS_PER_THREAD = 4
TRAIN_PAIR_COUNT = 70_000
TEST_PAIR_COUNT = 30_000
PAIR_LABELS = ("different", "same")
REDDIT_LINK = re.compile(
    r"(?:https?://)?\b(?:(?:[\w-]+\.)?reddit\.com|redd\.it)/[^\s<>)\]]+",
    re.IGNORECASE,
)
COMMUNITY_MENTION = re.compile(r"(?<![\w/])/?r/[\w]+", re.IGNORECASE)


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
                    subreddit := subreddit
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


def write_csv(path, columns, rows):
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(columns)
        writer.writerows(rows)


def clean_body(body):
    body = REDDIT_LINK.sub("[reddit link]", body.strip())
    return COMMUNITY_MENTION.sub("[community]", body)


def body_key(body):
    return " ".join(body.casefold().split())


def sample_subtask_posts(source, group_recovery_posts):
    existing_ids = [comment["post_id"] for comment in group_recovery_posts]
    seen_bodies = {
        body_key(clean_body(comment["body"])) for comment in group_recovery_posts
    }

    with duckdb.connect() as connection:
        candidates = connection.execute(
            """
            WITH comments AS (
                SELECT id, link_id, subreddit, body FROM read_parquet($source)
            ), existing_threads AS (
                SELECT DISTINCT link_id
                FROM comments
                WHERE id IN (SELECT unnest($existing_ids))
            )
            SELECT id, link_id, subreddit, comments.body
            FROM comments ANTI JOIN existing_threads USING (link_id)
            WHERE subreddit IN (SELECT unnest($subreddits))
                AND id IS NOT NULL
                AND link_id IS NOT NULL
                AND length(trim(comments.body)) >= $min_characters
            ORDER BY hash(link_id, $seed), link_id, hash(id, $seed), id
            """,
            {
                "source": str(source),
                "existing_ids": existing_ids,
                "subreddits": SUBREDDITS,
                "min_characters": MIN_CHARACTERS,
                "seed": SEED,
            },
        ).fetchall()

    by_group = defaultdict(list)
    for post_id, thread_id, subreddit, raw_body in candidates:
        body = clean_body(raw_body)
        if len(body) >= MIN_CHARACTERS:
            by_group[subreddit].append((post_id, thread_id, body, body_key(body)))

    seen_ids = set()
    used_threads = set()
    tasks = []
    for groups, sizes in ((SUBREDDITS, TASK_1_SIZES), (TASK_2_LABELS, TASK_2_SIZES)):
        splits = {}
        for split, size in sizes.items():
            splits[split] = {}
            for group in groups:
                posts = []
                thread_counts = Counter()
                for post_id, thread_id, body, key in by_group[group]:
                    if (
                        post_id in seen_ids
                        or key in seen_bodies
                        or thread_id in used_threads
                        or thread_counts[thread_id] >= MAX_POSTS_PER_THREAD
                    ):
                        continue
                    seen_ids.add(post_id)
                    seen_bodies.add(key)
                    thread_counts[thread_id] += 1
                    posts.append(body)
                    if len(posts) == size:
                        break
                if len(posts) != size:
                    raise ValueError(
                        f"Found {len(posts)} posts for {group} in {split}, need {size}"
                    )
                used_threads.update(thread_counts)
                splits[split][group] = posts
        tasks.append(splits)
    return tasks


def assign_ids(splits, task, rng, start=1):
    records = [
        (split, group, body)
        for split, groups in splits.items()
        for group, bodies in groups.items()
        for body in bodies
    ]
    rng.shuffle(records)
    return {
        f"p{task}_{index:06d}": record
        for index, record in enumerate(records, start=start)
    }


def make_pairs(posts_by_group, pair_count, rng):
    strata = list(combinations_with_replacement(posts_by_group, 2))
    rng.shuffle(strata)
    quota, extra = divmod(pair_count, len(strata))

    pairs = []
    for index, (first_group, second_group) in enumerate(strata):
        first_posts = posts_by_group[first_group]
        second_posts = posts_by_group[second_group]
        same_group = first_group == second_group
        count = quota + (index < extra)
        capacity = (
            comb(len(first_posts), 2)
            if same_group
            else len(first_posts) * len(second_posts)
        )
        if count > capacity:
            raise ValueError(
                f"Too few distinct pairs for {first_group} and {second_group}"
            )

        seen = set()
        while len(seen) < count:
            if same_group:
                first, second = rng.sample(first_posts, 2)
            else:
                first, second = rng.choice(first_posts), rng.choice(second_posts)
            pair = tuple(sorted((first, second)))
            if pair not in seen:
                seen.add(pair)
                pairs.append((*pair, int(same_group)))

    rng.shuffle(pairs)
    return pairs


def build_task_1(splits, rng):
    posts = assign_ids(splits, 1, rng)
    train_posts = defaultdict(list)
    test_posts = defaultdict(list)
    for post_id, (split, group, _) in posts.items():
        pool = train_posts if split == "train" else test_posts
        pool[group].append(post_id)

    train = make_pairs(train_posts, TRAIN_PAIR_COUNT, rng)
    test = make_pairs(test_posts, TEST_PAIR_COUNT, rng)
    return ((post_id, body) for post_id, (_, _, body) in posts.items()), train, test


def build_task_2(splits, rng):
    # Assign the original IDs first so adding training examples preserves the test set.
    original_splits = {
        split: groups for split, groups in splits.items() if split != "extra_train"
    }
    posts = assign_ids(original_splits, 2, rng)
    posts.update(
        assign_ids({"train": splits["extra_train"]}, 2, rng, start=len(posts) + 1)
    )
    group_ids = dict(zip(TASK_2_LABELS, TASK_2_GROUP_IDS, strict=True))
    train = [
        (post_id, group_ids[group])
        for post_id, (split, group, _) in posts.items()
        if split == "train"
    ]
    test = [
        (post_id, "", group_ids[group])
        for post_id, (split, group, _) in posts.items()
        if split != "train"
    ]
    return ((post_id, body) for post_id, (_, _, body) in posts.items()), train, test


def build_task_3(comments, rng):
    shuffled = comments.copy()
    rng.shuffle(shuffled)
    post_ids = {
        comment["post_id"]: f"p3_{index:06d}"
        for index, comment in enumerate(shuffled, start=1)
    }
    posts = [
        (post_ids[comment["post_id"]], clean_body(comment["body"]))
        for comment in shuffled
    ]
    by_group = defaultdict(list)
    for comment in shuffled:
        by_group[comment["subreddit"]].append(post_ids[comment["post_id"]])

    test = [
        (post_id, "", label)
        for label, group in enumerate(SUBREDDITS)
        for post_id in by_group[group]
    ]
    rng.shuffle(test)
    return posts, (), test


def write_competition(out, tasks):
    write_csv(
        out / "posts.csv",
        ("post_id", "body"),
        chain.from_iterable(posts for posts, _, _ in tasks),
    )
    (_, pairs, _), (_, groups, _), _ = tasks
    write_csv(out / "groups.csv", ("post_id", "group_id"), groups)
    write_csv(
        out / "post_pairs.csv",
        ("post_1_id", "post_2_id", "label"),
        ((first, second, PAIR_LABELS[label]) for first, second, label in pairs),
    )

    columns = ("row_id", "task", "post_1_id", "post_2_id")
    test_rows = [
        (f"{task}_{index:06d}", task, *row)
        for task, (_, _, test) in enumerate(tasks, start=1)
        for index, row in enumerate(test, start=1)
    ]
    write_csv(
        out / "test.csv",
        columns,
        ((row_id, task, first, second) for row_id, task, first, second, _ in test_rows),
    )
    write_csv(
        out / "solution.csv",
        ("row_id", "prediction", "Usage"),
        ((row_id, label, "Public") for row_id, _, _, _, label in test_rows),
    )
    sample_predictions = {1: 2 / 9, 2: TASK_2_GROUP_IDS[0], 3: "cluster"}
    write_csv(
        out / "sample_submission.csv",
        ("row_id", "prediction"),
        ((row_id, sample_predictions[task]) for row_id, task, *_ in test_rows),
    )


def main():
    problem_dir = Path(__file__).resolve().parent
    source = download_source(problem_dir)
    group_recovery_posts = sample_comments(source)
    task_1, task_2 = sample_subtask_posts(source, group_recovery_posts)
    tasks = (
        build_task_1(task_1, Random(SEED)),
        build_task_2(task_2, Random(SEED)),
        build_task_3(group_recovery_posts, Random(SEED)),
    )

    data_dir = problem_dir / "data"
    data_dir.mkdir(exist_ok=True)
    with TemporaryDirectory(dir=data_dir) as temporary_dir:
        output = Path(temporary_dir)
        write_competition(output, tasks)
        for path in output.iterdir():
            path.replace(data_dir / path.name)


if __name__ == "__main__":
    main()
