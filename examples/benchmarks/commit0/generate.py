"""Turn the commit0 dataset into Harbor tasks.

    python examples/benchmarks/commit0/generate.py <output> --repo minitorch

Each task runs in the published commit0 image without its git history, which
holds the reference solution, and without network. The tests are run in a fresh
container that gets only the source directory from the agent. The score is the
share of commit0's own list of tests that passed.
"""

import argparse
import bz2
import io
import json
import re
import shutil
import tarfile
import urllib.request
from pathlib import Path
from typing import Any

TEMPLATE = Path(__file__).parent / "template"
DATASET = (
    "https://datasets-server.huggingface.co/rows?dataset=wentingzhao/commit0_combined"
    "&config=default&split=test&offset=0&length=100"
)
TEST_IDS = (
    "https://raw.githubusercontent.com/commit-0/commit0/main/commit0/data/test_ids/"
    "{name}.bz2"
)
ARCHIVE = "https://codeload.github.com/{repo}/tar.gz/{commit}"


REPOSITORY = re.compile(r"[\w.-]+/\w[\w.-]*")
COMMIT = re.compile(r"[0-9a-f]{40}")
TEXT = re.compile(r"[\w./:@=,+ -]*")
"""Nothing that could end a string of the task's files or start a command."""


def check(row: dict[str, Any]) -> None:
    """Refuse a row that could write outside its task or run commands of its own."""
    texts = [row["src_dir"], row["test"]["test_dir"], row["test"]["test_cmd"]]
    if not (
        REPOSITORY.fullmatch(row["repo"])
        and COMMIT.fullmatch(row["base_commit"])
        and COMMIT.fullmatch(row["reference_commit"])
        and all(TEXT.fullmatch(text) and ".." not in text for text in texts)
        and '"' not in row["setup"]["specification"]
        and row["setup"]["specification"].isprintable()
    ):
        raise ValueError(f"Unexpected values in the dataset: {row['repo']!r}")


def fetch(url: str) -> bytes:
    with urllib.request.urlopen(url, timeout=60) as response:
        return response.read()


def load_dataset() -> list[dict[str, Any]]:
    page = json.loads(fetch(DATASET))
    if page["num_rows_total"] > len(page["rows"]):
        raise RuntimeError("The dataset no longer fits in one page")
    return [row["row"] for row in page["rows"]]


def reference_source(repo: str, commit: str, source_dir: str) -> bytes:
    """The source directory at the reference commit, as a `.tar.gz`."""
    packed = io.BytesIO()
    with (
        tarfile.open(
            fileobj=io.BytesIO(fetch(ARCHIVE.format(repo=repo, commit=commit)))
        ) as archive,
        tarfile.open(fileobj=packed, mode="w:gz") as solution,
    ):
        for member in archive:
            _, _, path = member.name.partition("/")
            if path.startswith(f"{source_dir}/"):
                member.name = path.removeprefix(f"{source_dir}/")
                solution.addfile(member, archive.extractfile(member))
    return packed.getvalue()


def write_task(
    row: dict[str, Any], output: Path, *, agent_timeout: int, test_timeout: int
) -> Path:
    check(row)
    name: str = row["repo"].split("/")[-1].lower()
    source_dir: str = row["src_dir"].strip("/")
    values: dict[str, Any] = {
        "name": name,
        "image": f"wentingzhao/{name}:v0",
        "repo": row["repo"],
        "base_commit": row["base_commit"],
        "reference_commit": row["reference_commit"],
        "specification": row["setup"]["specification"],
        "source_dir": source_dir,
        "test_dir": row["test"]["test_dir"],
        "test_cmd": row["test"]["test_cmd"],
        "agent_timeout": agent_timeout,
        "timeout": test_timeout,
        "verifier_timeout": test_timeout + 120,
    }

    task = output / name
    if task.exists():
        shutil.rmtree(task)
    for directory in ("environment", "solution", "tests"):
        (task / directory).mkdir(parents=True)
    for source, target in {
        "task.toml.in": "task.toml",
        "instruction.md": "instruction.md",
        "Dockerfile": "environment/Dockerfile",
        "test.sh": "tests/test.sh",
        "solve.sh": "solution/solve.sh",
    }.items():
        text = (TEMPLATE / source).read_text(encoding="utf-8")
        (task / target).write_text(text.format_map(values), encoding="utf-8")
    shutil.copy(TEMPLATE / "scrub.sh", task / "environment")
    for script in ("restore.py", "score.py"):
        shutil.copy(TEMPLATE / script, task / "tests")
    test_ids = bz2.decompress(fetch(TEST_IDS.format(name=name.replace(".", "-"))))
    (task / "tests/test_ids.txt").write_bytes(test_ids)
    (task / "solution/source.tar.gz").write_bytes(
        reference_source(row["repo"], row["reference_commit"], source_dir)
    )
    return task


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("output", type=Path)
    parser.add_argument("--repo", action="append", help="e.g. minitorch; all if absent")
    parser.add_argument("--agent-timeout", type=int, default=7200)
    parser.add_argument("--test-timeout", type=int, default=1800)
    args = parser.parse_args()

    rows = load_dataset()
    names = {row["repo"].split("/")[-1].lower(): row for row in rows}
    if unknown := set(args.repo or ()) - set(names):
        parser.error(f"unknown repositories: {', '.join(sorted(unknown))}")
    for name in args.repo or sorted(names):
        task = write_task(
            names[name],
            args.output,
            agent_timeout=args.agent_timeout,
            test_timeout=args.test_timeout,
        )
        print(task)


if __name__ == "__main__":
    main()
