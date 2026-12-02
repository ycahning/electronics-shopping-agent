"""Measure the checked-in Electronics adapter on nested slices of real assets."""

import argparse
import csv
import gzip
import hashlib
import json
import math
import platform
import random
import resource
import sqlite3
import statistics
import subprocess
import sys
import tempfile
from collections import Counter
from itertools import islice
from pathlib import Path
from time import perf_counter

QUERIES = (
    ("", "40"),
    ("wireless earbuds", "40"),
    ("hdmi cable", "15"),
    ("usb hub", "30"),
    ("smart plug", "40"),
    ("portable monitor", "150"),
)
PASSES = 20
INDEX_REPEATS = 3


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def distribution(values):
    ordered = sorted(values)
    return {
        "n": len(ordered),
        "p50": round(statistics.median(ordered), 5),
        "p95": round(ordered[math.ceil(0.95 * len(ordered)) - 1], 5),
        "max": round(ordered[-1], 5),
    }


def worker(repo, folder):
    sys.path.insert(0, str(repo))
    from shopping_agent.electronics import ElectronicsCatalog

    inputs = json.loads((folder / "inputs.json").read_text())
    start = perf_counter()
    catalog = ElectronicsCatalog(
        folder,
        rankings_path=folder / "rankings.json",
        reviews_path=folder / "reviews.json.gz",
    )
    startup = perf_counter() - start
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    if sys.platform != "darwin":
        rss *= 1024
    ids = inputs["lookup_ids"]
    calls = [
        (
            "search_products",
            {"query": q, "max_price_usd": cap, "category": "Electronics", "limit": 12},
        )
        for q, cap in QUERIES
    ]
    calls += [("get_products", {"ids": ids}), ("get_product_evidence", {"ids": ids})]
    durations = {action: [] for action, _ in calls}
    statuses = Counter()
    for repeat in range(PASSES + 1):
        for action, args in calls:
            tick = perf_counter()
            reply = catalog.call(action, args)
            elapsed = 1000 * (perf_counter() - tick)
            if reply.status == "ERROR":
                raise RuntimeError(f"{action} failed: {reply.error_code}")
            if action == "get_products":
                assert len(reply.products) == len(ids)
            if action == "get_product_evidence":
                assert {entry.product_id for entry in reply.evidence} == set(ids)
            if repeat:
                durations[action].append(elapsed)
                statuses[f"{action}/{reply.status}"] += 1
    return {
        "startup_seconds": startup,
        "startup_peak_rss_mib": rss / 2**20,
        "call_ms": durations,
        "call_status_counts": dict(statuses),
    }


def prepare(repo, source, reviews_path, temp_root):
    sys.path.insert(0, str(repo))
    from shopping_agent.electronics import _catalog_rows

    validated = list(_catalog_rows(source.read_bytes()))
    titled_ids = {row[0] for row in validated}
    assert len(titled_ids) == len(validated)
    with gzip.open(reviews_path, "rt", encoding="utf-8") as stream:
        reviews = json.load(stream)
    assert reviews["catalog_sha256"] == digest(source)
    review_entries = reviews["excerpts"]
    assert set(review_entries) <= titled_ids
    source_lines = [line for entries in review_entries.values() for line, _ in entries]
    assert all(0 < line <= reviews["complete_source_rows"] for line in source_lines)
    assert len(set(source_lines)) == len(source_lines)
    assert max(map(len, review_entries.values())) <= 4
    lookup_ids = sorted(review_entries)[:3]
    assert len(lookup_ids) == 3
    with source.open(newline="", encoding="utf-8") as stream:
        reader = csv.DictReader(stream, strict=True)
        fields = reader.fieldnames
        raw_rows = list(reader)
    assert len({row["parent_asin"] for row in raw_rows}) == len(raw_rows)
    titled = [row for row in raw_rows if row["parent_asin"] in titled_ids]
    lookup_set = set(lookup_ids)
    remaining = [row for row in titled if row["parent_asin"] not in lookup_set]
    random.Random(200).shuffle(remaining)
    anchored = [row for row in titled if row["parent_asin"] in lookup_set]
    sizes = (50_000, 100_000, len(titled))
    assert sizes[0] < sizes[1] < sizes[2]
    for size in sizes:
        dest = temp_root / str(size)
        (dest / "data").mkdir(parents=True)
        csv_path = dest / "data/item_catalog.csv"
        if size == sizes[-1]:
            csv_path.symlink_to(source)
            slice_ids = titled_ids
        else:
            selected = [*anchored, *islice(remaining, size - len(anchored))]
            with csv_path.open("w", newline="", encoding="utf-8") as stream:
                writer = csv.DictWriter(stream, fieldnames=fields)
                writer.writeheader()
                writer.writerows(selected)
            slice_ids = {row["parent_asin"] for row in selected}
        subset = {
            key: value for key, value in review_entries.items() if key in slice_ids
        }
        version = digest(csv_path)
        ranking = {
            "schema_version": 1,
            "catalog_sha256": version,
            "model_sha256": {"ncf": "0" * 64, "tiger": "0" * 64},
            "rankings": {"benchmark-fixture": lookup_ids},
        }
        (dest / "rankings.json").write_text(json.dumps(ranking))
        if size == sizes[-1]:
            (dest / "reviews.json.gz").symlink_to(reviews_path)
        else:
            with gzip.open(dest / "reviews.json.gz", "wt", encoding="utf-8") as stream:
                json.dump(
                    {**reviews, "catalog_sha256": version, "excerpts": subset}, stream
                )
        (dest / "inputs.json").write_text(json.dumps({"lookup_ids": lookup_ids}))
    return sizes, {
        "csv_rows": len(raw_rows),
        "titled_products": len(titled),
        "unique_raw_parent_asins": len(raw_rows),
        "price_verified_count": sum(row[5] is not None for row in validated),
        "price_unknown_count": sum(row[5] is None for row in validated),
        "rating_count_missing": sum(row[6] is None for row in validated),
        "average_rating_unavailable": sum(row[7] is None for row in validated),
        "review_covered_products": len(review_entries),
        "unique_review_excerpts": len(source_lines),
        "orphan_review_products": 0,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, required=True)
    parser.add_argument("--catalog", type=Path)
    parser.add_argument("--reviews", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--worker", type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args()
    repo = args.repo.resolve()
    if args.worker:
        print(json.dumps(worker(repo, args.worker)))
        return
    if not (args.catalog and args.reviews and args.output):
        parser.error("--catalog, --reviews and --output are required")
    with tempfile.TemporaryDirectory(prefix="dsc200-catalog-scale-") as folder:
        temporary = Path(folder)
        sizes, data_quality = prepare(
            repo, args.catalog.resolve(), args.reviews.resolve(), temporary
        )
        samples = {size: [] for size in sizes}
        for repeat in range(INDEX_REPEATS):
            for size in (*sizes[repeat:], *sizes[:repeat]):
                result = subprocess.check_output(
                    [
                        sys.executable,
                        __file__,
                        "--repo",
                        str(repo),
                        "--worker",
                        str(temporary / str(size)),
                    ],
                    text=True,
                )
                samples[size].append(json.loads(result))
        measurements = [
            {
                "titled_products": size,
                "startup_median_seconds": round(
                    statistics.median(run["startup_seconds"] for run in runs), 4
                ),
                "startup_peak_rss_median_mib": round(
                    statistics.median(run["startup_peak_rss_mib"] for run in runs), 3
                ),
                "call_ms": {
                    action: distribution(
                        [value for run in runs for value in run["call_ms"][action]]
                    )
                    for action in runs[0]["call_ms"]
                },
                "processes": runs,
            }
            for size, runs in samples.items()
        ]
    result = {
        "environment": {
            "machine": platform.machine(),
            "os": platform.system(),
            "python": platform.python_version(),
            "sqlite": sqlite3.sqlite_version,
        },
        "source_commit": subprocess.check_output(
            ["git", "-C", str(repo), "rev-parse", "HEAD"], text=True
        ).strip(),
        "source_electronics_sha256": digest(repo / "shopping_agent/electronics.py"),
        "catalog_sha256": digest(args.catalog),
        "review_export_sha256": digest(args.reviews),
        "method": {
            "startup": "Fresh single-process in-memory catalog and review adapter initialization; OS file cache not flushed. Peak RSS is whole-process through index construction.",
            "sizes": "Nested real-row subsets, same forced three reviewed products, Random(200); original full CSV and review export at the largest size.",
            "warm_operations": "One warm-up pass and 20 measured rounds per process. Six fixed searches and one fixed three-ID lookup per detail/review round.",
            "queries_and_usd_caps": QUERIES,
            "processes_per_size": INDEX_REPEATS,
            "excludes": "Ollama, checkpoint inference, retraining, concurrency, and network or browser timing.",
        },
        "data_quality": data_quality,
        "measurements": measurements,
    }
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    for row in measurements:
        print(
            row["titled_products"],
            row["startup_median_seconds"],
            row["startup_peak_rss_median_mib"],
            row["call_ms"],
        )
    print(data_quality)


if __name__ == "__main__":
    main()
