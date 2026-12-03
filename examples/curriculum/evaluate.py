import os
from argparse import ArgumentParser
from pathlib import Path

from dotenv import load_dotenv

from examples.curriculum.freeze_benchmark import BENCHMARK
from examples.curriculum.runner import evaluate
from examples.curriculum.pipeline import Pipeline
from examples.curriculum.storage import INDEXES, PROCESSED, RESULTS


def main():
    load_dotenv()
    parser = ArgumentParser()
    parser.add_argument("--split", choices=("dev", "test"), default="test")
    parser.add_argument("--processed", type=Path, default=PROCESSED)
    parser.add_argument("--benchmarks", type=Path, default=BENCHMARK)
    parser.add_argument("--indexes", type=Path, default=INDEXES)
    parser.add_argument("--output", type=Path, default=RESULTS / "latest.json")
    parser.add_argument("--repetitions", type=int, default=1)
    parser.add_argument("--sparse-only", action="store_true")
    parser.add_argument("--compare-chunking", action="store_true")
    args = parser.parse_args()
    if args.repetitions < 1:
        parser.error("--repetitions must be positive")
    service = Pipeline(args.processed, args.indexes, not args.sparse_only)
    baseline = Pipeline(args.processed, args.indexes, not args.sparse_only, "baseline") if args.compare_chunking else None
    result = evaluate(service, args.benchmarks, args.output, args.split, args.repetitions, args.sparse_only, baseline)
    print(f"Saved {len(result['cases'])} case results to {args.output}")


if __name__ == "__main__":
    main()
