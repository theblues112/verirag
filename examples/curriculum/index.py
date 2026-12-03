import os
from argparse import ArgumentParser
from pathlib import Path

from dotenv import load_dotenv

from examples.curriculum.retrieval import EMBED_MODEL, build_index
from examples.curriculum.storage import INDEXES, PROCESSED, load_corpus


def main():
    load_dotenv()
    parser = ArgumentParser()
    parser.add_argument("--variant", choices=("structured", "baseline"), default="structured")
    parser.add_argument("--processed", type=Path, default=PROCESSED)
    parser.add_argument("--indexes", type=Path, default=INDEXES)
    args = parser.parse_args()
    chunks, _, manifest = load_corpus(args.processed, args.variant)
    build_index(chunks, manifest, args.indexes / args.variant, args.variant,
                os.getenv("VERIRAG_EMBED_MODEL", EMBED_MODEL), os.getenv("VERIRAG_EMBED_REVISION"))


if __name__ == "__main__":
    main()
