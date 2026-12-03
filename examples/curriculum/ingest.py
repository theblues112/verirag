from argparse import ArgumentParser
from pathlib import Path

from dotenv import load_dotenv

from examples.curriculum.ingestion import extract
from examples.curriculum.storage import PROCESSED, RAW


def main():
    load_dotenv()
    parser = ArgumentParser()
    parser.add_argument("--pdf", type=Path, default=RAW)
    parser.add_argument("--output", type=Path, default=PROCESSED)
    parser.add_argument("--tokenizer", help="Fast Hugging Face tokenizer ID or local path")
    args = parser.parse_args()
    tokenizer = None
    if args.tokenizer:
        from transformers import AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(args.tokenizer, use_fast=True)
        if not tokenizer.is_fast:
            parser.error("--tokenizer must support offset mapping")
    print(extract(args.pdf, args.output, tokenizer, args.tokenizer)["counts"])


if __name__ == "__main__":
    main()
