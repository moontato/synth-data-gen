"""
Splits a JSONL dataset into train + eval files.

Usage:
    python split_eval.py caveman_data.jsonl --eval-frac 0.08
"""

import json
import random
import argparse
from pathlib import Path

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("input_file", type=str, help="Path to the full JSONL dataset")
    parser.add_argument("--eval-frac", type=float, default=0.08,
                         help="Fraction of lines to hold out for eval (default 0.08 = 8%%)")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    path = Path(args.input_file)
    lines = [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]

    random.seed(args.seed)
    random.shuffle(lines)

    n_eval = max(1, int(len(lines) * args.eval_frac))
    eval_lines = lines[:n_eval]
    train_lines = lines[n_eval:]

    train_path = path.with_name(path.stem + "_train.jsonl")
    eval_path = path.with_name(path.stem + "_eval.jsonl")

    with open(train_path, "w", encoding="utf-8") as f:
        for obj in train_lines:
            f.write(json.dumps(obj, ensure_ascii=False) + "\n")

    with open(eval_path, "w", encoding="utf-8") as f:
        for obj in eval_lines:
            f.write(json.dumps(obj, ensure_ascii=False) + "\n")

    print(f"Total lines: {len(lines)}")
    print(f"Train: {len(train_lines)} -> {train_path}")
    print(f"Eval:  {len(eval_lines)} -> {eval_path}")

if __name__ == "__main__":
    main()
