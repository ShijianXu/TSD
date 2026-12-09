"""Score eval.py outputs: accuracy (pass@1 for code) and mean NFE for every setting under a root.

Usage:
    python score.py eval_results/gsm8k_llada_gsm8k_L256_checkpoint-1500

Each directory holding *_generations.json files (one per rank) is one setting. Math/reasoning
benchmarks are scored by parse_and_get_acc.py, code benchmarks by parser_json.py (which executes
the unit tests).
"""

import argparse
import contextlib
import glob
import io
import json
import os
import re

import parse_and_get_acc
import parser_json

CODE_TASKS = ("humaneval", "mbpp")


def score_dir(directory):
    files = glob.glob(os.path.join(directory, "*_generations.json"))
    task = os.path.basename(files[0]).split("_", 1)[0]
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        if task.startswith(CODE_TASKS):
            parser_json.aggregate_results(directory=directory, save_detailed=False)
        else:
            parse_and_get_acc.aggregate_results(directory=directory)
    m = re.search(r"([0-9]+\.[0-9]+)%", buf.getvalue())
    acc = float(m.group(1)) if m else float("nan")

    nfes = [g["nfe"] for fp in files for g in json.load(open(fp))["generations"] if g.get("nfe") is not None]
    nfe = sum(nfes) / len(nfes) if nfes else float("nan")
    return task, acc, nfe


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("root", help="directory searched recursively for *_generations.json")
    args = parser.parse_args()

    dirs = sorted({os.path.dirname(f) for f in glob.glob(f"{args.root}/**/*_generations.json", recursive=True)})
    if not dirs:
        raise SystemExit(f"no *_generations.json found under {args.root}")

    print(f"{'setting':<60} {'task':>14} {'acc (%)':>9} {'mean NFE':>9}")
    print("-" * 95)
    for d in dirs:
        task, acc, nfe = score_dir(d)
        print(f"{os.path.relpath(d, args.root):<60} {task:>14} {acc:>9.2f} {nfe:>9.2f}")


if __name__ == "__main__":
    main()
