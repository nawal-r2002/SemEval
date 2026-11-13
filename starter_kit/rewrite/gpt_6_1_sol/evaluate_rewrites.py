#!/usr/bin/env python3
"""Validate GPT coverage and run the original rewrite evaluator unchanged."""
import argparse
import csv
import json
import os
from pathlib import Path
import sys

from generate_rewrites import (CONFIG, HERE, KIT, ROOT, read_cache,
                               rows_for_split, validate_cache)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--prompt", choices=["appender", "expansion"], required=True)
    ap.add_argument("--split", choices=["train", "dev"], default="dev")
    ap.add_argument("--data", type=Path, default=ROOT / "data/reteco_data")
    ap.add_argument("--rewrites", type=Path, help="default: this variant's generated cache")
    ap.add_argument("--out", type=Path, help="result directory; default: ignored data/rewrite_results_sol")
    ap.add_argument("--validate-only", action="store_true", help="check cache without retrieval")
    args = ap.parse_args()
    data = args.data.resolve()
    cache_path = (args.rewrites or HERE / f"rewrites_{args.split}_{args.prompt}.jsonl").resolve()
    records = read_cache(cache_path)
    rows = rows_for_split(data, args.split, args.prompt)
    validate_cache(rows, records, require_complete=True)
    print(f"Validated {len(records)}/{len(rows)} {args.split} rewrites ({args.prompt}).", flush=True)
    if args.validate_only:
        return

    # The original evaluator imports official_baseline and writes into its cwd.
    sys.path.insert(0, str(KIT))
    import eval_rewrites
    out = (args.out or ROOT / "data/rewrite_results_sol" / args.split / args.prompt).resolve()
    out.mkdir(parents=True, exist_ok=True)
    original_cwd, original_argv = Path.cwd(), sys.argv
    try:
        os.chdir(out)
        sys.argv = ["eval_rewrites.py", "--data", str(data), "--split", args.split,
                    "--kit", str(KIT), "--rewrites", str(cache_path)]
        eval_rewrites.main()
    finally:
        os.chdir(original_cwd)
        sys.argv = original_argv
    result_path = out / f"results_{args.split}.json"
    results = json.loads(result_path.read_text())
    results["generation"] = {**CONFIG, "variant": args.prompt, "questions": len(rows)}
    result_path.write_text(json.dumps(results, indent=2) + "\n")
    methods = ("current", "hist", "rewrite", "rewrite_hist")
    csv_path = out / f"results_{args.split}.csv"
    with csv_path.open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["Domain", "Current", "Full History", "Rewrite", "Rewrite + History"])
        for domain, scores in results["per_domain"].items():
            writer.writerow([domain] + [f"{scores[m]:.5f}" for m in methods])
        writer.writerow(["Macro Average"] + [f"{results['averages'][m]:.5f}" for m in methods])
    print("Macro nDCG@10: " + ", ".join(
        f"{m}={results['averages'][m]:.5f}" for m in methods), flush=True)
    print(f"Results: {result_path}\nTable: {csv_path}", flush=True)


if __name__ == "__main__":
    main()
