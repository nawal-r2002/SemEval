#!/usr/bin/env python3
"""Score cached HyDE passages with the existing official BM25 and pytrec_eval."""
import argparse
import hashlib
import json
import sys
from pathlib import Path

from hyde import ROOT, benchmark_turns, deterministic_sample, load_cache

# Reuse the shared evaluator from the parent starter-kit directory.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from official_baseline import (OfficialBM25, calculate_retrieval_metrics,
                               load_corpus, restrict_to_corpus, topics_2a)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", type=Path, default=ROOT / "data/reteco_data")
    ap.add_argument("--cache", type=Path, default=ROOT / "data/generated_queries/hyde_v1")
    ap.add_argument("--out", type=Path, default=ROOT / "baselines_official/hyde_v1")
    ap.add_argument("--domains", nargs="+", help="default: all Track 2 domains")
    ap.add_argument("--split", choices=["train", "dev"], default="dev")
    ap.add_argument("--sample-per-domain", type=int,
                    help="score the same stable pseudo-random sample per domain")
    ap.add_argument("--seed", type=int, default=7650, help="sampling seed")
    ap.add_argument("--allow-partial", action="store_true", help="score cached turns only; smoke checks only")
    args = ap.parse_args()
    if args.sample_per_domain is not None and args.sample_per_domain < 1:
        ap.error("--sample-per-domain must be positive")
    root = args.data.resolve() / "track2_recor"
    domains = args.domains or sorted(p.name for p in root.iterdir() if p.is_dir())
    jobs = []
    # Validate coverage before spending time indexing any corpus.
    for domain in domains:
        ddir = root / domain
        path = args.cache / f"{domain}_{args.split}.jsonl"
        records = load_cache(path)
        benchmark_path = ddir / f"benchmark_{args.split}.json"
        current_queries, all_qids, gt = topics_2a(str(ddir), args.split)
        scoreable = set(all_qids)
        rows = [row for row in benchmark_turns(benchmark_path, domain)
                if row["qid"] in scoreable]
        rows = deterministic_sample(rows, args.sample_per_domain, args.seed, domain)
        expected = [row["qid"] for row in rows]
        missing = set(expected) - records.keys()
        if missing and not args.allow_partial:
            raise ValueError(f"{domain}: missing {len(missing)}/{len(expected)} passages. "
                             "Finish generation first, or use --allow-partial for a smoke check.")
        qids = [qid for qid in expected if qid in records]
        if not qids:
            raise ValueError(f"{domain}: no cached passages in {path}")
        configs = {tuple(records[q].get(k) for k in
                         ("model", "prompt_version", "reasoning_effort", "temperature",
                          "max_output_tokens")) for q in qids}
        if len(configs) != 1:
            raise ValueError(f"Mixed generation configurations in {path}")
        for row in rows:
            if row["qid"] in records and records[row["qid"]].get("input_hash") != row["input_hash"]:
                raise ValueError(f"Stale passage for {row['qid']}; prompt or input changed.")
        current_by_qid = dict(zip(all_qids, current_queries))
        baseline_queries = {
            "current": {qid: current_by_qid[qid] for qid in qids},
        }
        selection = json.dumps({"evaluation_version": 2, "qids": expected,
                                "sample_per_domain": args.sample_per_domain,
                                "seed": args.seed}, sort_keys=True).encode("utf-8")
        signature = hashlib.sha256(path.read_bytes() +
                                   (ddir / f"qrels_{args.split}.txt").read_bytes() +
                                   selection).hexdigest()
        jobs.append((domain, ddir, records, qids, gt, len(expected), signature,
                     baseline_queries))

    all_configs = {tuple(records[qids[0]].get(k) for k in
                         ("model", "prompt_version", "reasoning_effort", "temperature",
                          "max_output_tokens")) for _, _, records, qids, _, _, _, _ in jobs}
    if len(all_configs) != 1:
        raise ValueError("Selected domains use different generation configurations.")
    results = {}
    for domain, ddir, records, qids, gt, expected_count, signature, baseline_queries in jobs:
        out = args.out / domain
        out.mkdir(parents=True, exist_ok=True)
        result_path = out / f"results_{args.split}.json"
        if result_path.exists():
            previous = json.loads(result_path.read_text())
            if (previous.get("cache_signature") == signature and
                    previous.get("method_metrics")):
                results[domain] = previous
                print(f"[cached] {domain}: HyDE {previous['metrics']['NDCG@10']:.5f}",
                      flush=True)
                continue

        print(f"\n=== {domain}/{args.split}: {len(qids)}/{expected_count} turns ===", flush=True)
        generated_count = len(qids)
        doc_ids, documents = load_corpus(str(ddir / "documents.jsonl"), "doc_id")
        gt = restrict_to_corpus({q: gt[q] for q in qids}, set(doc_ids))
        qids = [q for q in qids if q in gt]
        if not qids:
            raise ValueError(f"{domain}: no topics have judgments within the corpus")
        bm25 = OfficialBM25(documents, doc_ids)
        query_sets = {
            method: [queries[qid] for qid in qids]
            for method, queries in baseline_queries.items()
        }
        query_sets["hyde"] = [records[qid]["hypothetical_answer"] for qid in qids]
        method_metrics = {}
        for method, queries in query_sets.items():
            scores = bm25.search(queries, qids, desc=method.replace("_", " ").title())
            method_metrics[method] = calculate_retrieval_metrics(scores, gt)
            run_path = out / f"run_{method}_{args.split}.trec"
            with run_path.open("w", encoding="utf-8") as f:
                for qid in qids:
                    for rank, (docid, score) in enumerate(
                            sorted(scores[qid].items(), key=lambda x: -x[1]), 1):
                        f.write(f"{qid}\tQ0\t{docid}\t{rank}\t{score:.9f}\t{method}\n")
        metrics = method_metrics["hyde"]
        record = {"domain": domain, "split": args.split,
                  "method": "sampled_query_comparison_bm25",
                  "model": records[qids[0]]["model"],
                  "prompt_version": records[qids[0]]["prompt_version"],
                  "sample_per_domain": args.sample_per_domain,
                  "sample_seed": args.seed,
                  "complete": generated_count == expected_count,
                  "expected_topics": expected_count, "generated_topics": generated_count,
                  "cache_signature": signature, "metrics": metrics,
                  "method_metrics": method_metrics}
        result_path.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
        results[domain] = record
        score_line = ", ".join(
            f"{method}={values['NDCG@10']:.5f}"
            for method, values in method_metrics.items()
        )
        print(f"{domain}: {score_line} ({metrics['num_topics']} scored turns)", flush=True)
        del bm25, documents, doc_ids, scores

    methods = ("current", "hyde")
    macro_by_method = {
        method: round(sum(r["method_metrics"][method]["NDCG@10"]
                          for r in results.values()) / len(results), 5)
        for method in methods
    }
    macro = macro_by_method["hyde"]
    summary = {"split": args.split, "complete": all(r["complete"] for r in results.values()),
               "sample_per_domain": args.sample_per_domain, "sample_seed": args.seed,
               "domains": len(results), "per_domain": results,
               "macro_ndcg_at_10": macro,
               "macro_ndcg_at_10_by_method": macro_by_method}
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / f"summary_{args.split}.json").write_text(json.dumps(summary, indent=2) + "\n")
    table = ["Domain,Current,HyDE,Scored turns,Expected turns,Complete"]
    table += [
        f"{domain},{record['method_metrics']['current']['NDCG@10']:.5f},"
        f"{record['method_metrics']['hyde']['NDCG@10']:.5f},"
        f"{record['metrics']['num_topics']},{record['expected_topics']},{record['complete']}"
        for domain, record in results.items()
    ]
    table += [f"Macro Average,{macro_by_method['current']:.5f},{macro:.5f},,,"]
    (args.out / f"results_{args.split}.csv").write_text("\n".join(table) + "\n")
    print(f"\nMacro nDCG@10 across {len(results)} domains: " +
          ", ".join(f"{method}={score:.5f}"
                    for method, score in macro_by_method.items()))
    print(f"Summary and report table: {args.out}")


if __name__ == "__main__":
    main()
