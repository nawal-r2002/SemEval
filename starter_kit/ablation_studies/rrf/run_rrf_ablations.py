#!/usr/bin/env python3
"""Run full RRF fusion or component ablations over saved GPT query artifacts.

Flow: validate generated text -> retrieve/cache each component -> fuse -> score.
Only compact results are written beside the script. Large ranking caches live
under ignored data/rrf_cache/. This script never generates text or calls an API.
"""
import argparse
from collections import defaultdict
import csv
import gzip
import hashlib
import json
import math
from pathlib import Path
import sys
from time import perf_counter
from uuid import uuid4

HERE = Path(__file__).resolve().parent
KIT = HERE.parents[1]
ROOT = KIT.parent
# Reuse existing query validation and retrieval code from the starter kit.
# generate_rewrites also exposes the shared HyDE helpers on the import path.
sys.path.insert(0, str(KIT))
sys.path.insert(0, str(KIT / "rewrite/gpt_6_1_sol"))
from generate_rewrites import read_cache, rows_for_split, validate_cache
from hyde import benchmark_turns, load_cache
from official_baseline import (OfficialBM25, load_corpus, restrict_to_corpus,
                               topics_2a, topics_2a_hist)
import pytrec_eval

COMPONENTS = {
    "history": "Current question plus full stored history; no LLM.",
    "appender": "GPT-6.1 Sol appender rewrite plus full history at retrieval.",
    "expansion": "GPT-6.1 Sol expanded query plus full history at retrieval.",
    "hyde": "GPT-6.1 Sol passage alone; history used during generation.",
}
CACHE_VERSION = 1
METRIC_NAMES = ("NDCG@10", "Recall@100", "Recall@1000", "MRR@10")


def file_hash(path):
    """Hash a file in chunks so large corpora need not be read into memory twice."""
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def fingerprint(value):
    """Make a reproducible identifier for a configuration or retrieval input."""
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False,
                                     allow_nan=False).encode()).hexdigest()


def write_json(path, value):
    """Replace the destination only after its complete JSON has been written."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + f".{uuid4().hex}.tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def prepare_jobs(args):
    """Validate every selected input before indexing or writing experiment outputs."""
    root = args.data / "track2_recor"
    available = sorted(p.name for p in root.iterdir() if p.is_dir())
    domains = args.domains or available
    if not domains or len(set(domains)) != len(domains) or set(domains) - set(available):
        raise ValueError("Choose unique domain names present in data/track2_recor")
    rewrites = {}
    sources = {}
    for variant in ("appender", "expansion"):
        if variant not in args.components:
            continue
        path = getattr(args, variant) or (
            KIT / f"rewrite/gpt_6_1_sol/rewrites_{args.split}_{variant}.jsonl")
        if not path.is_file():
            raise ValueError(
                f"Missing {variant} queries: {path}\nGenerate them separately with "
                f"starter_kit/rewrite/gpt_6_1_sol/generate_rewrites.py "
                f"--prompt {variant} --split {args.split}, or provide --{variant} FILE. "
                "This evaluation runner never calls the API.")
        records = read_cache(path)
        rows = rows_for_split(args.data, args.split, variant)
        # A --domains run can use either the full split cache or a domain subset.
        rows = [r for r in rows if r["domain"] in domains]
        selected = {key: r for key, r in records.items() if r["domain"] in domains}
        validate_cache(rows, selected, require_complete=True)
        rewrites[variant] = selected
        sources[variant] = {"path": str(path.resolve()), "sha256": file_hash(path)}

    jobs = []
    hyde_configs = set()
    for domain in domains:
        ddir = root / domain
        current, qids, gold = topics_2a(str(ddir), args.split)
        history, history_ids, _ = topics_2a_hist(str(ddir), args.split)
        if qids != history_ids or not qids:
            raise ValueError(f"{domain}: inconsistent or empty question selection")
        query_sets = {}
        if "history" in args.components:
            query_sets["history"] = history
        for variant, records in rewrites.items():
            # Match eval_rewrites.py exactly: replace the original question with
            # its rewrite, preserving the official history label and separator.
            query_sets[variant] = [
                records[(args.split, domain, qid)]["rewrite"] + hist[len(original):]
                for qid, original, hist in zip(qids, current, history)
            ]
        domain_sources = dict(sources)
        if "hyde" in args.components:
            path = args.hyde_cache / f"{domain}_{args.split}.jsonl"
            if not path.is_file():
                raise ValueError(f"Missing HyDE passages: {path}; generate them separately or set --hyde-cache")
            records = load_cache(path)
            rows = {r["qid"]: r for r in benchmark_turns(
                ddir / f"benchmark_{args.split}.json", domain)}
            for qid in qids:
                record = records.get(qid)
                if (not record or record.get("model") != "gpt-6.1-sol"
                        or record.get("domain") != domain or record.get("split") != args.split
                        or record.get("input_hash") != rows[qid]["input_hash"]):
                    raise ValueError(f"{domain}/{qid}: missing, stale, or incompatible GPT HyDE passage")
                hyde_configs.add(tuple(record.get(k) for k in (
                    "model", "prompt_version", "reasoning_effort", "temperature", "max_output_tokens")))
            # HyDE already used history during generation. Search with the
            # passage alone, matching our completed standalone HyDE experiments.
            query_sets["hyde"] = [records[qid]["hypothetical_answer"] for qid in qids]
            domain_sources["hyde"] = {"path": str(path.resolve()), "sha256": file_hash(path)}
        jobs.append({"domain": domain, "dir": ddir, "qids": qids,
                     "gold": gold, "queries": query_sets, "sources": domain_sources})
    if len(hyde_configs) > 1:
        raise ValueError("Mixed HyDE generation configurations")
    return jobs


def validate_rankings(rankings, qids, doc_ids, depth):
    """Reject partial caches and duplicate, unordered, or foreign documents."""
    if set(rankings) != set(qids):
        raise ValueError("Cached rankings do not cover the expected questions")
    count = min(depth, len(doc_ids))
    for pairs in rankings.values():
        if len(pairs) != count:
            raise ValueError("Cached rankings have the wrong retrieval depth")
        seen = set()
        previous = math.inf
        for docid, score in pairs:
            if (docid in seen or docid not in doc_ids or not math.isfinite(score)
                    or score > previous):
                raise ValueError("Invalid cached ranking")
            seen.add(docid)
            previous = score


def load_rankings(path, signature, qids, doc_ids, depth):
    """Return a valid local cache, or None when retrieval must be repeated."""
    if not path.is_file():
        return None
    try:
        with gzip.open(path, "rt", encoding="utf-8") as stream:
            value = json.load(stream)
        if value["signature"] != signature:
            return None
        rankings = value["rankings"]
        validate_rankings(rankings, qids, doc_ids, depth)
        return rankings
    except (OSError, EOFError, ValueError, KeyError, TypeError):
        print(f"Ignoring invalid local cache: {path}", flush=True)
        return None


def save_rankings(path, signature, rankings):
    """Compress rankings locally and publish the completed file atomically."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + f".{uuid4().hex}.tmp")
    with gzip.open(temporary, "wt", encoding="utf-8") as stream:
        json.dump({"signature": signature, "rankings": rankings}, stream,
                  separators=(",", ":"), allow_nan=False)
    temporary.replace(path)


def fuse(rankings, qids, weights, k, depth):
    """Sum weight / (k + rank) across lists; BM25 score magnitudes are unused.

    Removing a component from weights removes its list from fusion. Components
    default to weight 1; changing k or weights does not require new retrieval.
    """
    fused = {}
    for qid in qids:
        scores = defaultdict(float)
        for component, weight in weights.items():
            for rank, (docid, _) in enumerate(rankings[component][qid], 1):
                scores[docid] += weight / (k + rank)
        # Document ID breaks ties reproducibly; preserve true RRF scores.
        fused[qid] = dict(sorted(scores.items(), key=lambda item: (-item[1], item[0]))[:depth])
    return fused


def score_run(run, gold):
    """Score rankings, with MRR explicitly limited to the first ten documents.

    Uncut recip_rank would reward first hits below rank 10. Instead, give that
    evaluator only the top ten, using trec_eval's descending document-ID order
    for equal scores. All metrics use the same gold relevance judgments.
    """
    results = pytrec_eval.RelevanceEvaluator(
        gold, {"ndcg_cut.10", "recall.100,1000"}).evaluate(run)
    top_ten = {qid: dict(sorted(docs.items(), key=lambda item: (item[1], item[0]),
                                reverse=True)[:10]) for qid, docs in run.items()}
    reciprocal_ranks = pytrec_eval.RelevanceEvaluator(
        gold, {"recip_rank"}).evaluate(top_ten)
    if set(results) != set(gold):
        raise ValueError("Scoring omitted eligible questions")
    if set(reciprocal_ranks) != set(gold):
        raise ValueError("MRR scoring omitted eligible questions")
    per_query = {qid: {"NDCG@10": values["ndcg_cut_10"],
                       "Recall@100": values["recall_100"],
                       "Recall@1000": values["recall_1000"],
                       "MRR@10": reciprocal_ranks[qid]["recip_rank"]}
                 for qid, values in results.items()}
    averages = {metric: sum(scores[metric] for scores in per_query.values()) / len(per_query)
                for metric in METRIC_NAMES}
    return {**averages, "num_topics": len(per_query)}, per_query


def parse_args():
    """Validate CLI settings; defaults reproduce the full equal-weight baseline."""
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--split", choices=["train", "dev"], default="dev")
    ap.add_argument("--components", nargs="+", choices=list(COMPONENTS), default=list(COMPONENTS),
                    help="omit components to run an ablation; default: all four")
    ap.add_argument("--rrf-k", type=float, default=60)
    ap.add_argument("--weights", nargs="+", type=float,
                    help="positive weights in component order; default: equal weights of 1")
    ap.add_argument("--depth", type=int, default=1000, help="input and output depth, 10-1000")
    ap.add_argument("--domains", nargs="+", help="default: all Track 2 domains")
    ap.add_argument("--data", type=Path, default=ROOT / "data/reteco_data")
    ap.add_argument("--appender", type=Path, help="override the GPT appender JSONL")
    ap.add_argument("--expansion", type=Path, help="override the GPT expansion JSONL")
    ap.add_argument("--hyde-cache", type=Path, help="directory of per-domain GPT passage JSONLs")
    ap.add_argument("--cache-dir", type=Path, default=ROOT / "data/rrf_cache",
                    help="local compressed rankings; ignored by Git by default")
    ap.add_argument("--out", type=Path, help="compact results directory; defaults below this script")
    ap.add_argument("--refresh-cache", action="store_true", help="recompute selected component rankings")
    ap.add_argument("--check-inputs", action="store_true", help="validate inputs without retrieval or writes")
    args = ap.parse_args()
    if len(set(args.components)) != len(args.components):
        ap.error("--components must be unique")
    if not math.isfinite(args.rrf_k) or args.rrf_k < 0 or not 10 <= args.depth <= 1000:
        ap.error("--rrf-k must be finite and nonnegative; --depth must be between 10 and 1000")
    values = args.weights if args.weights is not None else [1.0] * len(args.components)
    if len(values) != len(args.components) or any(not math.isfinite(v) or v <= 0 for v in values):
        ap.error("Provide one finite positive weight per component; remove a component for an ablation")
    args.weights = dict(zip(args.components, values))
    args.data = args.data.resolve()
    args.hyde_cache = args.hyde_cache or KIT / f"hyde/passages/sol_{args.split}_full"
    return args


def experiment_config(args, jobs):
    """Record component definitions and settings alongside every result."""
    return {"split": args.split, "domains": [j["domain"] for j in jobs],
                     "components": args.components, "component_definitions": {
                         c: COMPONENTS[c] for c in args.components}, "weights": args.weights,
                     "rrf_k": args.rrf_k, "depth": args.depth,
                     "model": "gpt-6.1-sol" if set(args.components) - {"history"} else None,
                     "retriever": "OfficialBM25", "k1": 0.9, "b": 0.4,
                     "metrics": list(METRIC_NAMES),
                     "macro_aggregation": "unweighted mean of per-domain metric averages",
                     "rrf_ties": "document ID; pytrec_eval uses its standard score-tie treatment",
                     "retriever_sha256": file_hash(KIT / "official_baseline.py"),
                     "runner_sha256": file_hash(Path(__file__).resolve())}


def experiment_name(components):
    """Name the experiment by the component(s) removed from the full system."""
    names = {"history": "Full_History", "appender": "Appender",
             "expansion": "Expansion", "hyde": "HyDE"}
    missing = [names[c] for c in COMPONENTS if c not in components]
    if not missing:
        return "Fusion_of_all_4_components"
    return "Ablation_excluding_" + "_and_".join(missing)


def result_directory(args, configuration):
    """Use clear baseline names; keep tuning and subset runs in separate folders."""
    if args.out:
        return args.out
    label = experiment_name(args.components)
    baseline = (args.rrf_k == 60 and args.depth == 1000 and args.domains is None
                and all(weight == 1 for weight in args.weights.values()))
    if not baseline:
        # A parameter sweep or selected-domain check must not overwrite the
        # standard full-dev/train experiment under its short descriptive name.
        label += f"_k{args.rrf_k:g}_depth{args.depth}_{fingerprint(configuration)[:10]}"
    return HERE / "results" / args.split / label


def retrieve_domain(args, job, retriever_hash):
    """Load or retrieve selected component lists, sharing one index per domain."""
    started = perf_counter()
    timings = {"index_seconds": 0.0, "components": {}}
    domain, ddir = job["domain"], job["dir"]
    doc_ids, documents = load_corpus(str(ddir / "documents.jsonl"), "doc_id")
    timings["corpus_load_seconds"] = perf_counter() - started
    corpus_ids = set(doc_ids)
    if len(corpus_ids) != len(doc_ids):
        raise ValueError(f"{domain}: duplicate document IDs")

    # All components must be scored on exactly the same eligible questions.
    # Gold documents absent from the corpus cannot be retrieved and are dropped.
    gold = restrict_to_corpus(job["gold"], corpus_ids)
    qids = [qid for qid in job["qids"] if qid in gold]
    if not qids:
        raise ValueError(f"{domain}: no judged questions with relevant documents in corpus")
    indices = {qid: i for i, qid in enumerate(job["qids"])}
    corpus_hash = file_hash(ddir / "documents.jsonl")
    rankings, signatures = {}, {}
    bm25 = None
    for component in args.components:
        component_started = perf_counter()
        queries = [job["queries"][component][indices[q]] for q in qids]
        # Deliberately exclude fusion weights and k: changing either should
        # reuse these BM25 rankings. Changed retrieval inputs get a new cache.
        signature = fingerprint({"cache_version": CACHE_VERSION, "split": args.split,
            "domain": domain, "component": component, "depth": args.depth,
            "corpus_sha256": corpus_hash, "queries": list(zip(qids, queries)),
            "retriever_sha256": retriever_hash})
        path = args.cache_dir / component / args.split / f"{domain}_{signature}.json.gz"
        cache_started = perf_counter()
        cached = None if args.refresh_cache else load_rankings(
            path, signature, qids, corpus_ids, args.depth)
        timing = {"cache_hit": cached is not None,
                  "cache_load_seconds": perf_counter() - cache_started,
                  "retrieval_seconds": 0.0, "cache_write_seconds": 0.0}
        if cached is not None:
            print(f"  {component}: reused local rankings", flush=True)
            rankings[component] = cached
        else:
            # Build the index lazily, so a fully cached ablation skips indexing.
            if bm25 is None:
                print(f"  Building one BM25 index for {len(doc_ids)} documents", flush=True)
                index_started = perf_counter()
                bm25 = OfficialBM25(documents, doc_ids)
                timings["index_seconds"] = perf_counter() - index_started
            print(f"  {component}: retrieving {len(qids)} questions", flush=True)
            retrieval_started = perf_counter()
            raw = bm25.search(queries, qids, desc=f"{domain}/{component}")
            pairs = {qid: sorted(raw[qid].items(), key=lambda item: -item[1])[:args.depth]
                     for qid in qids}
            validate_rankings(pairs, qids, corpus_ids, args.depth)
            timing["retrieval_seconds"] = perf_counter() - retrieval_started
            cache_write_started = perf_counter()
            save_rankings(path, signature, pairs)
            timing["cache_write_seconds"] = perf_counter() - cache_write_started
            rankings[component] = pairs
            del raw
        signatures[component] = signature
        # The first uncached component also pays the shared index build cost;
        # index_seconds above records that cost separately for fair comparisons.
        timing["total_seconds"] = perf_counter() - component_started
        timings["components"][component] = timing
    # The index and corpus texts leave scope here. Only this domain's compact
    # ranking lists remain in memory for fusion and evaluation.
    timings["total_seconds"] = perf_counter() - started
    return rankings, qids, gold, signatures, corpus_hash, timings


def evaluate_domain(args, job, configuration, out):
    """Fuse one domain, score each input and the fusion, and save small results."""
    started = perf_counter()
    domain, ddir = job["domain"], job["dir"]
    rankings, qids, gold, signatures, corpus_hash, retrieval_timings = retrieve_domain(
        args, job, configuration["retriever_sha256"])
    fusion_started = perf_counter()
    fused = fuse(rankings, qids, args.weights, args.rrf_k, args.depth)
    fusion_seconds = perf_counter() - fusion_started
    scoring_started = perf_counter()
    fused_metrics, fused_per_query = score_run(fused, gold)
    metrics = {}
    query_scores = {qid: {"rrf": fused_per_query[qid]} for qid in qids}
    for component, ranking in rankings.items():
        run = {qid: dict(ranking[qid]) for qid in qids}
        metrics[component], per_query = score_run(run, gold)
        for qid in qids:
            query_scores[qid][component] = per_query[qid]
    timings = {"retrieval": retrieval_timings, "fusion_seconds": fusion_seconds,
               "scoring_seconds": perf_counter() - scoring_started,
               "total_seconds_before_export": perf_counter() - started}
    record = {"domain": domain, "split": args.split, "expected_topics": len(job["qids"]),
              "scored_topics": len(qids), "excluded_topics": len(job["qids"]) - len(qids),
              "metrics": {**metrics, "rrf": fused_metrics}, "timings": timings,
              "ranking_signatures": signatures, "generation_sources": job["sources"],
              "corpus_sha256": corpus_hash,
              "benchmark_sha256": file_hash(ddir / f"benchmark_{args.split}.json"),
              "qrels_sha256": file_hash(ddir / f"qrels_{args.split}.txt")}
    write_json(out / domain / "results.json", record)
    # Preserve the original nDCG-only layout for existing downstream analysis.
    write_json(out / domain / "per_query.json", {
        qid: {method: values["NDCG@10"] for method, values in methods.items()}
        for qid, methods in query_scores.items()})
    write_json(out / domain / "per_query_metrics.json", query_scores)
    print(f"  {domain}: " + ", ".join(
        f"{c}={m['NDCG@10']:.5f}" for c, m in record["metrics"].items()), flush=True)
    return record


def write_summary(args, configuration, summaries, out, started):
    """Give every domain equal weight, rather than weighting by question count."""
    methods = args.components + ["rrf"]
    macro_metrics = {method: {
        metric: sum(r["metrics"][method][metric] for r in summaries.values()) / len(summaries)
        for metric in METRIC_NAMES} for method in methods}
    macro = {method: scores["NDCG@10"] for method, scores in macro_metrics.items()}
    component_timings = [t for r in summaries.values()
                         for t in r["timings"]["retrieval"]["components"].values()]
    hits = sum(t["cache_hit"] for t in component_timings)
    misses = len(component_timings) - hits
    timing_summary = {
        "cache_mode": "cached" if not misses else "fresh" if not hits else "mixed",
        "cache_hits": hits, "cache_misses": misses,
        "index_seconds": sum(r["timings"]["retrieval"]["index_seconds"] for r in summaries.values()),
        "component_retrieval_seconds": sum(t["retrieval_seconds"] for t in component_timings),
        "cache_load_seconds": sum(t["cache_load_seconds"] for t in component_timings),
        "cache_write_seconds": sum(t["cache_write_seconds"] for t in component_timings),
        "fusion_seconds": sum(r["timings"]["fusion_seconds"] for r in summaries.values()),
        "scoring_seconds": sum(r["timings"]["scoring_seconds"] for r in summaries.values()),
        "wall_seconds_before_summary_export": perf_counter() - started}
    write_json(out / "summary.json", {"configuration": configuration, "complete": True,
        "expected_topics": sum(r["expected_topics"] for r in summaries.values()),
        "scored_topics": sum(r["scored_topics"] for r in summaries.values()),
        "macro_ndcg_at_10": macro, "macro_metrics_by_method": macro_metrics,
        "timings": timing_summary, "per_domain": summaries})
    with (out / "results.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["Domain"] + methods + ["Scored turns"])
        for domain, record in summaries.items():
            writer.writerow([domain] + [f"{record['metrics'][c]['NDCG@10']:.5f}" for c in methods]
                            + [record["scored_topics"]])
        writer.writerow(["Macro Average"] + [f"{macro[c]:.5f}" for c in methods] + [""])
    # A separate detailed table keeps results.csv compatible with the report's
    # existing nDCG layout, while exposing every supporting metric for analysis.
    with (out / "metrics.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["Domain", "Method", *METRIC_NAMES, "Scored turns"])
        for domain, record in summaries.items():
            for method in methods:
                writer.writerow([domain, method] + [
                    f"{record['metrics'][method][metric]:.5f}" for metric in METRIC_NAMES]
                    + [record["scored_topics"]])
        for method in methods:
            writer.writerow(["Macro Average", method] + [
                f"{macro_metrics[method][metric]:.5f}" for metric in METRIC_NAMES] + [""])
    for metric in METRIC_NAMES:
        print(f"\nMacro {metric}: " + ", ".join(
            f"{method}={macro_metrics[method][metric]:.5f}" for method in methods), flush=True)
    print(f"\nCache: {hits} reused, {misses} retrieved; "
          f"elapsed {timing_summary['wall_seconds_before_summary_export']:.1f}s", flush=True)
    print(f"Results: {out}\nLocal ranking cache: {args.cache_dir}", flush=True)


def main():
    started = perf_counter()
    args = parse_args()

    # Fail before expensive retrieval if any selected generation input is absent.
    try:
        jobs = prepare_jobs(args)
    except (ValueError, OSError) as exc:
        raise SystemExit(f"Input error: {exc}") from exc
    total = sum(len(job["qids"]) for job in jobs)
    print(f"Validated {total} {args.split} questions across {len(jobs)} domains.", flush=True)
    print(f"Components: {', '.join(args.components)}; weights={list(args.weights.values())}; "
          f"k={args.rrf_k:g}; depth={args.depth}", flush=True)
    if args.check_inputs:
        return

    configuration = experiment_config(args, jobs)
    out = result_directory(args, configuration)
    summaries = {}
    for number, job in enumerate(jobs, 1):
        print(f"\n[{number}/{len(jobs)}] {job['domain']}/{args.split}", flush=True)
        summaries[job["domain"]] = evaluate_domain(args, job, configuration, out)
    write_summary(args, configuration, summaries, out, started)


if __name__ == "__main__":
    main()
