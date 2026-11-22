#!/usr/bin/env python3
"""Generate and resume cached hypothetical passages for RETECO Track 2."""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
import json
from pathlib import Path
import threading
import time

from hyde import (DEFAULT_MODEL, INSTRUCTIONS, PROMPT_VERSION, ROOT,
                  benchmark_turns, deterministic_sample, load_api_key, load_cache)


def format_duration(seconds):
    seconds = max(0, round(seconds))
    hours, remainder = divmod(seconds, 3600)
    minutes, seconds = divmod(remainder, 60)
    if hours:
        return f"{hours}h {minutes:02d}m"
    return f"{minutes}m {seconds:02d}s"


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", type=Path, default=ROOT / "data/reteco_data")
    ap.add_argument("--domains", nargs="+", help="default: all Track 2 domains")
    ap.add_argument("--split", choices=["train", "dev"], default="train")
    ap.add_argument("--out", type=Path, default=ROOT / "data/generated_queries/hyde_v1")
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--reasoning-effort", choices=["none", "low", "medium", "high", "xhigh", "max"],
                    default="none")
    ap.add_argument("--max-output-tokens", type=int, default=300,
                    help="combined reasoning and answer token budget")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--rpm", type=int, default=10, help="maximum API requests per minute")
    ap.add_argument("--limit", type=int, help="first N turns per domain, for smoke checks")
    ap.add_argument("--sample-per-domain", type=int,
                    help="stable pseudo-random sample size for each domain")
    ap.add_argument("--seed", type=int, default=7650, help="sampling seed")
    ap.add_argument("--dry-run", action="store_true", help="print prompts without API calls or writes")
    ap.add_argument("--base-url", help="local OpenAI-compatible server instead of OpenAI, "
                                   "e.g. http://127.0.0.1:11434/v1 for Ollama")
    args = ap.parse_args()
    if (args.workers < 1 or args.rpm < 1 or args.max_output_tokens < 1 or
            (args.limit is not None and args.limit < 1) or
            (args.sample_per_domain is not None and args.sample_per_domain < 1)):
        ap.error("--workers, --rpm, --max-output-tokens, --limit, and --sample-per-domain must be positive")
    if args.limit is not None and args.sample_per_domain is not None:
        ap.error("--limit and --sample-per-domain cannot be used together")

    config = {"model": args.model, "prompt_version": PROMPT_VERSION,
              "reasoning_effort": args.reasoning_effort,
              "temperature": 0 if args.reasoning_effort == "none" else None,
              "max_output_tokens": args.max_output_tokens}
    root = args.data.resolve() / "track2_recor"
    domains = args.domains or sorted(p.name for p in root.iterdir() if p.is_dir())
    jobs = []
    total_requested = 0
    total_cached = 0
    for domain in domains:
        rows = benchmark_turns(root / domain / f"benchmark_{args.split}.json", domain)
        rows = deterministic_sample(rows, args.sample_per_domain, args.seed, domain)
        if args.limit:
            rows = rows[:args.limit]
        cache_path = args.out.resolve() / f"{domain}_{args.split}.jsonl"
        cache = load_cache(cache_path)
        for row in rows:
            previous = cache.get(row["qid"])
            if previous and (previous.get("input_hash") != row["input_hash"] or
                             any(previous.get(k) != v for k, v in config.items())):
                raise ValueError(f"Cache configuration changed for {row['qid']}. Use a new --out directory.")
            if not previous:
                jobs.append((domain, cache_path, row))
        cached_count = sum(r["qid"] in cache for r in rows)
        total_requested += len(rows)
        total_cached += cached_count
        print(f"{domain}/{args.split}: {len(rows)} requested, "
              f"{cached_count} cached", flush=True)

    if args.dry_run:
        print(INSTRUCTIONS)
        for domain, _, row in jobs:
            print(f"\n{domain} {row['qid']}\n{row['prompt']}")
        return
    if not jobs:
        print("All requested passages are cached; no API calls needed.")
        return

    minimum_seconds = len(jobs) * 60 / args.rpm
    print(f"Starting generation: {total_cached}/{total_requested} already cached; "
          f"{len(jobs)} remaining (rate-limit minimum about "
          f"{format_duration(minimum_seconds)}).", flush=True)

    from openai import APIConnectionError, APIStatusError, OpenAI
    # Pace every attempt, including retries, across all worker threads.
    client = OpenAI(api_key="local" if args.base_url else load_api_key(), timeout=200 if args.base_url else 90, max_retries=0, base_url=args.base_url)
    args.out.mkdir(parents=True, exist_ok=True)
    request_lock = threading.Lock()
    next_request = 0.0

    def request(prompt):
        nonlocal next_request
        for attempt in range(8):
            with request_lock:
                delay = max(0, next_request - time.monotonic())
                if delay:
                    time.sleep(delay)
                next_request = time.monotonic() + 60 / args.rpm + 0.1
            try:
                if args.base_url:
                    return client.chat.completions.create(
                        model=args.model, temperature=0, seed=args.seed,
                        max_tokens=config["max_output_tokens"],
                        messages=[{"role": "system", "content": INSTRUCTIONS},
                                {"role": "user", "content": prompt}])
                
                return client.responses.create(
                    model=args.model, instructions=INSTRUCTIONS, input=prompt,
                    reasoning={"effort": args.reasoning_effort},
                    **({"temperature": 0} if args.reasoning_effort == "none" else {}),
                    max_output_tokens=config["max_output_tokens"], store=False)
            except (APIConnectionError, APIStatusError) as exc:
                status = getattr(exc, "status_code", None)
                if isinstance(exc, APIStatusError) and (
                        status not in (408, 409, 429) and status < 500):
                    raise
                if getattr(exc, "code", None) in ("insufficient_quota", "credit_balance_exhausted"):
                    raise
                if attempt == 7:
                    raise
                headers = getattr(getattr(exc, "response", None), "headers", {})
                try:
                    retry_after = float(headers.get("retry-after", 0))
                except ValueError:
                    retry_after = 0
                pause = max(retry_after, min(60, 2 ** (attempt + 1)))
                print(f"Temporary API error ({status or 'connection'}); retrying after {pause:.0f}s.", flush=True)
                with request_lock:
                    next_request = max(next_request, time.monotonic() + pause)

    def generate(job):
        domain, path, row = job
        response = request(row["prompt"])
        if args.base_url:
            answer = (response.choices[0].message.content or "").strip()
            status = "completed" if response.choices[0].finish_reason == "stop" else response.choices[0].finish_reason
        else:
            answer = response.output_text.strip()
            status=response.status
        if status != "completed" or not answer:
            raise ValueError(f"Incomplete or empty generation for {row['qid']}: {status}")
        record = {"qid": row["qid"], "domain": domain, "split": args.split,
                  "strategy": "hyde_history", **config,
                  "input_hash": row["input_hash"], "current_query": row["current_query"],
                  "hypothetical_answer": answer, "status": "complete",
                  "response_model": response.model, "response_id": response.id,
                  "created_at": datetime.now(timezone.utc).isoformat(),
                  "usage": response.usage.model_dump() if response.usage else None}
        return path, record

    completed = 0
    started_at = time.monotonic()
    executor = ThreadPoolExecutor(max_workers=args.workers)
    futures = {executor.submit(generate, job): job for job in jobs}
    try:
        for future in as_completed(futures):
            path, record = future.result()
            with path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(record, ensure_ascii=False) + "\n")
                f.flush()
            completed += 1
            elapsed = time.monotonic() - started_at
            eta = (len(jobs) - completed) * elapsed / completed
            overall_done = total_cached + completed
            percent = 100 * overall_done / total_requested
            print(f"[{overall_done}/{total_requested} {percent:5.1f}%] "
                  f"{record['domain']} {record['qid']} saved | "
                  f"elapsed {format_duration(elapsed)} | "
                  f"ETA {format_duration(eta)}", flush=True)
    except BaseException:
        for future in futures:
            future.cancel()
        raise
    finally:
        executor.shutdown(wait=True, cancel_futures=True)
        client.close()
    print(f"Complete: {total_cached + completed}/{total_requested} passages cached "
          f"in {format_duration(time.monotonic() - started_at)}. Output: {args.out}")


if __name__ == "__main__":
    main()
