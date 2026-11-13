#!/usr/bin/env python3
"""Generate resumable GPT rewrites using the existing appender/expansion prompts."""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sys
import threading
import time

HERE = Path(__file__).resolve().parent
KIT = HERE.parents[1]
ROOT = KIT.parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(KIT / "hyde"))
from rewrites import PROMPTS, clean, parse_history
from hyde import load_api_key

MODEL = "gpt-6.1-sol"
CONFIG = {"model": MODEL, "reasoning_effort": "low", "temperature": None,
          "max_output_tokens": 2048, "max_history_chars": 6000,
          "prompt_version": "original_rewrites_v1"}


def rows_for_split(data, split, variant):
    """Construct exactly the original generator's permitted question/history inputs."""
    rows = []
    root = Path(data) / "track2_recor"
    for ddir in sorted(p for p in root.iterdir() if p.is_dir()):
        conversations = json.loads((ddir / f"benchmark_{split}.json").read_text())
        for conversation in conversations:
            for turn in conversation["turns"]:
                history = (turn.get("conversation_history") or "").strip()
                needs_llm = bool(parse_history(history))
                user = (f"Conversation so far:\n{history[-CONFIG['max_history_chars']:]}\n\n"
                        f"Latest question:\n{turn['query']}\n\nSearch query:")
                fingerprint = json.dumps({"instructions": PROMPTS[variant], "input": user,
                                          "needs_llm": needs_llm}, sort_keys=True)
                rows.append({"qid": f"{conversation['id']}_turn_{turn['turn_id']}",
                             "domain": ddir.name, "turn_id": turn["turn_id"],
                             "split": split, "prompt": variant, "query": turn["query"],
                             "method": "llm", "input_hash": hashlib.sha256(
                                 fingerprint.encode()).hexdigest(),
                             "needs_llm": needs_llm, "input": user})
    keys = [(r["split"], r["domain"], r["qid"]) for r in rows]
    if len(keys) != len(set(keys)):
        raise ValueError("Duplicate benchmark question IDs")
    return rows


def row_key(row):
    return row["split"], row["domain"], row["qid"]


def read_cache(path):
    records = {}
    if not path.exists():
        return records
    for number, line in enumerate(path.read_text().splitlines(), 1):
        if not line.strip():
            continue
        record = json.loads(line)
        key = row_key(record)
        if key in records or record.get("status") != "complete" or not record.get("rewrite", "").strip():
            raise ValueError(f"Duplicate or incomplete record: {path}:{number}")
        records[key] = record
    return records


def validate_cache(rows, records, require_complete=False):
    expected = {row_key(r): r for r in rows}
    if records.keys() - expected.keys():
        raise ValueError("Cache contains questions outside the selected split")
    for key, record in records.items():
        row = expected[key]
        fields = ("input_hash", "query", "prompt", "method", "turn_id")
        if any(record.get(k) != row[k] for k in fields) or any(
                record.get(k) != value for k, value in CONFIG.items()):
            raise ValueError(f"Changed input or generation configuration for {key}; use a new --out")
        if record.get("generation") != ("api" if row["needs_llm"] else "unchanged_no_history"):
            raise ValueError(f"Incorrect generation source for {key}")
        if not row["needs_llm"] and record["rewrite"] != row["query"]:
            raise ValueError(f"Question without history was changed: {key}")
    missing = expected.keys() - records.keys()
    if require_complete and missing:
        raise ValueError(f"Missing {len(missing)}/{len(rows)} rewrites; finish generation first")


def duration(seconds):
    minutes, seconds = divmod(max(0, round(seconds)), 60)
    return f"{minutes}m {seconds:02d}s"


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--prompt", choices=["appender", "expansion"], required=True)
    ap.add_argument("--split", choices=["train", "dev"], default="dev")
    ap.add_argument("--data", type=Path, default=ROOT / "data/reteco_data")
    ap.add_argument("--out", type=Path, help="JSONL cache; default: beside this script")
    ap.add_argument("--workers", type=int, default=20)
    ap.add_argument("--rpm", type=int, default=300)
    ap.add_argument("--dry-run", action="store_true", help="validate inputs and print counts; no API calls")
    args = ap.parse_args()
    if args.workers < 1 or args.rpm < 1:
        ap.error("--workers and --rpm must be positive")
    path = args.out or HERE / f"rewrites_{args.split}_{args.prompt}.jsonl"
    rows = rows_for_split(args.data, args.split, args.prompt)
    cache = read_cache(path)
    validate_cache(rows, cache)
    pending = [r for r in rows if row_key(r) not in cache]
    jobs = [r for r in pending if r["needs_llm"]]
    print(f"{args.prompt}/{args.split}: {len(rows)} questions, {len(cache)} cached, "
          f"{len(jobs)} API calls, {len(pending)-len(jobs)} unchanged without history.", flush=True)
    print(f"Model: {MODEL}; low reasoning; output: {path}", flush=True)
    if args.dry_run or not pending:
        return

    from openai import APIConnectionError, APIStatusError, OpenAI
    client = OpenAI(api_key=load_api_key(), timeout=90, max_retries=0) if jobs else None
    lock = threading.Lock()
    next_request = 0.0

    def request(row):
        nonlocal next_request
        for attempt in range(8):
            with lock:
                delay = max(0, next_request - time.monotonic())
                if delay:
                    time.sleep(delay)
                next_request = time.monotonic() + 60 / args.rpm + 0.1
            try:
                return client.responses.create(
                    model=MODEL, instructions=PROMPTS[args.prompt], input=row["input"],
                    reasoning={"effort": CONFIG["reasoning_effort"]},
                    max_output_tokens=CONFIG["max_output_tokens"], store=False)
            except (APIConnectionError, APIStatusError) as exc:
                status = getattr(exc, "status_code", None)
                if (getattr(exc, "code", None) in ("insufficient_quota", "credit_balance_exhausted")
                        or isinstance(exc, APIStatusError) and status not in (408, 409, 429) and status < 500
                        or attempt == 7):
                    raise
                headers = getattr(getattr(exc, "response", None), "headers", {})
                try:
                    retry_after = float(headers.get("retry-after", 0))
                except ValueError:
                    retry_after = 0
                pause = max(retry_after, min(60, 2 ** (attempt + 1)))
                print(f"Temporary API error ({status or 'connection'}); retrying after {pause:.0f}s.", flush=True)
                with lock:
                    next_request = max(next_request, time.monotonic() + pause)

    def record_for(row, response=None):
        record = {k: v for k, v in row.items() if k not in ("needs_llm", "input")}
        record.update(CONFIG)
        record.update(status="complete", created_at=datetime.now(timezone.utc).isoformat())
        if response is None:
            record.update(rewrite=row["query"], generation="unchanged_no_history", usage=None)
        else:
            raw = response.output_text.strip()
            if response.status != "completed" or not raw:
                raise ValueError(f"Incomplete response for {row['domain']}/{row['qid']}; rerun to retry")
            record.update(rewrite=clean(raw, fallback=row["query"]), raw=raw, generation="api",
                          response_model=response.model, response_id=response.id,
                          usage=response.usage.model_dump() if response.usage else None)
        return record

    path.parent.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()
    completed = len(cache)
    failures = []
    try:
        with path.open("a", encoding="utf-8") as stream:
            def save(record):
                nonlocal completed
                stream.write(json.dumps(record, ensure_ascii=False) + "\n")
                stream.flush()
                completed += 1

            for row in pending:
                if not row["needs_llm"]:
                    save(record_for(row))
            print(f"[{completed}/{len(rows)}] cached and unchanged questions saved", flush=True)
            with ThreadPoolExecutor(max_workers=args.workers) as executor:
                futures = {executor.submit(request, row): row for row in jobs}
                for done, future in enumerate(as_completed(futures), 1):
                    row = futures[future]
                    try:
                        save(record_for(row, future.result()))
                    except Exception as exc:
                        failures.append(exc)
                        print(f"Failed {row['domain']}/{row['qid']}: {type(exc).__name__}; rerun to retry", flush=True)
                    elapsed = time.monotonic() - started
                    eta = (len(jobs) - done) * elapsed / done
                    print(f"[{completed}/{len(rows)} {100*completed/len(rows):5.1f}%] "
                          f"{row['domain']} {row['qid']} | elapsed {duration(elapsed)} | ETA {duration(eta)}",
                          flush=True)
    finally:
        if client:
            client.close()
    if failures:
        raise RuntimeError(f"{len(failures)} questions failed; completed rewrites saved. Rerun the same command.") from failures[0]
    print(f"Complete: {completed}/{len(rows)} saved to {path}", flush=True)


if __name__ == "__main__":
    main()
