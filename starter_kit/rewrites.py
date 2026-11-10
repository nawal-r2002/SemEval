import argparse
import json
import os
import re
import random
import sys
import requests
from pathlib import Path

NO_HISTORY = "no previous conversation." 
Q_START = re.compile(r"(?m)^Q:\s*")

PROMPTS={"resolver": "You must rewrite the last question in the conversation into a standalone search query. Replace every pronoun and reference (such as it, that et cetera) with the thing being referred to in the conversation. Keep every detail that exists in the last question in the conversation in the standalone query. Do not make up information or add information that does not exist in the conversation. Your output must only include a single line with the rewritten query, without any prefixes or anythign after it.",
         "appender": "You must rewrite the last question in the conversation into a standalone search query. Replace every pronoun and reference (such as it, that et cetera) with the thing being referred to in the conversation. IMPORTANT: Additionally, add up to 5 additional pieces of RELEVANT information from the conversation history, choosing facts that may improve the query. Keep every detail that exists in the last question in the conversation in the standalone query. Do not make up information or add information that does not exist in the conversation. Your output must only include a single line with the rewritten query, without any prefixes or anythign after it.    "}
def parse_history(hist):
    if not hist or hist.strip().lower() == NO_HISTORY:
        return []
    pairs = []
    for chunk in Q_START.split(hist):
        chunk = chunk.strip()
        if not chunk:
            continue
        question, answer = chunk.split("\nA:", 1) if "\nA:" in chunk else (chunk, "")
        pairs.append((question.strip(), answer.strip()))

    return pairs

def load_histories(data, records):
    wanted = set()
    for record in records:
        wanted.add((record["domain"], record["split"]))
    histories = {}
    for domain, split in wanted:
        path = os.path.join(data, "track2_recor", domain, f"benchmark_{split}.json")
        with open(path, encoding="utf-8") as f:
            conversations = json.load(f)
        for conversation in conversations:
            for turn in conversation["turns"]:
                qid = f"{c['id']}_turn_{t['turn_id']}"
                histories[qid] = turn.get("conversation_history", "")
    return histories

def call_llm(messages, endpoint, model, temperature, seed, timeout, max_tokens=128):
    endpoint = endpoint.rstrip("/")
    url = endpoint + ("/chat/completions")
    body = {"model": model, "messages": messages, "temperature": temperature,
            "seed": seed, "max_tokens": max_tokens}
    try:
        response = requests.post(url, json=body, timeout=timeout).json()
    except (requests.exceptions.RequestException, ValueError) as e:
        raise TimeoutError(f"LLM request failed: {e}") from e
    if "choices" not in response:
        raise TimeoutError(f"LLM returned an error: {response}")
    return response["choices"][0]["message"]["content"] or ""

def simple_rewrite(query, pairs, n):
    previous = [q for q, _ in pairs][-n:]
    return " ".join([query] + previous) if previous else query

def llm_rewrite(query, prompt_type, hist, args):
    """TA-bot llm_rewrite with the instructions in the system message and the
    conversation in the user message, so the model sees a clean task."""
    hist = hist[-args.max_history_chars:]
    messages = [
        {"role": "system", "content": PROMPTS[prompt_type]},
        {"role": "user", "content": f"Conversation so far:\n{hist}\n\n"
                                    f"Latest question:\n{query}\n\nSearch query:"},
    ]
    raw = call_llm(messages, args.endpoint, args.model, args.temperature,
                   args.seed, args.timeout)
    return clean(raw, fallback=query), raw

def clean(raw, fallback):
    unwanted_labels=["standalone search query:", "here's the query:", "query:", "rewrite:", "query:"]
    if raw is None:
        return fallback
    lines = raw.strip().split("\n")
    for line in lines:
        line=line.strip()
        for label in unwanted_labels:
            if line.lower().startswith(label):
                line = line[len(label):].strip()
                break
        line = line.strip('"')
        line = line.strip("'")
        line = line.strip()
        if line.endswith(":") or line == "":
            continue
        return line
    return fallback




def load_file(path):

    if os.path.isfile(path):
        with open(path, encoding='utf-8') as f:
            records = [json.loads(ln) for ln in f if ln.strip()]
    else:
        return {}
    return {r["qid"]:r for r in records}

        
def samples_for_verification(in_path, out_path, k, seed, data_root=None):
    pairs = [r for r in load_file(in_path).values() if r["turn_id"] > 1]
    rng=random.Random(seed)
    sample = rng.sample(pairs, min(k, len(pairs)))
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as f:
        for rec in sample:
            row = {"qid": rec["qid"], "prompt": rec.get("prompt"), "query": rec["query"],
                   "rewrite": rec["rewrite"]}
            row["verdict"]=""
            row["problem"]=""
            if rec["qid"] in histories:
                row["history"] = histories[r["qid"]]
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    print(f"Wrote {len(sample)} rewrites to verify -> {out_path}")
    print("\nHand-verify and report rejection rate manually")

    def main():
        



    if __name__ == "__main__": main()
    
