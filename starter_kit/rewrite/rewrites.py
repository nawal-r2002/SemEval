import argparse
import json
import os
import re
import random
import sys
import requests
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed

NO_HISTORY = "no previous conversation." 
Q_START = re.compile(r"(?m)^Q:\s*")

PROMPTS={"resolver": "You must rewrite the last question in the conversation into a standalone search query. Replace every pronoun and reference (such as it, that et cetera) with the thing being referred to in the conversation. Keep every detail that exists in the last question in the conversation in the standalone query. Do not make up information or add information that does not exist in the conversation. Keep the original wording of the question. Only replace pronouns and references, and do not substitute synonyms. Your output must only include a single line with the rewritten query, without any prefixes or anythign after it. Do not answer the question.",
         "appender": "You must rewrite the last question in the conversation into a standalone search query. Replace every pronoun and reference (such as it, that et cetera) with the thing being referred to in the conversation. IMPORTANT: Additionally, add up to 5 additional pieces of RELEVANT information from the conversation history, choosing facts that may improve the query.Keep the original wording of the question. Only replace pronouns and references, and do not substitute synonyms. If the question does not name its topic, add the topic from the conversation. Keep every detail that exists in the last question in the conversation in the standalone query. Do not make up information or add information that does not exist in the conversation. Your output must only include a single line with the rewritten query, without any prefixes or anythign after it. Do not answer the question.",
         "expansion": "You must rewrite the last question in the conversation into a standalone search query. Replace every pronoun and reference (such as it, that et cetera) with the thing being referred to in the conversation. Keep the original wording of the question. Only replace pronouns and references, and do not substitute synonyms.If the question does not name its topic, add the topic from the conversation. Keep every detail that exists in the last question in the conversation in the standalone query. IMPORTANT: Additionally, add up to 5 additional RELEVANT concepts, terms or mechanisms, that a passage providing a quality response to the query would include, even if they are not in the conversation history. The information you add must be relevant and of good quality. Add concept terms only, never statements or claims. Your output must only include a single line with the rewritten query with your added information, without any prefixes or anythign after it. Do not answer the question."}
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
                qid = f"{conversation['id']}_turn_{turn['turn_id']}"
                histories[(domain, qid)] = turn.get("conversation_history", "")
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
    return {(r["domain"], r["qid"]):r for r in records}

        
def samples_for_verification(in_path, out_path, k, seed, data_root=None):
    pairs = [r for r in load_file(in_path).values() if r["turn_id"] > 1]
    rng=random.Random(seed)
    sample = rng.sample(pairs, min(k, len(pairs)))
    histories={}
    if data_root:
        histories=load_histories(data_root, sample)

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as f:
        for rec in sample:
            key = (rec["domain"], rec["qid"])
            row = {"qid": rec["qid"], "prompt": rec.get("prompt"), "query": rec["query"],
                   "rewrite": rec["rewrite"]}
            if key in histories:
                row["history"] = histories[key]

            
            row["verdict"]=""
            row["problem"]=""
            
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    print(f"Wrote {len(sample)} rewrites to verify -> {out_path}")
    print("\nHand-verify and report rejection rate manually")

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--splits", nargs="+", default=["train"], help="train and/or dev")
    parser.add_argument("--endpoint", default="http://localhost:11434/v1")
    parser.add_argument("--method", default="simple", choices=["simple", "llm"])
    parser.add_argument("--prompt", choices=list(PROMPTS), default="resolver")
    parser.add_argument("--n", type=int, default=2)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--model", default="llama3.1:8b")
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--seed", type=int, default=7650)
    parser.add_argument("--timeout", type=float, default=60)
    parser.add_argument("--max-history-chars", type=int, default=6000)
    parser.add_argument("--audit")
    parser.add_argument("--n_audit",type=int, default=100)
    parser.add_argument("--data", default="")
    args = parser.parse_args()
    if args.audit:
        samples_for_verification(args.audit, args.audit.replace(".jsonl", "_verify.jsonl"), args.n_audit, args.seed, args.data)
        return   
    if not args.data:
        parser.error("pass in --data please")      
    root = os.path.join(args.data, "track2_recor") 
    domains= sorted(os.listdir(root))
    tag = args.prompt if args.method == "llm" else f"n{args.n}"
    out = f"rewrites_{args.method}_{tag}.jsonl"
    cache=load_file(out)
    results=[]
    todo=[]
    for domain in domains:
        for split in args.splits:
            with open(os.path.join(root, domain, f"benchmark_{split}.json"), encoding="utf-8") as f:
                conversations=json.load(f)
            for conversation in conversations:
                for turn in conversation["turns"]:
                    qid = f"{conversation['id']}_turn_{turn['turn_id']}"
                    if (domain, qid) in cache:
                        continue
                    history = (turn.get("conversation_history") or "").strip()
                    pairs = parse_history(history)
                    record = {"qid": qid, "domain": domain, "turn_id": turn["turn_id"], "split": split, "prompt": tag, "query": turn["query"], "method": args.method}
                    if not pairs:
                        record["rewrite"] = record["query"]
                        results.append(record)
                    elif args.method == "simple":
                        record["rewrite"] = simple_rewrite(record["query"], pairs, args.n)
                        results.append(record)
                    elif args.method == "llm":
                        todo.append((record, history))
                    
                    
    if args.limit:
        todo = todo[:args.limit]
                     
    print(f"LLM calls: {len(todo)}, cached: {len(cache)}")                    
        
    with open(out, "a", encoding="utf-8") as f:
        for record in results:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
        if todo:
            with ThreadPoolExecutor(16) as executor:
                futures = {}
                for record, history in todo:
                    future = executor.submit(llm_rewrite, record["query"], args.prompt, history, args)
                    futures[future] = record
                for i, future in enumerate(as_completed(futures), 1):
                    record=futures[future]
                    result = future.result()
                    record["rewrite"], record["raw"] = result[0], result[1]
                    f.write(json.dumps(record, ensure_ascii=False) + "\n")
                    if i%50==0:
                        print(f"{i} of the LLM calls have been completed at this time")
                    f.flush()



        


                            






        



if __name__ == "__main__": main()
    
