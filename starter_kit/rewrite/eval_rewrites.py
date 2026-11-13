import argparse
import json
import os
import sys
from collections import defaultdict
from official_baseline import OfficialBM25, load_corpus, _recor_topics, restrict_to_corpus
import pytrec_eval

def load_rewrites(path):
    rewrites = {}
    if not path or not os.path.isfile(path):
        return rewrites
    with open(path, encoding="utf-8") as f:
        for lin in f:
            if lin.strip() == "":
                continue
            record = json.loads(lin)
            rewrites[(record["domain"], record["qid"])]=record["rewrite"]
    return rewrites

def score(real, gold):
    evaluator = pytrec_eval.RelevanceEvaluator(gold, {"ndcg_cut.10"})
    results = evaluator.evaluate(real)
    scores = {}
    for qid, metrics in results.items():
        scores[qid] = metrics["ndcg_cut_10"]
    return scores

def main():
    parser = argparse.ArgumentParser()
    

    parser.add_argument("--kit", default="")
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--rewrites")
    parser.add_argument("--split",choices=["train", "dev"], default="train", help="train and/or dev")
    parser.add_argument("--data", default="../data/reteco_data")
    args = parser.parse_args()
    sys.path.insert(0, os.path.abspath(args.kit))
    rewrites = load_rewrites(args.rewrites)
    methods = ["current", "hist"]
    if rewrites:
        methods = ["current", "hist", "rewrite", "rewrite_hist"]
    root = os.path.join(args.data, "track2_recor") 
    domains= sorted(os.listdir(root))
    turn_wise_result = defaultdict(lambda: defaultdict(list))
    query_wise_result = defaultdict(dict)
    domain_wise_result = {}
    for domain in domains:
        domain_folder = os.path.join(root, domain) 
        document_ids, documents = load_corpus(os.path.join(domain_folder, "documents.jsonl"), "doc_id")
        bm25_index = OfficialBM25(doc_ids=document_ids, documents=documents)
        current_q, qids, gold = _recor_topics(domain_folder, args.split, append_history=False)
        hist_q, _, _ = _recor_topics(domain_folder, args.split, append_history=True)
        gold = restrict_to_corpus(gold, set(document_ids))
        queries = {"current": current_q, "hist": hist_q}
        if rewrites:
            rewrite_q=[]
            for qid, original in zip(qids, current_q):
                rewrite_q.append(rewrites.get((domain, qid), original))
            queries["rewrite"] = rewrite_q
            rewrite_hist_q = []
            for rewrite, hist, original in zip(rewrite_q, hist_q, current_q):
                rewrite_hist_q.append(rewrite + hist[len(original):])
            queries["rewrite_hist"] = rewrite_hist_q
        domain_scores ={}
        for method in methods:
            results = bm25_index.search(queries[method], qids)
            results = {qid: docs for qid, docs in results.items() if qid in gold}
            scores = score(results, gold)
            domain_scores[method]= sum(scores.values()) / len(scores)
            for qid, s in scores.items():
                turn = int(qid.rsplit("_turn_", 1)[1])
                bucket = "T3+" if turn >= 3 else f"T{turn}"
                turn_wise_result[method][bucket].append(s)
                query_wise_result[(domain, qid)][method]=s
        domain_wise_result[domain] = domain_scores

    out = f"results_{args.split}.json"

    averages = {}
    for method in methods:
        domain_mean = [domain_wise_result[domain][method] for domain in domain_wise_result]
        averages[method] = sum(domain_mean) / len(domain_mean)
        
            


    query_wise_json = {f"{domain}/{qid}": s for (domain, qid), s in query_wise_result.items()}
    with open(out, "w", encoding="utf-8") as f:
        json.dump({"split": args.split, "turns": turn_wise_result, "averages": averages,
                   "per_domain": domain_wise_result, "per_query": query_wise_json}, f, indent=2)






    

    




if __name__ == "__main__":
    main()















