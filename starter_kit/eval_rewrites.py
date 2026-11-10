import argparse
import json
import os
import sys
from collections import defaultdict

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
            rewrites[record["qid"]]=record["rewrite"]
    return rewrites

def score(real, gold):
    evaluator = pytrec_eval.RelevanceEvaluator(gold, {"ndcg_cut.10"})
    results = evaluator.evaluate(real)
    scores = {}
    for qid, metrics in results.items():
        scores[qid] = metrics["ndcg_cut_10"]
    return scores


