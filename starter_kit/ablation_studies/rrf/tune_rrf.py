import argparse
import csv
import itertools
import json
import math
import sys
from pathlib import Path
from time import perf_counter

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import run_rrf_ablations as R

COMPONENTS = ["history", "appender", "expansion", "hyde"]
DEFAULT_K = [1, 5, 10, 20, 30, 40, 60, 80, 100]
DEFAULT_WEIGHTS = [0, 0.5, 1, 1.5, 2]
CUT = 10
DISCOUNT = 1.0 / np.log2(np.arange(2, CUT + 2))

def load_split(args, split):
    a = argparse.Namespace(
        split=split, components=COMPONENTS, data=args.data.resolve(), domains=None,
        appender=None, expansion=None, depth=1000, cache_dir=args.cache_dir,
        refresh_cache=False, hyde_cache=R.KIT / f"hyde/passages/sol_{split}_full")
    jobs = R.prepare_jobs(a)
    retriever_hash = R.file_hash(R.KIT / "official_baseline.py")
    out = {}
    for n, job in enumerate(jobs, 1):
        print(f"[{split} {n}/{len(jobs)}] {job['domain']}", flush=True)
        rankings, qids, gold, *_ = R.retrieve_domain(a, job, retriever_hash)
        out[job["domain"]] = (rankings, qids, gold)
    return out


"""
This method packs one domain into arrays: per (query, candidate doc) its rank in each list.

Candidates are the union of all four top-1000 lists; a doc missing from a
list gets rank inf, which contributes exactly 0 to its RRF score.
"""
def compact(rankings, qids, gold):
    ranks, gains, ties, offsets, idcg = [], [], [], [0], []
    for qid in qids:
        pos = [{d: r for r, (d, _) in enumerate(rankings[c][qid], 1)} for c in COMPONENTS]
        docs = sorted(set().union(*pos))
        # pytrec_eval breaks score ties by descending document ID
        tie = {d: i for i, d in enumerate(sorted(docs, reverse=True))}
        g = gold[qid]
        for d in docs:
            ranks.append([p.get(d, math.inf) for p in pos])
            gains.append(float(g.get(d, 0)))
            ties.append(tie[d])
        offsets.append(len(ranks))
        ideal = sorted((float(v) for v in g.values() if v > 0), reverse=True)[:CUT]
        idcg.append(float(np.dot(ideal, DISCOUNT[:len(ideal)])))
    return {"ranks": np.array(ranks, dtype=np.float64), "gains": np.array(gains),
            "ties": np.array(ties), "offsets": np.array(offsets), "idcg": np.array(idcg)}

"""
Per-query nDCG@10 for one domain. Sums components in the same order as
R.fuse so floating-point scores (and therefore ties) are identical.
"""
def fast_ndcg(c, k, weights):
    s = np.zeros(len(c["gains"]))
    for j, w in enumerate(weights):
        if w:
            s = s + w / (k + c["ranks"][:, j])
    s = s.astype(np.float32)
    off, out = c["offsets"], np.empty(len(c["idcg"]))
    for i in range(len(out)):
        a, b = off[i], off[i + 1]
        seg = s[a:b]
        if b - a > CUT:
            thr = np.partition(seg, b - a - CUT)[b - a - CUT]
            cand = np.flatnonzero(seg >= thr)
        else:
            cand = np.arange(b - a)
        top = cand[np.lexsort((c["ties"][a:b][cand], -seg[cand]))][:CUT]
        dcg = float(np.dot(c["gains"][a:b][top], DISCOUNT[:len(top)]))
        out[i] = dcg / c["idcg"][i] if c["idcg"][i] > 0 else 0.0
    return out


"""
Weight vectors over the grid, minus all-zero and scaled duplicates
(RRF ranking is unchanged when every weight is multiplied by a constant).
"""
def weight_grid(values):
    seen, grid = set(), []
    for w in itertools.product(values, repeat=len(COMPONENTS)):
        if not any(w):
            continue
        key = tuple(round(x / max(w), 6) for x in w)
        if key not in seen:
            seen.add(key)
            grid.append(tuple(float(x) for x in w))
    return grid

"""
Fuse and score with the runner functions
Zero-weight components are left out, exactly like a component-removal ablation.
"""
def official(domains, k, weights):
    wd = {c: w for c, w in zip(COMPONENTS, weights) if w}
    per_domain, per_query = {}, {}
    for d, (rankings, qids, gold) in domains.items():
        fused = R.fuse(rankings, qids, wd, k, 1000)
        avg, pq = R.score_run(fused, gold)
        per_domain[d] = avg["NDCG@10"]
        per_query[d] = {q: v["NDCG@10"] for q, v in pq.items()}
    return per_domain, per_query


def components_and_oracle(domains):
    """Each component alone, and the per-turn oracle (best single component per turn)."""
    table = {c: {} for c in COMPONENTS + ["oracle"]}
    per_query = {c: {} for c in COMPONENTS + ["oracle"]}
    for d, (rankings, qids, gold) in domains.items():
        best = {q: 0.0 for q in qids}
        for c in COMPONENTS:
            avg, pq = R.score_run({q: dict(rankings[c][q]) for q in qids}, gold)
            table[c][d] = avg["NDCG@10"]
            per_query[c][d] = {q: v["NDCG@10"] for q, v in pq.items()}
            for q, v in pq.items():
                best[q] = max(best[q], v["NDCG@10"])
        table["oracle"][d] = sum(best.values()) / len(best)
        per_query["oracle"][d] = best
    return table, per_query


def macro(per_domain):
    return sum(per_domain.values()) / len(per_domain)


def label(k, w):
    return f"k={k:g}, weights(history,appender,expansion,hyde)=({', '.join(f'{x:g}' for x in w)})"

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", type=Path, default=R.ROOT / "data/reteco_data")
    ap.add_argument("--cache-dir", type=Path, default=R.ROOT / "data/rrf_cache")
    ap.add_argument("--out", type=Path, default=HERE / "results" / "tuning")
    ap.add_argument("--k-values", nargs="+", type=float, default=DEFAULT_K)
    ap.add_argument("--weight-values", nargs="+", type=float, default=DEFAULT_WEIGHTS)
    ap.add_argument("--skip-dev", action="store_true", help="tune on train only")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    started = perf_counter()

    train = load_split(args, "train")
    packed = {d: compact(*v) for d, v in train.items()}
    domains = list(packed)

    grid = weight_grid(args.weight_values)
    total = len(grid) * len(args.k_values)
    print(f"\nGrid: {len(args.k_values)} k values x {len(grid)} weight vectors = {total} configs", flush=True)
    rows, t0 = [], perf_counter()
    for n, (k, w) in enumerate(itertools.product(args.k_values, grid), 1):
        per_d = {d: float(fast_ndcg(packed[d], k, w).mean()) for d in domains}
        rows.append({"k": k, **dict(zip(COMPONENTS, w)), "macro_ndcg10": macro(per_d), **per_d})
        if n % 250 == 0 or n == total:
            print(f"  {n}/{total} configs ({perf_counter() - t0:.0f}s)", flush=True)
    rows.sort(key=lambda r: -r["macro_ndcg10"])
    with (args.out / "grid_train.csv").open("w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0]))
        wr.writeheader()
        wr.writerows({k: (f"{v:.5f}" if isinstance(v, float) and k not in COMPONENTS + ["k"] else v)
                      for k, v in r.items()} for r in rows)

    def pick(pred):
        r = next(r for r in rows if pred(r))
        return r["k"], tuple(r[c] for c in COMPONENTS), r["macro_ndcg10"]

    equal = lambda r: len({r[c] for c in COMPONENTS}) == 1  # noqa: E731
    chosen = {"tuned": pick(lambda r: True),
              "k_only": pick(equal),
              "default": pick(lambda r: equal(r) and r["k"] == 60)}
    k_sweep = sorted((r["k"], r["macro_ndcg10"]) for r in rows if equal(r))
    with (args.out / "k_sweep_train.csv").open("w", newline="") as f:
        csv.writer(f).writerows([["k", "macro_ndcg10_equal_weights"]] +
                                [[f"{k:g}", f"{v:.5f}"] for k, v in k_sweep])

    print("\nChecking fast scorer against official fuse + score_run on train...", flush=True)
    train_official = {}
    for name, (k, w, fast) in chosen.items():
        pd_, _ = official(train, k, w)
        train_official[name] = pd_
        diff = abs(macro(pd_) - fast)
        print(f"  {name:<8} fast={fast:.5f} official={macro(pd_):.5f} diff={diff:.1e}", flush=True)
        if diff > 1e-9:
            raise SystemExit("Fast scorer disagrees with the official scorer; do not use these results.")
    train_comp, _ = components_and_oracle(train)
    del train, packed

    summary = {"selection_split": "train", "grid": {"k_values": args.k_values,
               "weight_values": args.weight_values, "configs": total},
               "chosen_on_train": {n: {"k": k, "weights": dict(zip(COMPONENTS, w))}
                                   for n, (k, w, _) in chosen.items()},
               "train_macro_ndcg10": {**{n: macro(v) for n, v in train_official.items()},
                                      **{c: macro(v) for c, v in train_comp.items()}}}

    if not args.skip_dev:
        dev = load_split(args, "dev")
        table, per_query = components_and_oracle(dev)
        for name, (k, w, _) in chosen.items():
            table[name], per_query[name] = official(dev, k, w)
        order = COMPONENTS + ["default", "k_only", "tuned", "oracle"]
        with (args.out / "dev_results.csv").open("w", newline="") as f:
            wr = csv.writer(f)
            wr.writerow(["Domain"] + order)
            for d in dev:
                wr.writerow([d] + [f"{table[m][d]:.5f}" for m in order])
            wr.writerow(["Macro Average"] + [f"{macro(table[m]):.5f}" for m in order])
        R.write_json(args.out / "dev_per_query.json", per_query)
        summary["dev_macro_ndcg10"] = {m: macro(table[m]) for m in order}

    R.write_json(args.out / "summary.json", summary)

    # report
    print("\n" + "=" * 72)
    print("Chosen on TRAIN:")
    for name, (k, w, _) in chosen.items():
        print(f"  {name:<8} {label(k, w)}")
    print("\nTop 5 train configs:")
    for r in rows[:5]:
        print(f"  {r['macro_ndcg10']:.5f}  {label(r['k'], tuple(r[c] for c in COMPONENTS))}")
    print("\nEqual-weight k sweep (train): " + ", ".join(f"k={k:g}:{v:.4f}" for k, v in k_sweep))
    print("\nMacro nDCG@10      train      dev")
    for m in COMPONENTS + ["default", "k_only", "tuned", "oracle"]:
        tr = summary["train_macro_ndcg10"].get(m)
        dv = summary.get("dev_macro_ndcg10", {}).get(m)
        print(f"  {m:<12} {tr:9.5f} " + (f"{dv:9.5f}" if dv is not None else "      -"))
    print(f"\nSaved to {args.out}  ({perf_counter() - started:.0f}s total)")


if __name__ == "__main__":
    main()