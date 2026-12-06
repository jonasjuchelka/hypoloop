"""Stage 7: the six checks per concept (thresholds fixed in SPEC.md before any real run).

Inputs: meta, SAE activations (3 seeds), out/neurons.csv, out/concepts.json, out/annotations.parquet,
data/probe.npy (the audited model). Writes out/checks.csv. Light (numpy on the Mac).
Run:  python pipeline/07_checks.py
"""
import json
import os

import numpy as np
import pandas as pd

from common import DATA, OUT, RUNS, Summary, auc

MIN_POS = 30          # check 4: only groups with at least this many positives count
STABLE_CORR = 0.5     # check 2
SHORTCUT_RATIO = 3.0  # verdict: effect > 3x larger on follow-up or AP scans


def best_match(a, others):
    """Check 2: highest activation correlation of neuron vector a with any neuron in each other seed."""
    out = []
    a = (a - a.mean()) / (a.std() + 1e-9)
    for o in others:
        o = (o - o.mean(0)) / (o.std(0) + 1e-9)
        out.append(float(np.max(a @ o) / len(a)))
    return out


def fisher(flag, y):
    """Check 3: does the concept label go with the outcome? Returns (odds ratio, p-value)."""
    from scipy.stats import fisher_exact

    flag, y = np.asarray(flag, bool), np.asarray(y, bool)
    table = [[(flag & y).sum(), (flag & ~y).sum()], [(~flag & y).sum(), (~flag & ~y).sum()]]
    odds, p = fisher_exact(table)
    return float(odds), float(p)


def log_odds(active, y):
    """Effect of the concept on the outcome as a log odds ratio (independent of the base rate).
    NaN when the concept never (or always) appears in the group."""
    if active.sum() == 0 or (~active).sum() == 0:
        return float("nan")
    a, b = (active & y).sum() + 0.5, (active & ~y).sum() + 0.5
    c, d = (~active & y).sum() + 0.5, (~active & ~y).sum() + 0.5
    return float(np.log(a * d / (b * c)))


def context_effects(active, y, groups):
    """Check 4: effect inside each context group (only groups with enough positives)."""
    eff = {}
    for name, mask in groups.items():
        if y[mask].sum() >= MIN_POS:
            eff[name] = log_odds(active[mask], y[mask])
    return eff


def shortcut_ratio(eff):
    """Largest of follow-up/first-scan and AP/PA effect ratios. Inf when the concept has an effect
    in the big group but never appears in the small one (e.g. a drain that only exists after treatment)."""
    ratios = []
    for big, small in (("follow-up", "first scan"), ("AP", "PA")):
        if big not in eff or np.isnan(eff[big]) or eff[big] <= 0 or small not in eff:
            continue
        ratios.append(float("inf") if np.isnan(eff[small]) else abs(eff[big]) / max(abs(eff[small]), 0.1))
    return max(ratios) if ratios else float("nan")


def matters(score, active, y):
    """Check 6: model AUC on positives WITH the concept vs positives WITHOUT it (same negatives)."""
    neg = ~y
    with_c, without = y & active, y & ~active
    a1 = auc(np.r_[score[with_c], score[neg]], np.r_[np.ones(with_c.sum()), np.zeros(neg.sum())])
    a2 = auc(np.r_[score[without], score[neg]], np.r_[np.ones(without.sum()), np.zeros(neg.sum())])
    return a1, a2


def context_groups(m):
    age = m["age"].to_numpy()
    return {"AP": (m["view"] == "AP").to_numpy(), "PA": (m["view"] == "PA").to_numpy(),
            "first scan": m["first_scan"].to_numpy(), "follow-up": ~m["first_scan"].to_numpy(),
            "F": (m["sex"] == "F").to_numpy(), "M": (m["sex"] == "M").to_numpy(),
            "age<40": age < 40, "age40-60": (age >= 40) & (age < 60), "age60+": age >= 60}


def main():
    s = Summary("07_checks")
    rows = np.load(os.path.join(DATA, "emb_rows.npy"))
    meta = pd.read_parquet(os.path.join(DATA, "meta.parquet")).set_index("row").loc[rows]
    test = meta["split"].isin(["val", "test"]).to_numpy()   # held-out patients only
    mt, y = meta[test], meta["target"].to_numpy()[test]
    acts = [np.load(os.path.join(RUNS, f"acts_seed{k}.npy"))[test].astype(np.float32) for k in range(3)]
    probe = np.load(os.path.join(DATA, "probe.npy"))[test]
    neurons = pd.read_csv(os.path.join(OUT, "neurons.csv"))
    concepts = json.load(open(os.path.join(OUT, "concepts.json")))
    ann = pd.read_parquet(os.path.join(OUT, "annotations.parquet")).set_index("row")
    y_ann = meta.loc[ann.index, "target"].to_numpy()
    groups = context_groups(mt)
    n = len(concepts)
    out = []
    for i, c in enumerate(concepts):
        j = c["neuron"]
        active = acts[0][:, j] > 0
        odds, p = fisher(ann[f"c{i}"].to_numpy(), y_ann)
        eff = context_effects(active, y, groups)
        with_c, without = matters(probe, active, y)
        corr = best_match(acts[0][:, j], [acts[1], acts[2]])
        out.append({
            "neuron": j, "name": c.get("name"), "type": c.get("type"), "question": c.get("question"),
            "auc_test": float(neurons.set_index("neuron").loc[j, "auc_test"]),
            "seeds_matched": int(sum(v > STABLE_CORR for v in corr)), "seed_corr": json.dumps([round(v, 2) for v in corr]),
            "ann_yes_share": float(ann[f"c{i}"].mean()), "odds_ratio": odds, "p_bonferroni": min(1.0, p * n),
            "effects": json.dumps({k: round(v, 4) for k, v in eff.items()}),
            "sign_consistent": bool(len({np.sign(v) for v in eff.values() if not np.isnan(v)}) <= 1),
            "shortcut_ratio": shortcut_ratio(eff),
            "auc_with": with_c, "auc_without": without,
        })
    tab = pd.DataFrame(out)
    tab.to_csv(os.path.join(OUT, "checks.csv"), index=False)
    s.say(f"checked {len(tab)} concepts on {test.sum()} held-out X-rays and {len(ann)} Claude-labeled X-rays")
    s.say(f"stable in >=2 of 3 seeds: {(tab.seeds_matched >= 2).sum()}, significant after Bonferroni: "
          f"{(tab.p_bonferroni < 0.05).sum()}, sign-consistent across contexts: {tab.sign_consistent.sum()}")
    s.say("full table: out/checks.csv")
    s.save()


if __name__ == "__main__":
    main()
