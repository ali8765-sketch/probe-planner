#!/usr/bin/env python3
"""AGENTRA Probe Planner feasibility pilot (retrospective revelation of recorded channels).
Usage: python3 probe_pilot.py /tmp/data.zip [--json]
Data: UCI Condition monitoring of hydraulic systems (CC BY 4.0). numpy + stdlib only; no network, no extraction.

Leakage limits (not eliminated):
- Folds hold out whole combinations of NON-TARGET states (cooler, valve, accumulator), but cycles come from one
  test-rig run, so drift and temporal neighbours may correlate across groups.
- Pump state is crossed with the other components, so group holdout does not remove every confound.
- Bin quantiles and the model use training cycles only. Test labels never choose queries, ranks or settings.
- Fixed seed and one pre-set configuration (3x3 mean/std bins, alpha=1). Nothing is tuned.
- Probing replays recorded channels, so it is not evidence about new physical tests.
"""
import sys, io, json, zipfile
import numpy as np

SENSORS = ["PS1", "PS2", "EPS1", "FS1", "FS2", "TS1"]
SEED, K, NB, ALPHA, BUDGETS, NC = 20240, 5, 3, 1.0, (1, 2, 3, 6), 3
TARGET_COL = 2  # pump leakage; cooler=0, valve=1, accumulator=3 are grouping keys


def fail(msg):
    print("FAIL: " + msg)
    sys.exit(2)


def find(zf, names):
    out = {}
    for n in zf.namelist():
        b = n.rsplit("/", 1)[-1]
        if b in names and b not in out:
            out[b] = n
    return out


def load(path):
    need = ["profile.txt"] + [s + ".txt" for s in SENSORS]
    zf = zipfile.ZipFile(path)
    found = find(zf, need)
    if len(found) < len(need):
        inner = [n for n in zf.namelist() if n.lower().endswith(".zip")]
        if len(inner) != 1:
            fail("expected direct members or exactly one nested zip")
        zf = zipfile.ZipFile(io.BytesIO(zf.read(inner[0])))
        found = find(zf, need)
    miss = [n for n in need if n not in found]
    if miss:
        fail("missing members: %s" % miss)
    rd = lambda n: np.loadtxt(io.StringIO(zf.read(found[n]).decode()), delimiter="\t")
    prof = rd("profile.txt").astype(int)
    feats = []
    for s in SENSORS:
        x = rd(s + ".txt")
        if x.shape[0] != prof.shape[0]:
            fail("row mismatch in " + s)
        feats.append(np.stack([x.mean(1), x.std(1)], 1))
    return prof, np.stack(feats, 1)  # (n, 6 sensors, 2 features)


def make_bins(F, tr):
    """Per-channel joint (mean bin, std bin) index; quantile edges from train rows only."""
    n, S, _ = F.shape
    B = np.zeros((n, S), int)
    qs = np.linspace(0, 1, NB + 1)[1:-1]
    for s in range(S):
        idx = []
        for f in range(2):
            e = np.quantile(F[tr, s, f], qs)
            idx.append(np.searchsorted(e, F[:, s, f], side="right"))
        B[:, s] = idx[0] * NB + idx[1]
    return B


def fit(B, y):
    S, M = B.shape[1], NB * NB
    L = np.zeros((S, NC, M))
    for c in range(NC):
        for s in range(S):
            L[s, c] = np.bincount(B[y == c, s], minlength=M) + ALPHA
        L[:, c] /= L[:, c].sum(1, keepdims=True)
    prior = (np.bincount(y, minlength=NC) + ALPHA)
    return L, prior / prior.sum()


def H(p):
    p = np.clip(p, 1e-12, 1)
    return -(p * np.log(p)).sum(-1)


def exp_post_entropy(p, Ls):
    joint = p[:, None] * Ls  # (class, bin)
    q = joint.sum(0)
    return float((q * H((joint / np.clip(q, 1e-12, None)).T)).sum())


def info_gain_rank(L, prior):
    g = [H(prior) - exp_post_entropy(prior, L[s]) for s in range(L.shape[0])]
    return list(np.argsort(-np.array(g), kind="stable"))


def predict(B, L, prior, policy, order, rng):
    n, S = B.shape
    preds = {b: np.zeros(n, int) for b in BUDGETS}
    second, fixed2 = [], order[1]
    for i in range(n):
        p, seen = prior.copy(), []
        seq = list(rng.permutation(S)) if policy == "random" else None
        for t in range(1, max(BUDGETS) + 1):
            if policy == "fixed":
                k = order[t - 1]
            elif policy == "random":
                k = seq[t - 1]
            else:
                rest = [s for s in range(S) if s not in seen]
                k = rest[int(np.argmin([exp_post_entropy(p, L[s]) for s in rest]))]
            if t == 2 and policy == "adaptive":
                second.append(k)
            seen.append(k)
            p = p * L[k][:, B[i, k]]
            p /= p.sum()
            if t in BUDGETS:
                preds[t][i] = int(np.argmax(p))
    return preds, second, fixed2


def macro_f1(y, p):
    f = []
    for c in range(NC):
        tp = np.sum((y == c) & (p == c)); fp = np.sum((y != c) & (p == c)); fn = np.sum((y == c) & (p != c))
        f.append(0.0 if tp == 0 else 2 * tp / (2 * tp + fp + fn))
    return float(np.mean(f))


def main():
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    if not args:
        fail("usage: probe_pilot.py data.zip [--json]")
    prof, F = load(args[0])
    y = prof[:, TARGET_COL]
    if set(np.unique(y)) != {0, 1, 2}:
        fail("target classes incomplete: %s" % np.unique(y))
    gk = [tuple(r) for r in prof[:, [0, 1, 3]]]
    groups = sorted(set(gk))
    if len(groups) < K:
        fail("insufficient coverage: %d groups < %d folds" % (len(groups), K))
    rng0 = np.random.RandomState(SEED)
    perm = [groups[i] for i in rng0.permutation(len(groups))]
    fold_of = {g: i % K for i, g in enumerate(perm)}
    fid = np.array([fold_of[g] for g in gk])
    pols = ["adaptive", "fixed", "random"]
    acc = {p: {b: {"y": [], "p": [], "f1": []} for b in BUDGETS} for p in pols}
    changed = tot2 = 0
    for f in range(K):
        te, tr = np.where(fid == f)[0], np.where(fid != f)[0]
        assert not ({gk[i] for i in te} & {gk[i] for i in tr}), "group overlap"
        if len(np.unique(y[tr])) < NC:
            fail("insufficient coverage: fold %d train lacks a class" % f)
        if len(np.unique(y[te])) < NC:
            print("WARN fold %d report set lacks classes %s" % (f, sorted(set(range(NC)) - set(y[te]))))
        B = make_bins(F, tr)
        L, prior = fit(B[tr], y[tr])
        order = info_gain_rank(L, prior)
        for pol in pols:
            pr, sec, f2 = predict(B[te], L, prior, pol, order, np.random.RandomState(SEED + f))
            if pol == "adaptive":
                changed += sum(s != f2 for s in sec); tot2 += len(sec)
            for b in BUDGETS:
                a = acc[pol][b]
                a["y"].append(y[te]); a["p"].append(pr[b]); a["f1"].append(macro_f1(y[te], pr[b]))
    res = {"folds": K, "groups": len(groups), "n": int(len(y)), "second_query_changed_frac": changed / max(tot2, 1), "results": {}}
    print("budget policy   pooledF1  foldMeanF1  correct/total")
    for b in BUDGETS:
        cat = {}
        for pol in pols:
            yy, pp = np.concatenate(acc[pol][b]["y"]), np.concatenate(acc[pol][b]["p"])
            cat[pol] = (yy, pp)
            r = {"pooled_macro_f1": macro_f1(yy, pp), "fold_mean_macro_f1": float(np.mean(acc[pol][b]["f1"])),
                 "correct": int((yy == pp).sum()), "total": int(len(yy))}
            res["results"]["%s@%d" % (pol, b)] = r
            print("%-6d %-10s %.3f     %.3f       %d/%d" % (b, pol, r["pooled_macro_f1"], r["fold_mean_macro_f1"], r["correct"], r["total"]))
        ya, pa = cat["adaptive"]
        for base in ("fixed", "random"):
            ok = (pa == ya); ob = (cat[base][1] == cat[base][0])
            w, l = int((ok & ~ob).sum()), int((~ok & ob).sum())
            res["results"]["adaptive_vs_%s@%d" % (base, b)] = {"wins": w, "losses": l}
            print("       adaptive vs %-6s wins %d losses %d" % (base, w, l))
    print("Second adaptive query differs from fixed second channel: %.1f%% of test cycles" % (100 * res["second_query_changed_frac"]))
    print("Note: pooled over all held-out folds; retrospective replay of recorded channels, not new physical tests.")
    if "--json" in sys.argv:
        print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
