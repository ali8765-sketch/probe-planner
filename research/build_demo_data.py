#!/usr/bin/env python3
"""research/build_demo_data.py: build PROBE_DATA JS from a probe_pilot zip (offline)."""
import argparse
import itertools
import json
import os
import sys
import tempfile

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import probe_pilot as pp

SENSORS = [
    ("PS1", "Pressure sensor 1", "bar"),
    ("PS2", "Pressure sensor 2", "bar"),
    ("EPS1", "Motor power", "W"),
    ("FS1", "Volume flow 1", "L/min"),
    ("FS2", "Volume flow 2", "L/min"),
    ("TS1", "Temperature sensor 1", "°C"),
]
BUDGETS = (1, 2, 3, 6)
NFOLD = 5
SEED = 20240


def make_groups(profile):
    keys = [tuple(r) for r in profile[:, [0, 1, 3]].tolist()]
    uniq = sorted(set(keys))
    perm = np.random.RandomState(SEED).permutation(len(uniq))
    fold_of = {uniq[g]: int(pos % NFOLD) for pos, g in enumerate(perm)}
    return np.array([fold_of[k] for k in keys])


def score(y, p):
    y = np.asarray(y)
    p = np.asarray(p)
    return {
        "macroF1": float(pp.macro_f1(y, p)),
        "correct": int((y == p).sum()),
        "total": int(len(y)),
    }


def static_predict(B, L, prior, combo):
    lp = np.tile(np.log(np.asarray(prior) + 1e-12), (len(B), 1))
    for c in combo:
        lp += np.log(L[c][:, B[:, c]].T + 1e-12)
    return lp.argmax(1)


def best_combo(B, y, L, prior, k):
    best, bs = None, -1.0
    for combo in itertools.combinations(range(B.shape[1]), k):
        s = float(pp.macro_f1(y, static_predict(B, L, prior, combo)))
        if s > bs + 1e-12:
            best, bs = combo, s
    return best


def clean(x):
    return json.loads(json.dumps(x, default=lambda o: o.tolist() if hasattr(o, "tolist") else float(o)))


def main():
    global SENSORS, BUDGETS
    ap = argparse.ArgumentParser()
    ap.add_argument("zip")
    ap.add_argument("out")
    ap.add_argument("--without-temperature", action="store_true")
    a = ap.parse_args()
    if a.without_temperature:
        SENSORS = SENSORS[:-1]
        pp.SENSORS = [sensor[0] for sensor in SENSORS]
        BUDGETS = pp.BUDGETS = (1, 2, 3, 5)

    profile, F = pp.load(a.zip)
    y = profile[:, 2].astype(int)
    folds_id = make_groups(profile)
    classes = np.unique(y)
    pool = {k: {"a": [], "f": [], "j": [], "y": []} for k in BUDGETS}
    folds_out, held_idx = [], []

    for f in range(NFOLD):
        tr = np.where(folds_id != f)[0]
        te = np.where(folds_id == f)[0]
        if set(y[tr]) != {0, 1, 2} or not len(te):
            raise ValueError(f"Insufficient training or test data in fold {f}")
        held_idx.append(te)
        B = pp.make_bins(F, tr)
        L, prior = pp.fit(B[tr], y[tr])
        order = pp.info_gain_rank(L, prior)
        rng = np.random.RandomState(SEED + f)
        preds, _second, _fixed2 = pp.predict(B[te], L, prior, "adaptive", order, rng)
        rng2 = np.random.RandomState(SEED + f)
        fpreds, _s2, _f2 = pp.predict(B[te], L, prior, "fixed", order, rng2)
        fixed_out = {}
        for k in BUDGETS:
            combo = best_combo(B[tr], y[tr], L, prior, k)
            jp = static_predict(B[te], L, prior, combo)
            pool[k]["a"].append(np.asarray(preds[k]))
            pool[k]["f"].append(np.asarray(fpreds[k]))
            pool[k]["j"].append(jp)
            pool[k]["y"].append(y[te])
            fixed_out[str(k)] = [int(c) for c in combo]
        folds_out.append({
            "prior": np.asarray(prior).tolist(),
            "likelihood": np.asarray(L).tolist(),
            "fixed": fixed_out["3"],
            "marginal": [int(i) for i in order],
            "joint": fixed_out,
        })

    metrics = []
    for k in BUDGETS:
        yy = np.concatenate(pool[k]["y"])
        metrics.append({
            "budget": k,
            "adaptive": score(yy, np.concatenate(pool[k]["a"])),
            "fixed": score(yy, np.concatenate(pool[k]["f"])),
            "joint_fixed": score(yy, np.concatenate(pool[k]["j"])),
        })

    cases = []
    for c in classes:
        for f in range(NFOLD):
            rows = held_idx[f][y[held_idx[f]] == c]
            if len(rows):
                i = int(rows.min())
                Bf = pp.make_bins(F, np.where(folds_id != f)[0])
                cases.append({
                    "id": f"cycle-{i+1}",
                    "name": f"Recorded cycle {i+1}",
                    "fold": f,
                    "observations": [
                        {"bin": int(Bf[i, s]),
                         "mean": float(F[i, s, 0]),
                         "std": float(F[i, s, 1])} for s in range(len(SENSORS))],
                    "truth": int(c),
                })
                break

    data = {
        "sensors": [{"id": i, "name": n, "unit": u} for i, n, u in SENSORS],
        "cases": cases,
        "folds": folds_out,
        "metrics": metrics,
    }
    text = "globalThis.PROBE_DATA=" + json.dumps(clean(data), allow_nan=False) + ";\n"

    d = os.path.dirname(os.path.abspath(a.out))
    os.makedirs(d, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=d, suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(text)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, a.out)
    except BaseException:
        if os.path.exists(tmp):
            os.remove(tmp)
        raise


if __name__ == "__main__":
    main()
