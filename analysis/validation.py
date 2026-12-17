from __future__ import annotations

import numpy as np
import pandas as pd

from experiments import config as C
from mlstream import mlbels, models
from mlstream.streams import load_stream

from . import common as K

TOL, SHARE, BIAS = 0.02, 0.75, 0.01
PUBLISHED_R1 = C.ROOT / "external" / "mlhat" / "results" / "per_dataset"
R1 = {"Flags": ("flags", 194, 7), "WaterQuality": ("water_quality", 1060, 14), "Emotions": ("emotions", 593, 6),
      "Birds": ("birds", 645, 19), "Yeast": ("yeast", 2417, 14), "Scene": ("scene", 2407, 6),
      "Medical": ("medical_ord", 978, 45), "Enron": ("enron", 1702, 53)}
R1_MODELS = {"MLHAT": ("MLHAT", "MLHAT-g200-d5-t0.05"), "BR-ARF": ("ARF", "BR-ARF")}
R1_MEAS = {"micro_f1": "micro_f1", "macro_f1": "macro_f1", "example_f1": "example_f1", "hamming": "hamming_loss",
           "subset_acc": "subset_acc"}
R2 = {"CAL500": ("cal500", 502, 174), "CHD49": ("chd49", 555, 6), "Enron": ("enron", 1702, 53),
      "Medical": ("medical_ord", 978, 45), "Slashdot": ("slashdot_ord", 3782, 22), "Yeast": ("yeast", 2417, 14),
      "Reuters": ("reutersk500", 6000, 103), "TMC": ("tmc2007_ord", 28600, 22)}
R2_PUBLISHED = {
    "ML-BELS": {"CAL500": (0.238, 0.398, 0.379), "CHD49": (0.498, 0.642, 0.643), "Enron": (0.371, 0.511, 0.508),
                "Medical": (0.584, 0.613, 0.618), "Slashdot": (0.361, 0.371, 0.362), "Yeast": (0.503, 0.632, 0.635),
                "Reuters": (0.377, 0.411, 0.373), "TMC": (0.494, 0.652, 0.609)},
    "ARkNN": {"CAL500": (0.226, 0.368, 0.364), "CHD49": (0.443, 0.584, 0.605), "Enron": (0.373, 0.501, 0.479),
              "Medical": (0.461, 0.520, 0.518), "Slashdot": (0.318, 0.369, 0.357), "Yeast": (0.454, 0.584, 0.581),
              "Reuters": (0.343, 0.398, 0.347), "TMC": (0.469, 0.599, 0.563)}}
R2_MODELS = {"ML-BELS": ("ML-BELS-a5-b5-c1-m3", (1, 2, 3, 4, 5)), "ARkNN": ("MOA-ARkNN", (1,))}
R2_MEAS = ("example_acc", "example_f1", "micro_f1")
R3 = {"Birds": ("birds", 645, 19, 1.01), "CAL500": ("cal500", 502, 174, 26.04), "Corel5k": ("corel5k", 5000, 374, 3.52),
      "Emotions": ("emotions", 593, 6, 1.87), "Enron": ("enron", 1702, 53, 4.27),
      "Eukaryote": ("eukaryote", 7766, 22, 1.15), "Flags": ("flags", 194, 7, 3.39), "Genbase": ("genbase", 662, 27, 1.25),
      "Imdb": ("imdb", 120919, 28, 1.00), "Langlog": ("langlog", 1460, 75, 15.94),
      "Mediamill": ("mediamill", 43907, 101, 4.38), "Medical": ("medical_ord", 978, 45, 1.25),
      "Ohsumed": ("ohsumed", 13929, 23, 0.81), "Reuters": ("reutersk500", 6000, 103, 0.11),
      "Scene": ("scene", 2407, 6, 1.07), "Tmc2007": ("tmc2007_ord", 28596, 22, 2.22),
      "Water-Qual": ("water_quality", 1060, 14, 5.07), "Yeast": ("yeast", 2417, 14, 4.24)}
R3_PUBLISHED = {
    "Birds": (0.4643, 0.0952), "CAL500": (0.0000, 0.3512), "Corel5k": (0.0334, 0.2126), "Emotions": (0.2348, 0.5562),
    "Enron": (0.2951, 0.1392), "Eukaryote": (0.7153, 0.8056), "Flags": (0.0622, 0.6269), "Genbase": (0.8790, 0.9218),
    "Imdb": (0.4039, 0.0068), "Langlog": (0.1439, 0.3692), "Mediamill": (0.1607, 0.5594), "Medical": (0.4360, 0.5374),
    "Ohsumed": (0.4650, 0.0047), "Reuters": (1.0000, 0.0000), "Scene": (0.8396, 0.8892), "Tmc2007": (0.1949, 0.5282),
    "Water-Qual": (0.0198, 0.5197), "Yeast": (0.1540, 0.5599)}
R3_MODEL = "MOA-MLSAMPkNN"
ALPHA, CARD_TOL = 0.995, 0.01
BR_CHECK = ["BR-ARF-l6-g200-f0.6", "BR-SRP-l6-s0.6-g50", "BR-LevBag-w6-d0.01-g200", "BR-LR"]
FOLDER = "validation"


def file_order(stream):
    X, Y, _ = load_stream(stream, 1)
    return X, Y


def identity(stream, n, L, card=None):
    X, Y = file_order(stream)
    ok = X.shape[0] == n and Y.shape[1] == L
    if card is not None:
        ok = ok and abs(float(Y.sum(1).mean()) - card) <= CARD_TOL
    return ok


def run_scores(stream, model):
    f = K.find([FOLDER], stream, model, 1)
    r = K.read(f)
    return (None, r["status"]) if r.get("status") else (K.scores(f), None)


def mlbels_scores(stream, seed):
    f = K.RUNS / FOLDER / "mlbels" / f"{stream}__s{seed}.npz"
    if f.exists():
        return np.load(f)["S"]
    X, Y = file_order(stream)
    S, _ = mlbels.run(X, Y, seed=seed, N1=5, N2=5, N3=1, max_learners=3)
    f.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(f, S=S.astype(np.float32))
    return S


def chunk_means(Y, P, n):
    c = mlbels.chunk_size_for(n)
    vals = [K.metrics(Y[a:a + c], P[a:a + c]) for a in range(c, n, c)]
    return {k: float(np.mean([v[k] for v in vals])) for k in R2_MEAS}


def mlsamp_measures(Y, P):
    Y, P = Y.astype(bool), P.astype(bool)
    tp, fp, fn = (Y & P).sum(1), (~Y & P).sum(1), (Y & ~P).sum(1)
    em = (Y == P).all(1)
    sE = sP = sR = b = 0.0
    for i in range(len(Y)):
        sE = sE * ALPHA + float(em[i])
        if tp[i] + fp[i] > 0:
            sP = sP * ALPHA + tp[i] / (tp[i] + fp[i])
        if tp[i] + fn[i] > 0:
            sR = sR * ALPHA + tp[i] / (tp[i] + fn[i])
        b = b * ALPHA + 1.0
    pa, ra = sP / b, sR / b
    den = Y.sum(1) + P.sum(1)
    fi = np.where(den > 0, 2 * tp / np.maximum(den, 1), 0.0)
    return {"subset_a": sE / b, "f_a": 2 * pa * ra / (pa + ra) if pa + ra > 0 else 0.0,
            "subset_b": float(em.mean()), "f_b": float(fi.mean())}


def verdict(diffs):
    d = np.array([x for x in diffs if x is not None and not np.isnan(x)])
    if not len(d):
        return "no comparison", 0.0, 0.0, 0
    share, bias = float((np.abs(d) <= TOL).mean()), float(d.mean())
    ok = share >= SHARE and -BIAS <= bias <= BIAS
    return ("validated" if ok else "not validated"), share, bias, len(d)


def br_check():
    X, Y = file_order("yeast")
    X = X[:500]
    out = []
    for nm in BR_CHECK:
        full = models.build(nm, n_labels=Y.shape[1], n_features=X.shape[1], seed=1)
        one = models.build(nm, n_labels=1, n_features=X.shape[1], seed=1)
        pa, pb = [], []
        for i in range(len(X)):
            x = {j: float(v) for j, v in enumerate(X[i])}
            pa.append(full.predict_proba(x)[0])
            pb.append(one.predict_proba(x)[0])
            full.learn(x, Y[i])
            one.learn(x, Y[i][:1])
        pa, pb = np.array(pa), np.array(pb)
        out.append((nm, float(np.abs(pa - pb).max()), int(((pa >= 0.5) != (pb >= 0.5)).sum())))
    return out


def run(num):
    summary = {}
    pub = {m: pd.read_csv(PUBLISHED_R1 / f"{m}.csv").set_index("Dataset") for m in R1_MEAS}
    for label, (col, model) in R1_MODELS.items():
        diffs = []
        for k, (s, n, L) in R1.items():
            if not identity(s, n, L):
                continue
            S, _ = run_scores(s, model)
            if S is None:
                diffs.append(np.nan)
                continue
            Y = file_order(s)[1]
            diffs.append(K.metrics(Y, S >= 0.5)["micro_f1"] - float(pub["micro_f1"].at[k, col]))
        summary[label] = ("esteban2024mlhat", *verdict(diffs))
    for label, (model, seeds) in R2_MODELS.items():
        diffs = []
        for k, (s, n, L) in R2.items():
            if not identity(s, n, L):
                continue
            Y = file_order(s)[1]
            vals = []
            for sd in seeds:
                S = mlbels_scores(s, sd) if label == "ML-BELS" else run_scores(s, model)[0]
                if S is None:
                    break
                vals.append(chunk_means(Y, S >= 0.5, len(Y)))
            if not vals:
                diffs.append(np.nan)
                continue
            diffs.append(float(np.mean([v["micro_f1"] for v in vals])) - R2_PUBLISHED[label][k][2])
        summary[label] = ("bakhshi2024mlbels", *verdict(diffs))
    fa, fb = [], []
    for k, (s, n, L, card) in R3.items():
        if not identity(s, n, L, card):
            continue
        S, _ = run_scores(s, R3_MODEL)
        if S is None:
            fa.append(np.nan)
            fb.append(np.nan)
            continue
        m = mlsamp_measures(file_order(s)[1], S >= 0.5)
        fa.append(m["f_a"] - R3_PUBLISHED[k][1])
        fb.append(m["f_b"] - R3_PUBLISHED[k][1])
    summary["MLSAMPkNN"] = ("roseberry2019multilabel", *verdict(fb))
    va = verdict(fa)
    lines = [r"\begin{tabular}{@{}llrrrl@{}}", r"\toprule",
             r"Integration & Published numbers & $n$ & Repr. & Diff. & Verdict \\", r"\midrule"]
    for label in ("ML-BELS", "ARkNN", "MLSAMPkNN", "MLHAT", "BR-ARF"):
        ref, v, share, bias, n = summary[label]
        sup = r"\textsuperscript{a}" if label == "MLSAMPkNN" and v == "validated" else ""
        lines.append(f"{label} & \\citet{{{ref}}} & {n} & {share:.0%}".replace("%", r"\%")
                     + f" & ${bias:+.3f}$ & {v}{sup} \\\\")
    lines += [r"\botrule", r"\end{tabular}"]
    K.write_table("tab_valid.tex", "\n".join(lines))
    num.section("Validation of the integrations")
    for label, (ref, v, share, bias, n) in summary.items():
        num.add(label, f"{v}, reproduced {share:.0%}, mean difference {bias:+.3f}, n = {n}")
    num.add("MLSAMPkNN with the evaluator of the authors' repository (forgetting factor 0.995)",
            f"{va[0]}, reproduced {va[1]:.0%}, mean difference {va[2]:+.3f}, n = {va[3]}")
    for nm, dmax, ndec in br_check():
        num.add(f"BR check on yeast (500 instances, label 0), {nm}",
                f"maximum difference {dmax:.1e}, different decisions {ndec}")
