from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / "runs"
RECORDS = ROOT / "records"

RBF = ["moa_rbf_abrupt", "moa_rbf_gradual", "moa_rbf_dependency", "moa_rbf_cardinality", "moa_rbf_recurring"]
PART = ["moa_part_abrupt_q5", "moa_part_abrupt_q10", "moa_part_abrupt_q15", "moa_part_gradual_q5",
        "moa_part_gradual_q10", "moa_part_gradual_q15", "moa_part_recurring_q10", "moa_part_meta_q10",
        "moa_part_stationary"]
SMALL = ["flags", "emotions", "cal500", "birds", "medical_ord", "enron", "scene", "yeast", "slashdot_ord"]
MEDIUM = ["corel5k", "ohsumed_ord", "20ng_ord", "tmc2007_ord", "mediamill"]
TEXT = ["pubmed_dis_covid_hash", "arxiv_cs_hash"]
REALS = SMALL + MEDIUM + ["imdb"]
PERMUTED = [s for s in REALS if not s.endswith("_ord")]
TEMPORAL = [s for s in REALS if s.endswith("_ord")]
GROUPS = {"RBF": RBF, "Part": PART, "Perm.": PERMUTED, "Temp.": TEMPORAL, "Text": TEXT}
STREAMS = [s for ss in GROUPS.values() for s in ss]
DRIFT_STREAMS = RBF + [s for s in PART if s != "moa_part_stationary"]
MULTI_DRIFT = ["moa_rbf_multi4", "moa_part_multi4_q10"]

SPARSE = ["enron", "corel5k", "imdb", "medical_ord", "slashdot_ord", "ohsumed_ord", "20ng_ord", "tmc2007_ord",
          "pubmed_dis_covid_hash", "arxiv_cs_hash"]
SPARSE_MAX_NONZERO = 0.25


def regime(stream):
    return "sparse" if stream in SPARSE else "dense"


def seeds(stream):
    return (2, 3, 4) if stream in PERMUTED else (1, 2, 3, 4)


DENSE_TUNE = ["moa_tune_stationary", "moa_tune_abrupt", "moa_tune_gradual", "moa_part_tune_abrupt",
              "image", "water_quality", "chd49", "foodtruck", "eukaryote"]
SPARSE_TUNE = ["langlog_ord", "genbase", "bibtex", "reutersk500"]
TUNE = {"dense": DENSE_TUNE, "sparse": SPARSE_TUNE}
TUNE_SEEDS = (101, 102)
DRAW_SEED = 20261110
BUDGET = 8

GRIDS = {
    "sGBDT-MO": [f"sGBDT-MO-g{g}-d{d}-l{lam}-s{s}{init}-K8-mf100{D}"
                 for g in (10, 25) for d in ("0.05", "0.2") for lam in ("0.1", "1") for s in (20, 40)
                 for init in ("", "-NBinit-NBplatt", "-STinit") for D in ("", "-D8", "-D10", "-D12")],
    "MOA-MLSAMPkNN": [f"MOA-MLSAMPkNN-k{k}-w{w}" for k in (3, 5, 7) for w in (500, 1000, 2000)],
    "MOA-ARkNN": [f"MOA-ARkNN-k{k}-w{w}" for k in (3, 5, 7) for w in (250, 500, 1000)],
    "ML-BELS": [f"ML-BELS-a{a}-b{b}-c{c}-m{m}" for a in (5, 10) for b in (5, 10) for c in (1, 20) for m in (3, 5)],
    "BR-ARF": [f"BR-ARF-l{lam}-g{g}-f{f}" for lam in (3, 6) for g in (50, 200) for f in ("0.6", "s")],
    "MLHAT": ([f"MLHAT-g{g}-c{c}-e{e}-d{d}" for g in (50, 200) for c in (250, 750) for e in ("0.1", "0.3") for d in (5, 7)]
              + [f"MLHAT-g{g}-c750-e0.1-d{d}-t{t}" for g in (50, 200) for d in (2, 7) for t in ("0.3", "1.0", "3.0")]),
    "BR-SRP": [f"BR-SRP-l{lam}-s{s}-g{g}" for lam in (3, 6) for s in ("0.6", "s") for g in (50, 200)],
    "BR-LevBag": [f"BR-LevBag-w{w}-d{d}-g{g}" for w in (3, 6) for d in ("0.002", "0.01") for g in (50, 200)],
}
CRITERIA = {"micro_f1": False, "macro_f1": False, "hamming_loss": True}

SGBT_GRID = [f"MOA-BR-SGBT-s{s}-L{lr}-M{m}" for s, lr in ((10, "0.2"), (20, "0.1"), (50, "0.025"), (100, "0.0125"))
             for m in (1, 10)]

SHORT = {"sGBDT-MO": "MuSt-GBT", "MOA-MLSAMPkNN": "MLSAMPkNN", "MOA-ARkNN": "ARkNN", "ML-BELS": "ML-BELS",
         "BR-ARF": "BR-ARF", "MLHAT": "MLHAT", "BR-SRP": "BR-SRP", "BR-LevBag": "BR-LevBag", "BR-LR": "BR-LR",
         "BR-SGBT": "BR-SGBT"}
METHODS = ["MuSt-GBT", "MLSAMPkNN", "ARkNN", "ML-BELS", "BR-ARF", "MLHAT", "BR-SRP", "BR-LevBag", "BR-LR"]
CONTROL = "MuSt-GBT"

TUNED = {"dense": "sGBDT-MO-g10-d0.05-l1-s40-NBinit-NBplatt-K8-mf100-D10",
         "sparse": "sGBDT-MO-g25-d0.05-l1-s40-STinit-K8-mf100-D10"}
FROZEN = {"dense": "sGBDT-MO-g10-d0.05-l1-s40-NBinit-NBplatt-K8-mf100-D10-Anone-Kmem1750",
          "sparse": "sGBDT-MO-g25-d0.05-l1-s40-STinit-K8-mf100-D10-Anone"}
EARLIER_DENSE = "sGBDT-MO-g10-d0.05-l1-s40-NBinit-NBplatt-K8-mf100-D10-Anone"
SELECTED = {
    "sGBDT-MO": FROZEN,
    "MOA-MLSAMPkNN": {"dense": "MOA-MLSAMPkNN-k3-w2000", "sparse": "MOA-MLSAMPkNN-k3-w2000"},
    "MOA-ARkNN": {"dense": "MOA-ARkNN-k5-w1000", "sparse": "MOA-ARkNN-k3-w500"},
    "ML-BELS": {"dense": "ML-BELS-a10-b5-c20-m3", "sparse": "ML-BELS-a10-b10-c20-m5"},
    "BR-ARF": {"dense": "BR-ARF-l6-g200-f0.6", "sparse": "BR-ARF-l3-g50-f0.6"},
    "MLHAT": {"dense": "MLHAT-g200-c750-e0.1-d2-t0.3", "sparse": "MLHAT-g200-c750-e0.1-d5"},
    "BR-SRP": {"dense": "BR-SRP-l6-s0.6-g50", "sparse": "BR-SRP-l3-s0.6-g50"},
    "BR-LevBag": {"dense": "BR-LevBag-w6-d0.01-g200", "sparse": "BR-LevBag-w3-d0.002-g50"},
    "BR-LR": {"dense": "BR-LR", "sparse": "BR-LR"},
    "BR-SGBT": {"dense": "MOA-BR-SGBT-s20-L0.1-M10", "sparse": "MOA-BR-SGBT-s10-L0.2-M10"},
}


def model_of(family, stream):
    return SELECTED[family][regime(stream)]


def family_of(model):
    for fam, sel in SELECTED.items():
        if model in sel.values():
            return fam
    return None


B = "sGBDT-MO-g10-d0.05-l1-s40"
ABLATION_DENSE = {
    "full": FROZEN["dense"],
    "-Platt": f"{B}-NBinit-K8-mf100-D10-Anone-Kmem1750",
    "-NBinit": f"{B}-K8-mf100-D10-Anone-Kmem1750",
    "-sketch": f"{B}-NBinit-NBplatt-mf100-D10-Anone",
    "-shared": "BR-sGBDT-g10-d0.05-l1-s40-NBinit-NBplatt-mf100-D10-Anone",
    "bagging": f"{B}-NBinit-NBplatt-K8-mf100-D10-Bag-Anone-Kmem1750",
    "init only": FROZEN["dense"].replace("-s40-", "-s0-"),
}
BS = "sGBDT-MO-g25-d0.05-l1"
ABLATION_SPARSE = {
    "full": FROZEN["sparse"],
    "init only": f"{BS}-s0-STinit-K8-mf100-D10-Anone",
    "-STinit": f"{BS}-s40-K8-mf100-D10-Anone",
    "-sketch": f"{BS}-s40-STinit-mf100-D10-Anone",
    "-shared": "BR-sGBDT-g25-d0.05-l1-s40-STinit-mf100-D10-Anone",
    "bagging": f"{BS}-s40-STinit-K8-mf100-D10-Bag-Anone",
}
ROOTS_ONLY = {reg: m.replace("-D10-", "-D0-") for reg, m in FROZEN.items()}
ABLATION_DENSE_STREAMS = [s for s in SMALL + MEDIUM if regime(s) == "dense"] + RBF + PART
ABLATION_SPARSE_STREAMS = [s for s in STREAMS if regime(s) == "sparse"]

TIMING_STREAMS = [("yeast", 2), ("moa_rbf_abrupt", 1), ("mediamill", 2)]
COST_STREAMS = [("yeast", 2), ("scene", 2), ("moa_rbf_abrupt", 1), ("moa_part_abrupt_q10", 1), ("tmc2007_ord", 1),
                ("mediamill", 2)]
COST_REPS = (1, 2, 3)
SHARE_COST_STREAMS = ([(s, 1) for s in ("moa_rbf_abrupt", "moa_rbf_cardinality", "moa_rbf_dependency", "moa_rbf_gradual",
                                         "moa_rbf_recurring")]
                      + [(s, 2) for s in ("flags", "emotions", "scene", "yeast", "birds", "cal500")])
SCALE_STREAMS = [f"moa_escala_L{n}" for n in (10, 25, 50, 100, 200)]
SCALE_LABELS = [f"moa_part_esc_L{n}" for n in (10, 25, 50, 100)]
VECTORIZED = {"full": FROZEN["dense"], "per_label": ABLATION_DENSE["-shared"],
              "vectorized": ABLATION_DENSE["-shared"].replace("BR-sGBDT", "BRV-sGBDT")}
VECTORIZED_STREAMS = SHARE_COST_STREAMS + [(s, 1) for s in SCALE_LABELS] + [("mediamill", 2)]
VECTORIZED_SKETCH = ["moa_part_esc_L25", "moa_part_esc_L50", "moa_part_esc_L100", "mediamill"]
VECTORIZED_MEMORY_MB = 100000
SCALE_FEATURES = [f"moa_ruido_d{d}" for d in (50, 100, 200)]
SCALE_FIXED = ["moa_fixo_L50"]
LEARNABILITY_CALIBRATION = [s for s in DENSE_TUNE if s.startswith("moa_")]
LEARNABILITY_TESTED = (SCALE_LABELS + ["moa_part_esc_L200"] + SCALE_FEATURES + ["moa_ruido_d400", "moa_fixo_L25"]
                       + SCALE_FIXED)

MEMORY_LIMIT_MB = 3000
MAX_HOURS = 12

SERVER_RATIO = 1.5246
SERVER_MAX_HOURS = 18.3
SERVER_MEMORY_MB = 8000
SERVER_MEMORY_LARGE_MB = 64000

BATCH_GRID = [f"XGB-w{w}-r{r}-n{n}-D{d}-lr{lr}" for w in (500, 1000, 2000) for r in (w // 4, w) for n in (50, 100)
              for d in (3, 5) for lr in ("0.1", "0.3")]
BATCH_DRAW_SEED = 20261211
BATCH_SELECTED = {"dense": "XGB-w2000-r500-n100-D5-lr0.3", "sparse": "XGB-w2000-r500-n100-D5-lr0.3"}
BATCH = "XGB"

MOA_BR = {fam: {reg: f"MOA-{m}" for reg, m in SELECTED[fam].items()} for fam in ("BR-ARF", "BR-SRP", "BR-LevBag")}
MOA_COST_SHORT = {"BR-ARF": "BR-ARF (MOA)", "BR-SRP": "BR-SRP (MOA)", "BR-LevBag": "BR-LevBag (MOA)"}

CAP_RUNS = [("moa_part_abrupt_q10", 1), ("moa_part_stationary", 1), ("yeast", 2), ("scene", 2)]
SGBT_REFERENCE = ("genbase", "MOA-BR-SGBT-s20-L0.1-M1", (101, 102))

DATASET_NAMES = {
    "moa_rbf_abrupt": "RBF-abrupt", "moa_rbf_gradual": "RBF-gradual", "moa_rbf_dependency": "RBF-dependency",
    "moa_rbf_cardinality": "RBF-cardinality", "moa_rbf_recurring": "RBF-recurring",
    "moa_part_abrupt_q5": "Part-abrupt-q5", "moa_part_abrupt_q10": "Part-abrupt-q10",
    "moa_part_abrupt_q15": "Part-abrupt-q15", "moa_part_gradual_q5": "Part-gradual-q5",
    "moa_part_gradual_q10": "Part-gradual-q10", "moa_part_gradual_q15": "Part-gradual-q15",
    "moa_part_recurring_q10": "Part-recurring-q10", "moa_part_meta_q10": "Part-meta-q10",
    "moa_part_stationary": "Part-stationary", "flags": "flags", "emotions": "emotions", "cal500": "CAL500",
    "birds": "birds", "enron": "enron", "scene": "scene", "yeast": "yeast", "corel5k": "Corel5k",
    "mediamill": "mediamill", "imdb": "IMDB", "medical_ord": "medical", "slashdot_ord": "slashdot",
    "ohsumed_ord": "Ohsumed", "20ng_ord": "20NG", "tmc2007_ord": "TMC2007", "pubmed_dis_covid_hash": "PubMed",
    "arxiv_cs_hash": "arXiv-CS"}

SENSITIVITY = {
    "lr": ("learning rate $\\eta$", {"dense": ["0.1", "0.5"], "sparse": ["0.1", "0.5"]}),
    "s": ("boosting steps $S$", {"dense": ["10", "20", "80"], "sparse": ["10", "20", "80"]}),
    "D": ("maximum depth $D$", {"dense": ["6", "8", "12"], "sparse": ["6", "8", "12"]}),
    "g": ("grace period $n_g$", {"dense": ["5", "25", "50"], "sparse": ["5", "10", "50"]}),
    "d": ("confidence $\\delta$", {"dense": ["0.01", "0.2"], "sparse": ["0.01", "0.2"]}),
    "l": ("regularisation $\\lambda$", {"dense": ["0.1", "10"], "sparse": ["0.1", "10"]}),
    "b": ("histogram bins $B$", {"dense": ["16", "64"], "sparse": ["16", "64"]}),
    "t": ("tie threshold $\\tau$", {"dense": ["0.01", "0.2"], "sparse": ["0.01", "0.2"]}),
    "w": ("warm-up instances", {"dense": ["100", "500"], "sparse": ["100", "500"]}),
}
CODE_DEFAULTS = {"lr": "0.3", "b": "32", "t": "0.05", "w": "200"}


def _token(name, tok):
    import re

    for part in name.split("-"):
        m = re.fullmatch(rf"{tok}([0-9.]+)", part)
        if m:
            return m.group(1)
    return None


def frozen_value(reg, tok):
    return _token(FROZEN[reg], tok) or CODE_DEFAULTS[tok]


def sensitivity_variant(reg, tok, val):
    import re

    parts = FROZEN[reg].split("-")
    for i, part in enumerate(parts):
        if re.fullmatch(rf"{tok}([0-9.]+)", part):
            parts[i] = f"{tok}{val}"
            return "-".join(parts)
    return f"{FROZEN[reg]}-{tok}{val}"


def sensitivity_configs(reg):
    out = [(None, None, FROZEN[reg])]
    for tok, (_, vals) in SENSITIVITY.items():
        out += [(tok, v, sensitivity_variant(reg, tok, v)) for v in vals[reg]]
    return out
