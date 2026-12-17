from __future__ import annotations

import io
import re
import urllib.request
import zipfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
PROCESSED = ROOT / "data" / "processed"

OPENML_IDS = {"emotions": 40589, "enron": 40590, "scene": 40595, "yeast": 40597, "birds": 40588, "genbase": 40591,
              "image": 40592, "langlog": 40593, "slashdot": 40596}
UCO = {"flags": "Flags", "cal500": "CAL500", "medical": "Medical", "corel5k": "Corel5k", "tmc2007": "tmc2007-500",
       "20ng": "20NG", "imdb": "Imdb", "ohsumed": "Ohsumed", "bibtex": "Bibtex", "mediamill": "Mediamill",
       "water_quality": "Water-quality", "chd49": "CHD_49", "foodtruck": "Foodtruck", "eukaryote": "EukaryotePseAAC",
       "reutersk500": "Reuters-K500"}
UCO_URL = "http://www.uco.es/grupos/kdis/MLLResources/ucobigfiles/Datasets/Full/{}_Meka.zip"
DATASETS = sorted({**OPENML_IDS, **UCO})


def _num(v: str):
    try:
        return float(v)
    except ValueError:
        return None


def _parse_meka(lines):
    C, attrs, rows, in_data = None, [], [], False
    for line in lines:
        line = line.strip()
        if not line or line.startswith("%"):
            continue
        if not in_data:
            low = line.lower()
            if low.startswith("@relation"):
                C = int(re.search(r"-C\s+(-?\d+)", line).group(1))
            elif low.startswith("@attribute"):
                m = re.match(r"@attribute\s+('[^']*'|\"[^\"]*\"|\S+)\s+(.*)$", line, re.I)
                name, typ = m.group(1).strip("'\""), m.group(2).strip()
                if typ.startswith("{"):
                    vals = [v.strip().strip("'\"") for v in typ.strip("{}").split(",")]
                    nums = [_num(v) for v in vals]
                    code = (dict(zip(vals, nums)) if all(x is not None for x in nums)
                            else {v: float(i) for i, v in enumerate(vals)})
                    attrs.append((name, "nominal", code, code[vals[0]]))
                elif typ.lower() in ("numeric", "real", "integer"):
                    attrs.append((name, "numeric", None, 0.0))
                else:
                    attrs.append((name, "string", None, 0.0))
            elif low.startswith("@data"):
                in_data = True
            continue
        rows.append(line)

    def conv(j, v):
        v = v.strip().strip("'\"")
        kind = attrs[j][1]
        return attrs[j][2][v] if kind == "nominal" else (0.0 if kind == "string" else float(v))

    M = np.tile(np.array([a[3] for a in attrs], dtype=np.float32), (len(rows), 1))
    for i, line in enumerate(rows):
        if line.startswith("{"):
            for item in line.strip("{}").split(","):
                item = item.strip()
                if item:
                    k, v = item.split(None, 1)
                    M[i, int(k)] = conv(int(k), v)
        else:
            for j, v in enumerate(line.split(",")):
                M[i, j] = conv(j, v)
    m = len(attrs)
    lab = list(range(C)) if C > 0 else list(range(m + C, m))
    feat = [j for j in range(m) if j not in set(lab) and attrs[j][1] != "string"]
    return M[:, feat], M[:, lab].astype(np.int8), [attrs[j][0] for j in lab]


def _load_uco(name: str):
    f = UCO[name]
    z = RAW / "uco" / f"{f}_Meka.zip"
    if not z.exists():
        z.parent.mkdir(parents=True, exist_ok=True)
        with urllib.request.urlopen(UCO_URL.format(f)) as r:
            z.write_bytes(r.read())
    with zipfile.ZipFile(z) as zf:
        member = next(m for m in zf.namelist() if m.lower() == f"{f}.arff".lower())
        text = zf.read(member).decode("utf-8", errors="replace")
    return _parse_meka(io.StringIO(text))


def _load_openml(name: str):
    from sklearn.datasets import fetch_openml

    b = fetch_openml(data_id=OPENML_IDS[name], as_frame=True, parser="auto", data_home=str(RAW / "openml"))
    X = b.data.apply(lambda c: c.cat.codes if hasattr(c, "cat") else c).to_numpy(np.float32)
    T = b.target
    labels = list(T.columns)
    Y = np.zeros((len(T), len(labels)), dtype=np.int8)
    for j, c in enumerate(labels):
        col = T[c].astype(str).str.upper()
        Y[:, j] = col.isin(["TRUE", "1", "1.0"]).to_numpy()
    return X, Y, labels


def load(name: str):
    PROCESSED.mkdir(parents=True, exist_ok=True)
    cache = PROCESSED / f"{name}.npz"
    if cache.exists():
        z = np.load(cache, allow_pickle=True)
        return z["X"], z["Y"], list(z["labels"])
    if name in OPENML_IDS:
        X, Y, labels = _load_openml(name)
    elif name in UCO:
        X, Y, labels = _load_uco(name)
    else:
        raise ValueError(f"unknown dataset {name}")
    np.savez_compressed(cache, X=X, Y=Y, labels=np.array(labels, dtype=object))
    return X, Y, labels


def digest(name: str):
    import hashlib

    X, Y, _ = load(name)
    return (len(X), X.shape[1], Y.shape[1], hashlib.sha256(np.ascontiguousarray(X, np.float32).tobytes()).hexdigest(),
            hashlib.sha256(np.ascontiguousarray(Y, np.int8).tobytes()).hexdigest())


def main(argv=None):
    import argparse
    import csv

    ap = argparse.ArgumentParser(prog="python -m mlstream.data")
    ap.add_argument("names", nargs="*", default=DATASETS)
    names = ap.parse_args(argv).names
    with open(ROOT / "data" / "checksums.csv") as fh:
        ref = {r["dataset"]: r for r in csv.DictReader(fh)}
    bad = 0
    for name in names:
        n, d, L, hx, hy = digest(name)
        r = ref[name]
        ok = (n, d, L, hx, hy) == (int(r["instances"]), int(r["features"]), int(r["labels"]), r["sha256_X"], r["sha256_Y"])
        bad += not ok
        print(f"{name:14s} n={n:6d} d={d:5d} L={L:4d} {'ok' if ok else 'MISMATCH'}", flush=True)
    raise SystemExit(1 if bad else 0)


if __name__ == "__main__":
    main()
