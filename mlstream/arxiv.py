from __future__ import annotations

import re
from email.utils import parsedate_to_datetime
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
TEXT = ROOT / "data" / "text"
RAW = ROOT / "data" / "raw" / "arxiv"
META = RAW / "arxiv_cs_meta.parquet"
SNAPSHOT = "librarian-bots/arxiv-metadata-snapshot"
SNAPSHOT_REVISION = "5071ce89fe1da64b9d51284b44b924412cd044b7"
EVENT_DATE = "2022-11-30"
TOKEN = re.compile(r"(?u)\b[a-z][a-z0-9\-]+\b")


def download():
    import urllib.request

    RAW.mkdir(parents=True, exist_ok=True)
    for i in range(11):
        f = RAW / f"train-{i:05d}-of-00011.parquet"
        if not f.exists():
            url = f"https://huggingface.co/datasets/{SNAPSHOT}/resolve/{SNAPSHOT_REVISION}/data/{f.name}"
            urllib.request.urlretrieve(url, f)


def extract_meta():
    import pyarrow as pa
    import pyarrow.compute as pc
    import pyarrow.parquet as pq

    if META.exists():
        return pq.read_table(META).to_pandas()
    parts = []
    for f in sorted(RAW.glob("train-*.parquet")):
        t = pq.read_table(f, columns=["id", "categories", "title", "abstract", "versions"])
        t = t.filter(pc.match_substring_regex(t["categories"], r"(^| )cs\."))
        v1 = []
        for vs in t["versions"].to_pylist():
            first = next((v for v in vs if v["version"] == "v1"), vs[0])
            v1.append(parsedate_to_datetime(first["created"]).replace(tzinfo=None))
        parts.append(pa.table({"id": t["id"], "v1": pa.array(v1, pa.timestamp("s")), "categories": t["categories"],
                               "title": t["title"], "abstract": t["abstract"]}))
    df = pa.concat_tables(parts).to_pandas().drop_duplicates("id", keep="last")
    meta = pa.Table.from_pandas(df, preserve_index=False)
    meta = meta.take(pc.sort_indices(meta, [("v1", "ascending"), ("id", "ascending")]))
    pq.write_table(meta, META)
    return meta.to_pandas()


def cs_labels(categories: str) -> list[str]:
    return [c for c in categories.split() if c.startswith("cs.")]


def _texts(df):
    return (df["title"] + " " + df["abstract"]).str.replace(r"\s+", " ", regex=True).str.lower().tolist()


def build(name="arxiv_cs_hash", start="2018-01-01", end="2026-10-01", per_month=1000, n_features=1024,
          vocab_from="2017-01-01", min_label_count=100, seed=0):
    from sklearn.feature_extraction.text import HashingVectorizer, TfidfTransformer

    meta = extract_meta()
    rng = np.random.default_rng(seed)
    pre = meta[(meta.v1 >= vocab_from) & (meta.v1 < start)]
    s = meta[(meta.v1 >= start) & (meta.v1 < end)]
    month = s.v1.dt.to_period("M")
    keep = []
    for _, idx in s.groupby(month).indices.items():
        keep.extend(np.sort(rng.choice(idx, size=min(per_month, len(idx)), replace=False)))
    s = s.iloc[np.sort(np.asarray(keep))]
    labs = [cs_labels(c) for c in s.categories]
    counts = {}
    for ls in labs:
        for lab in ls:
            counts[lab] = counts.get(lab, 0) + 1
    names = sorted(lab for lab, c in counts.items() if c >= min_label_count)
    col = {lab: j for j, lab in enumerate(names)}
    Y = np.zeros((len(s), len(names)), dtype=np.int8)
    for i, ls in enumerate(labs):
        for lab in ls:
            if lab in col:
                Y[i, col[lab]] = 1
    vec = HashingVectorizer(n_features=n_features, alternate_sign=False, norm=None, token_pattern=TOKEN.pattern,
                            stop_words="english", lowercase=False)
    tfidf = TfidfTransformer(sublinear_tf=True).fit(vec.transform(_texts(pre)))
    X = tfidf.transform(vec.transform(_texts(s))).astype(np.float32).toarray()
    dates = s.v1.dt.strftime("%Y-%m-%d").to_numpy()
    events = {EVENT_DATE: int(np.searchsorted(dates, EVENT_DATE))}
    out = RAW / f"{name}.npz"
    np.savez_compressed(
        out, X=X, Y=Y, labels=np.array(names, dtype=object),
        features=np.array([f"h{j}" for j in range(n_features)], dtype=object), ids=s["id"].to_numpy(dtype=object),
        dates=dates.astype(object), events=np.array([events], dtype=object),
        config=np.array([dict(start=start, end=end, per_month=per_month, n_features=n_features, features="hash",
                              vocab_from=vocab_from, min_label_count=min_label_count, seed=seed,
                              n_pre=len(pre))], dtype=object))
    return out


def load(name="arxiv_cs_hash"):
    z = np.load(TEXT / f"{name}.npz", allow_pickle=True)
    extra = {k: z[k] for k in ("features", "ids", "dates")}
    extra["events"] = z["events"][0]
    extra["config"] = z["config"][0]
    return z["X"], z["Y"], list(z["labels"]), extra


if __name__ == "__main__":
    download()
    print(build())
