from __future__ import annotations

import gzip
import json
import re
import time
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from datetime import date, timedelta
from pathlib import Path

import numpy as np

from .arxiv import TOKEN

ROOT = Path(__file__).resolve().parents[1]
TEXT = ROOT / "data" / "text"
RAW = ROOT / "data" / "raw" / "pubmed"
IDS = TEXT / "pubmed_ids.json.gz"
META = RAW / "pubmed_meta.parquet"
TREES = RAW / "mesh2026_trees.json"
MESH_URL = "https://nlmpubs.nlm.nih.gov/projects/mesh/MESH_FILES/xmlmesh/desc2026.gz"
EUTILS = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/"
QUERY = "medline[sb] AND hasabstract AND diseases category[mh] AND {d}[edat]"
TOOL = "must_gbt"
COVID_UI = "D000086382"
EVENTS = {"2020-03-11": "WHO declares the pandemic"}


def _get(url, data=None, tries=6):
    for k in range(tries):
        try:
            req = urllib.request.Request(url, data=data)
            with urllib.request.urlopen(req, timeout=120) as r:
                return r.read()
        except Exception:
            time.sleep(2 * (k + 1))
    raise RuntimeError(f"E-utilities failed: {url[:120]}")


def _months(start, end):
    y, m = map(int, start.split("-"))
    while f"{y:04d}-{m:02d}" < end:
        yield f"{y:04d}-{m:02d}"
        y, m = (y + 1, 1) if m == 12 else (y, m + 1)


def collect_ids(start="2017-01", end="2023-01"):
    out = {}
    for mon in _months(start, end):
        y, m = map(int, mon.split("-"))
        d, ids = date(y, m, 1), {}
        while d.month == m:
            term = QUERY.format(d=d.strftime("%Y/%m/%d"))
            url = (EUTILS + "esearch.fcgi?db=pubmed&retmode=json&retmax=10000&tool=" + TOOL
                   + "&term=" + urllib.parse.quote(term))
            r = json.loads(_get(url))["esearchresult"]
            if int(r["count"]) > 10000:
                raise RuntimeError(f"{d}: {r['count']} > 10000 results")
            ids[d.isoformat()] = r["idlist"]
            time.sleep(0.34)
            d += timedelta(days=1)
        out[mon] = ids
    return out


def fetch(start="2017-01", end="2023-01", per_month=1000, seed=0, batch=200):
    out = RAW / "xml"
    out.mkdir(parents=True, exist_ok=True)
    all_ids = json.loads(gzip.open(IDS).read())
    rng = np.random.default_rng(seed)
    for mon in _months(start, end):
        ids = sorted({i for v in all_ids[mon].values() for i in v})
        pick = sorted(rng.choice(ids, size=min(per_month, len(ids)), replace=False).tolist())
        f = out / f"{mon}.xml.gz"
        if f.exists():
            continue
        parts = []
        for k in range(0, len(pick), batch):
            data = urllib.parse.urlencode({"db": "pubmed", "retmode": "xml", "tool": TOOL,
                                           "id": ",".join(pick[k:k + batch])}).encode()
            parts.append(_get(EUTILS + "efetch.fcgi", data=data))
            time.sleep(0.34)
        with gzip.open(f, "wb") as g:
            g.write(b"\n".join(parts))


def mesh_trees():
    if TREES.exists():
        return json.loads(TREES.read_text())
    src = RAW / "desc2026.gz"
    if not src.exists():
        RAW.mkdir(parents=True, exist_ok=True)
        src.write_bytes(_get(MESH_URL))
    out = {}
    with gzip.open(src) as f:
        for _, el in ET.iterparse(f):
            if el.tag == "DescriptorRecord":
                out[el.findtext("DescriptorUI")] = {
                    "name": el.findtext("DescriptorName/String"),
                    "trees": [t.text for t in el.findall("TreeNumberList/TreeNumber")]}
                el.clear()
    TREES.write_text(json.dumps(out))
    return out


def _text(el):
    return " ".join("".join(el.itertext()).split()) if el is not None else ""


def _parse(blob):
    for chunk in re.split(rb"(?=<\?xml )", blob):
        if not chunk.strip():
            continue
        for art in ET.fromstring(chunk).iter("PubmedArticle"):
            mc = art.find("MedlineCitation")
            ent = art.find("PubmedData/History/PubMedPubDate[@PubStatus='entrez']")
            if ent is None:
                continue
            g = lambda t, d=0: int(ent.findtext(t) or d)
            abstract = " ".join(_text(a) for a in mc.findall("Article/Abstract/AbstractText"))
            yield {"pmid": mc.findtext("PMID"),
                   "entrez": f"{g('Year'):04d}-{g('Month'):02d}-{g('Day'):02d} {g('Hour'):02d}:{g('Minute'):02d}",
                   "title": _text(mc.find("Article/ArticleTitle")),
                   "abstract": abstract,
                   "mesh": [d.get("UI") for d in mc.findall("MeshHeadingList/MeshHeading/DescriptorName")]}


def extract_meta():
    import pandas as pd

    if META.exists():
        return pd.read_parquet(META)
    rows = []
    for f in sorted((RAW / "xml").glob("*.xml.gz")):
        rows.extend(_parse(gzip.open(f).read()))
    df = pd.DataFrame(rows).drop_duplicates("pmid")
    df["pmid_int"] = df["pmid"].astype(int)
    df = df.sort_values(["entrez", "pmid_int"]).drop(columns="pmid_int").reset_index(drop=True)
    df.to_parquet(META)
    return df


def disease_branches(mesh_uis, trees):
    out = set()
    for ui in mesh_uis:
        for t in trees.get(ui, {}).get("trees", []):
            if t.startswith("C"):
                out.add(t[:3])
    return sorted(out)


def _texts(df):
    return (df["title"] + " " + df["abstract"]).str.replace(r"\s+", " ", regex=True).str.lower().tolist()


def build(name="pubmed_dis_covid_hash", start="2018-01-01", end="2023-01-01", vocab_from="2017-01-01",
          n_features=1024, min_label_count=100, extra_labels=(COVID_UI,)):
    from sklearn.feature_extraction.text import HashingVectorizer, TfidfTransformer

    meta = extract_meta()
    trees = mesh_trees()
    pre = meta[(meta.entrez >= vocab_from) & (meta.entrez < start)]
    s = meta[(meta.entrez >= start) & (meta.entrez < end)]
    labs = [disease_branches(m, trees) + [ui for ui in extra_labels if ui in m] for m in s["mesh"]]
    counts = {}
    for ls in labs:
        for lab in ls:
            counts[lab] = counts.get(lab, 0) + 1
    names = sorted(lab for lab, c in counts.items() if c >= min_label_count and lab not in extra_labels)
    names += [ui for ui in extra_labels if ui in counts]
    col = {lab: j for j, lab in enumerate(names)}
    Y = np.zeros((len(s), len(names)), dtype=np.int8)
    for i, ls in enumerate(labs):
        for lab in ls:
            if lab in col:
                Y[i, col[lab]] = 1
    hv = HashingVectorizer(n_features=n_features, alternate_sign=False, norm=None,
                           token_pattern=TOKEN.pattern, stop_words="english", lowercase=False)
    tfidf = TfidfTransformer(sublinear_tf=True).fit(hv.transform(_texts(pre)))
    X = tfidf.transform(hv.transform(_texts(s))).astype(np.float32).toarray()
    dates = s["entrez"].str[:10].to_numpy()
    events = {d: int(np.searchsorted(dates, d)) for d in EVENTS}
    covid = np.array([COVID_UI in m for m in s["mesh"]], dtype=np.int8)
    label_names = {t: v["name"] for v in trees.values() for t in v["trees"] if t in col}
    label_names.update({ui: trees[ui]["name"] for ui in extra_labels if ui in col})
    out = RAW / f"{name}.npz"
    np.savez_compressed(
        out, X=X, Y=Y, labels=np.array(names, dtype=object),
        label_names=np.array([label_names.get(n, n) for n in names], dtype=object),
        features=np.array([f"h{j}" for j in range(n_features)], dtype=object),
        ids=s["pmid"].to_numpy(dtype=object), dates=dates.astype(object), covid=covid,
        events=np.array([events], dtype=object),
        config=np.array([dict(start=start, end=end, n_features=n_features, features="hash",
                              vocab_from=vocab_from, min_label_count=min_label_count,
                              n_pre=len(pre))], dtype=object))
    return out


def load(name="pubmed_dis_covid_hash"):
    z = np.load(TEXT / f"{name}.npz", allow_pickle=True)
    extra = {k: z[k] for k in ("features", "ids", "dates", "covid", "label_names")}
    extra["events"] = z["events"][0]
    extra["config"] = z["config"][0]
    return z["X"], z["Y"], list(z["labels"]), extra


if __name__ == "__main__":
    fetch()
    print(build())
