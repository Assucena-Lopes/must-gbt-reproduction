from __future__ import annotations

import re
import subprocess
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
MOA = ROOT / "external" / "moa-release-2024.07.0"
OUT = ROOT / "data" / "moa"

L, Z, U, D = 10, 2.0, 0.25, 20


def _rbf(seed, d=D):
    return f"(generators.RandomRBFGenerator -r {seed} -i {seed} -c 2 -a {d} -n 50)"


def _meta(binary, meta_seed=1, z=Z, u=U, r=0.0, n_labels=L):
    return (f"(generators.multilabel.MetaMultilabelGenerator -s {binary} -m {meta_seed} "
            f"-c {n_labels} -z {z} -u {u} -r {r})")


def _drift(a, b, pos, width=1, seed=1):
    return f"(ConceptDriftStream -s {a} -d {b} -p {pos} -w {width} -r {seed})"


def _scenarios(o: int = 0):
    a, b = 1 + o, 2 + o
    return {
        "moa_rbf_abrupt": (20000, _drift(_meta(_rbf(a), a), _meta(_rbf(b), b), 10000), [10000]),
        "moa_rbf_gradual": (20000, _drift(_meta(_rbf(a), a), _meta(_rbf(b), b), 10000, 2000), [10000]),
        "moa_rbf_dependency": (20000, _drift(_meta(_rbf(a), a), _meta(_rbf(a), a, r=0.5), 10000), [10000]),
        "moa_rbf_cardinality": (20000, _drift(_meta(_rbf(a), a), _meta(_rbf(a), a, z=4.0), 10000), [10000]),
        "moa_rbf_recurring": (21000, _drift(_drift(_meta(_rbf(a), a), _meta(_rbf(b), b), 7000),
                                             _meta(_rbf(a), a), 14000), [7000, 14000]),
    }


TUNE_L, TUNE_Z, TUNE_D = 8, 1.6, 30


def _tune_scenarios(o: int = 0):
    a, b = 1 + o, 2 + o

    def m(sd):
        return _meta(_rbf(sd, TUNE_D), sd, z=TUNE_Z, n_labels=TUNE_L)

    return {
        "moa_tune_stationary": (20000, m(a), []),
        "moa_tune_abrupt": (20000, _drift(m(a), m(b), 10000), [10000]),
        "moa_tune_gradual": (20000, _drift(m(a), m(b), 10000, 2000), [10000]),
    }


PART_L, PART_BLOCK, PART_D = 20, 5, 10
TUNE_PART_L, TUNE_PART_BLOCK, TUNE_PART_D = 12, 4, 12
SCALE_SEED, SCALE_BLOCKS = 5001, (2, 5, 10, 20, 40)
FIXED_FROM_L = 100


def _part_scenarios(o: int = 0):
    def block(seed, meta_seed=None):
        return _meta(_rbf(seed, PART_D), seed if meta_seed is None else meta_seed, z=1.0, n_labels=PART_BLOCK)

    n_blocks = PART_L // PART_BLOCK
    seeds = [101 + 10 * i + o for i in range(n_blocks)]

    def blocks(kq, drifting):
        nd = kq // PART_BLOCK
        return [drifting(sd) if i >= n_blocks - nd else block(sd) for i, sd in enumerate(seeds)]

    out = {}
    for kq in (5, 10, 15):
        out[f"moa_part_abrupt_q{kq}"] = (20000, kq, blocks(kq, lambda sd: _drift(block(sd), block(sd + 5), 10000)),
                                         [10000])
        out[f"moa_part_gradual_q{kq}"] = (20000, kq,
                                          blocks(kq, lambda sd: _drift(block(sd), block(sd + 5), 10000, 2000)),
                                          [10000])
    out["moa_part_recurring_q10"] = (21000, 10, blocks(10, lambda sd: _drift(
        _drift(block(sd), block(sd + 5), 7000), block(sd), 14000)), [7000, 14000])
    out["moa_part_meta_q10"] = (20000, 10, blocks(10, lambda sd: _drift(block(sd), block(sd, meta_seed=sd + 5), 10000)),
                                [10000])
    out["moa_part_stationary"] = (20000, 10, blocks(0, None), [])

    def tblock(sd):
        return _meta(_rbf(sd, TUNE_PART_D), sd, z=0.8, n_labels=TUNE_PART_BLOCK)

    tseeds = [201 + 10 * i + o for i in range(TUNE_PART_L // TUNE_PART_BLOCK)]
    out["moa_part_tune_abrupt"] = (20000, TUNE_PART_BLOCK, [tblock(sd) for sd in tseeds[:-1]]
                                   + [_drift(tblock(tseeds[-1]), tblock(tseeds[-1] + 5), 10000)], [10000])
    for nb in SCALE_BLOCKS:
        out[f"moa_part_esc_L{PART_BLOCK * nb}"] = (20000, 0, [block(SCALE_SEED + 10 * i + o) for i in range(nb)], [])

    def multi(sd):
        return _drift(_drift(_drift(block(sd), block(sd + 5), 10000), block(sd + 7), 20000), block(sd + 9), 30000)

    out["moa_part_multi4_q10"] = (40000, 10, blocks(10, multi), [10000, 20000, 30000])
    return out


SCALE_L = (10, 25, 50, 100, 200)


def _scale_scenarios(o: int = 0):
    return {f"moa_escala_L{n}": (20000, _meta(_rbf(1001 + o), 1001 + o, z=0.2 * n, n_labels=n), []) for n in SCALE_L}


def _multi_scenarios(o: int = 0):
    a, b, c, d = 1 + o, 2 + o, 3 + o, 4 + o

    def m(sd):
        return _meta(_rbf(sd), sd)

    return {"moa_rbf_multi4": (40000, _drift(_drift(_drift(m(a), m(b), 10000), m(c), 20000), m(d), 30000),
                               [10000, 20000, 30000])}


def _spec(name: str, seed: int):
    o = 10 * (seed - 1)
    return {**_scenarios(o), **_tune_scenarios(o), **_scale_scenarios(o), **_multi_scenarios(o)}[name]


def _write(spec: str, n: int, path: Path) -> Path:
    OUT.mkdir(parents=True, exist_ok=True)
    if path.exists():
        return path
    task = f"WriteStreamToARFFFile -s {spec} -f {path.relative_to(ROOT)} -m {n}"
    subprocess.run(["java", "-Djava.awt.headless=true", "-cp", str(MOA / "lib" / "*"), "moa.DoTask", task],
                   check=True, capture_output=True, cwd=ROOT)
    if not path.exists():
        raise RuntimeError(f"MOA did not write {path}")
    return path


def _path(name: str, seed: int, suffix: str = "") -> Path:
    return OUT / (f"{name}{suffix}.arff" if seed == 1 else f"{name}{suffix}_s{seed}.arff")


def _read_arff(path: Path):
    n_labels, rows = None, []
    in_data = False
    with open(path) as f:
        for line in f:
            line = line.strip()
            if not in_data:
                if line.lower().startswith("@relation"):
                    n_labels = int(re.search(r"-C\s+(-?\d+)", line).group(1))
                elif line.lower().startswith("@data"):
                    in_data = True
                continue
            if line:
                rows.append([float(v) for v in line.rstrip(",").split(",")])
    M = np.asarray(rows, dtype=np.float32)
    return M[:, n_labels:], M[:, :n_labels].astype(np.int8)


def _part_spec(name: str, seed: int):
    return _part_scenarios(10 * (seed - 1))[name]


def drift_info(name: str, seed: int = 1):
    if name.startswith("moa_part_"):
        _, kq, _, pos = _part_spec(name, seed)
        total = TUNE_PART_L if "_tune_" in name else PART_L
        return [{"position": p, "labels": list(range(total - kq, total))} for p in pos]
    _, _, pos = _spec(name, seed)
    return [{"position": p, "labels": list(range(L))} for p in pos]


def load(name: str, seed: int = 1):
    noise = re.fullmatch(r"moa_ruido_d(\d+)", name)
    if noise:
        X, Y, pos = load(f"moa_part_esc_L{PART_BLOCK * int(noise.group(1)) // PART_D}", seed)
        return X, Y[:, :2 * PART_BLOCK], pos
    fixed = re.fullmatch(r"moa_fixo_L(\d+)", name)
    if fixed:
        X, Y, pos = load(f"moa_part_esc_L{FIXED_FROM_L}", seed)
        return X, Y[:, :int(fixed.group(1))], pos
    if name.startswith("moa_part_"):
        n, _, specs, pos = _part_spec(name, seed)
        parts = [_read_arff(_write(sp, n, _path(name, seed, f"__b{i}"))) for i, sp in enumerate(specs)]
        return np.hstack([x for x, _ in parts]), np.hstack([y for _, y in parts]), pos
    n, spec, pos = _spec(name, seed)
    X, Y = _read_arff(_write(spec, n, _path(name, seed)))
    return X, Y, pos
