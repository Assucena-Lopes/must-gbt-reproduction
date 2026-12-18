from __future__ import annotations

import os
import re
import resource
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
CP = f"{ROOT / 'external' / 'moa-release-2024.07.0' / 'lib'}/*:{ROOT / 'build' / 'classes'}"

LEARNERS = {"MOA-MLSAMPkNN": "multilabel.MLSAMPkNN", "MOA-ARkNN": "multilabel.ARkNN"}
BR_ENSEMBLE = re.compile(r"MOA-(BR-ARF|BR-SRP|BR-LevBag)-(.+)")
SIZEOF_AGENT = "external/moa-release-2024.07.0/lib/sizeofag-1.1.0.jar"
BR_JVM = ("-javaagent:" + SIZEOF_AGENT, "--add-opens", "java.base/java.util=ALL-UNNAMED", "--add-opens",
          "java.base/java.lang=ALL-UNNAMED")


class JavaOutOfMemory(RuntimeError):
    pass


class JavaTimeout(RuntimeError):
    pass


class JavaWallBackstop(RuntimeError):
    pass


def write_meka_arff(X, Y, path: Path):
    n_labels = Y.shape[1]
    with open(path, "w") as f:
        f.write(f"@relation 'stream: -C {n_labels}'\n")
        for j in range(n_labels):
            f.write(f"@attribute y{j} {{0,1}}\n")
        for k in range(X.shape[1]):
            f.write(f"@attribute x{k} numeric\n")
        f.write("@data\n")
        for x, y in zip(X, Y):
            f.write(",".join(str(int(v)) for v in y) + "," + ",".join(f"{v:.6g}" for v in x) + "\n")


def spec_for(name: str, seed: int) -> str:
    m = re.fullmatch(r"MOA-BR-SGBT-s(\d+)-L([\d.]+)-M(\d+)", name)
    if m:
        s, lr, rep = m.groups()
        return (f"multitarget.BasicMultiLabelLearner -l (meta.StreamingGradientBoostedTrees -s {s} -L {lr} -M {rep} "
                f"-r {seed})")
    parts = name.split("-")
    base = "-".join(parts[:2])
    opts = " ".join(f"-{t[0]} {t[1:]}" for t in parts[2:])
    return (LEARNERS[base] + " " + opts).strip()


def br_spec(name: str, n_labels: int, n_features: int, seed: int) -> str:
    from .models import _tree_cap

    fam, rest = BR_ENSEMBLE.fullmatch(name).groups()
    tok = {t[0]: t[1:] for t in rest.split("-")}
    cap = int(round(_tree_cap(n_labels, 10) * 2 ** 20))
    if fam == "BR-ARF":
        k = max(1, min(n_features, int(float(tok["f"]) * n_features)))
        base = (f"meta.AdaptiveRandomForest -s 10 -a {tok['l']} -o 0 -m {k} -j 1 "
                f"-l (ARFHoeffdingTree -g {tok['g']} -c 0.01 -t 0.05 -m {cap} -e 1000)")
    elif fam == "BR-SRP":
        base = (f"meta.StreamingRandomPatches -s 10 -a {tok['l']} -o 3 -m {int(round(float(tok['s']) * 100))} "
                f"-l (trees.HoeffdingTree -g {tok['g']} -c 0.01 -t 0.05 -m {cap} -e 1000)")
    else:
        base = (f"meta.LeveragingBag -s 10 -w {tok['w']} -a {tok['d']} "
                f"-l (trees.HoeffdingTree -g {tok['g']} -c 1.0E-7 -t 0.05 -m {cap} -e 1000)")
    return f"multitarget.BasicMultiLabelLearner -r {seed} -l ({base})"


def gc_heap(log: str) -> dict:
    ev = re.findall(r"(\d+)M->(\d+)M\((\d+)M\)", log)
    if not ev:
        return {"heap_used_peak_mb": None, "heap_committed_max_mb": None, "n_gc": 0}
    return {"heap_used_peak_mb": max(int(b) for b, _, _ in ev), "heap_committed_max_mb": max(int(c) for _, _, c in ev),
            "n_gc": len(ev), "n_full_gc": sum(1 for line in log.splitlines() if "Pause Full" in line)}


def _cpu_s(pid: int) -> float:
    out = subprocess.run(["ps", "-o", "time=", "-p", str(pid)], capture_output=True, text=True).stdout.strip()
    if not out:
        return 0.0
    days, _, rest = out.rpartition("-")
    secs = 0.0
    for part in rest.split(":"):
        secs = secs * 60 + float(part)
    return secs + (int(days) * 86400 if days else 0)


def run_java(cmd, cwd, cpu_limit_s=None, timeout_s=None, poll_s=5.0):
    with tempfile.TemporaryFile(mode="w+") as err:
        proc = subprocess.Popen(cmd, cwd=cwd, stdout=subprocess.DEVNULL, stderr=err, text=True)
        t0, reason = time.perf_counter(), None
        while True:
            try:
                proc.wait(timeout=poll_s)
                break
            except subprocess.TimeoutExpired:
                pass
            if cpu_limit_s and _cpu_s(proc.pid) > cpu_limit_s:
                reason = "cpu"
            elif timeout_s and time.perf_counter() - t0 > timeout_s:
                reason = "wall"
            if reason:
                proc.kill()
                proc.wait()
                break
        err.seek(0)
        return proc.returncode, err.read(), reason


def run(name: str, X, Y, seed: int, heap_mb: int = 3000, timeout_s=None, cpu_limit_s=None, info=None):
    tmp = ROOT / "data" / "tmp"
    tmp.mkdir(parents=True, exist_ok=True)
    tag = f"{name}_{os.getpid()}_{time.time_ns()}"
    arff, out = tmp / f"{tag}.arff", tmp / f"{tag}.csv"
    write_meka_arff(X, Y, arff)
    if BR_ENSEMBLE.fullmatch(name):
        spec = br_spec(name, Y.shape[1], X.shape[1], seed)
        glog = tmp / f"{tag}.gc.log"
        jvm, runner = (*BR_JVM, f"-Xlog:gc:file={glog.relative_to(ROOT)}"), "MOABRRawRunner"
    else:
        spec, glog, jvm, runner = spec_for(name, seed), None, (), "MOAMultiLabelRunner"
    if info is not None:
        info["spec"] = spec
    before = resource.getrusage(resource.RUSAGE_CHILDREN)
    t0 = time.perf_counter()
    rc, stderr, reason = run_java(
        ["java", f"-Xmx{heap_mb}m", *jvm, "-Djava.awt.headless=true", "-cp", CP, f"bridge.{runner}",
         spec, str(arff.relative_to(ROOT)), str(Y.shape[1]), str(out.relative_to(ROOT))],
        ROOT, cpu_limit_s=cpu_limit_s, timeout_s=timeout_s)
    wall = time.perf_counter() - t0
    after = resource.getrusage(resource.RUSAGE_CHILDREN)
    arff.unlink(missing_ok=True)
    if glog is not None:
        if info is not None:
            info.update(gc_heap(glog.read_text() if glog.exists() else ""))
        glog.unlink(missing_ok=True)
    if reason or rc != 0:
        done = sum(1 for _ in open(out)) if out.exists() else 0
        at = f" (about {done} of {len(Y)} instances processed)"
        out.unlink(missing_ok=True)
        if reason == "cpu":
            raise JavaTimeout(f"above {cpu_limit_s / 3600:.0f} h of CPU{at}")
        if reason == "wall":
            if cpu_limit_s:
                raise JavaWallBackstop(f"above {timeout_s / 3600:.0f} h of wall clock{at}")
            raise JavaTimeout(f"above {timeout_s / 3600:.0f} h{at}")
        if "OutOfMemoryError" in stderr:
            raise JavaOutOfMemory(f"JVM heap above {heap_mb} MB{at}")
        raise RuntimeError(stderr[-2000:])
    S = np.loadtxt(out, delimiter=",", ndmin=2).astype(np.float32)
    out.unlink(missing_ok=True)
    cpu = (after.ru_utime + after.ru_stime) - (before.ru_utime + before.ru_stime)
    peak_mb = after.ru_maxrss / (2 ** 20 if sys.platform == "darwin" else 2 ** 10)
    return S, wall, cpu, peak_mb
