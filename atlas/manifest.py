"""Run manifest: everything needed to reproduce a benchmark point."""
import hashlib
import json
import os
import platform
import subprocess
import time
from importlib import metadata

from atlas.config import ROOT


def source_fingerprint() -> dict:
    def git(*a):
        try:
            return subprocess.run(["git", *a], cwd=ROOT, capture_output=True, text=True, timeout=10).stdout.strip()
        except Exception:
            return ""
    dirty = git("status", "--porcelain", "--untracked-files=no")
    h = hashlib.sha1()
    for d in ("cpp", "bindings", "atlas", "experiments", "configs"):
        for p in sorted((ROOT / d).rglob("*")):
            if p.is_file() and p.suffix in {".cpp", ".h", ".py", ".toml"}:
                h.update(p.read_bytes())
    return {"commit": git("rev-parse", "HEAD"), "dirty": bool(dirty), "source_sha1": h.hexdigest()}


def hardware() -> dict:
    def sysctl(k):
        try:
            return subprocess.run(["sysctl", "-n", k], capture_output=True, text=True).stdout.strip()
        except Exception:
            return ""
    return {"machine": platform.machine(), "os": platform.platform(), "cpu": sysctl("machdep.cpu.brand_string"),
            "cores": os.cpu_count(), "mem_bytes": sysctl("hw.memsize"), "python": platform.python_version()}


def versions() -> dict:
    out = {}
    for pkg in ("numpy", "faiss-cpu", "torch", "sentence-transformers", "transformers", "tantivy", "scikit-learn", "fastapi"):
        try:
            out[pkg] = metadata.version(pkg)
        except metadata.PackageNotFoundError:
            pass
    import atlas
    out["atlas_simd"] = atlas.simd_backend()
    return out


def build_flags() -> dict:
    cache = ROOT / "build" / "CMakeCache.txt"
    flags = {}
    if cache.exists():
        for line in cache.read_text().splitlines():
            for k in ("CMAKE_BUILD_TYPE", "CMAKE_CXX_COMPILER:", "CMAKE_CXX_FLAGS_RELEASE", "ATLAS_AVX2", "ATLAS_SANITIZE"):
                if line.startswith(k):
                    flags[line.split(":")[0]] = line.split("=", 1)[1]
    return flags


def manifest(**extra) -> dict:
    return {"timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"), "source": source_fingerprint(), "hardware": hardware(),
            "versions": versions(), "build": build_flags(), **extra}


def write(path, **extra):
    path.parent.mkdir(parents=True, exist_ok=True)
    m = manifest(**extra)
    path.write_text(json.dumps(m, indent=2))
    return m
