"""Live hardware probe (stdlib only, no network). Never state hardware from memory: run this.

Usage:   python probe.py         prints a one-line summary, notes and the full JSON
Library: probe.probe() -> dict   (start.py writes it to novibes/00-start/hardware.json)
"""
from __future__ import annotations

import ctypes
import hashlib
import json
import os
import platform
import shutil
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import receipt as R  # noqa: E402


def _num(text: str) -> float | None:
    try:
        return float(text)
    except ValueError:
        return None


def _ram_gb() -> tuple[float | None, float | None]:
    """(total, available) RAM in GB; None where the OS won't say."""
    try:
        system = platform.system()
        if system == "Windows":
            class _Mem(ctypes.Structure):
                _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong)] + [
                    (n, ctypes.c_ulonglong) for n in ("total", "avail", "tpf", "apf", "tv", "av", "aev")]
            m = _Mem()
            m.dwLength = ctypes.sizeof(_Mem)
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m)):
                return m.total / 2**30, m.avail / 2**30
        elif system == "Linux":
            with open("/proc/meminfo") as f:
                info = {k: int(v.split()[0]) for k, v in (line.split(":", 1) for line in f)}
            return info["MemTotal"] / 2**20, info.get("MemAvailable", 0) / 2**20 or None
        elif system == "Darwin":
            out = subprocess.run(["sysctl", "-n", "hw.memsize"], capture_output=True, text=True, timeout=10)
            return int(out.stdout) / 2**30, None
    except Exception:  # a probe must never crash the stage: unknown is reported as None
        pass
    return None, None


def _nvidia() -> list[dict]:
    exe = shutil.which("nvidia-smi")
    if not exe:
        return []
    for fields in ("name,memory.total,memory.free,compute_cap", "name,memory.total,memory.free"):
        try:  # old drivers reject compute_cap, so retry without it
            out = subprocess.run([exe, f"--query-gpu={fields}", "--format=csv,noheader,nounits"],
                                 capture_output=True, text=True, timeout=30)
        except (OSError, subprocess.TimeoutExpired):
            return []
        if out.returncode == 0:
            break
    else:
        return []
    gpus = []
    for line in out.stdout.strip().splitlines():
        parts = [p.strip() for p in line.split(",")]
        cc = _num(parts[3]) if len(parts) > 3 else None
        total, free = _num(parts[1]), _num(parts[2])
        gpus.append({
            "name": parts[0],
            "vram_total_gb": None if total is None else round(total / 1024, 1),
            "vram_free_gb": None if free is None else round(free / 1024, 1),
            "compute_capability": cc,
            # bf16 and FlashAttention-2 need Ampere (SM80) or newer; a free T4 is SM75.
            "bf16": None if cc is None else cc >= 8.0,
            "flash_attn2": None if cc is None else cc >= 8.0,
        })
    return gpus


def _notes(hw: dict) -> list[str]:
    if hw["accelerator"] == "cpu":
        return ["No NVIDIA GPU or Apple Silicon. The tabular track runs fine on CPU; for LLM "
                "fine-tuning use a free Colab/Kaggle T4 or cloud credits, not this machine."]
    notes = [f"{g['name']} (SM{round(g['compute_capability'] * 10)}) has no bf16 or FlashAttention-2: "
             "train in fp16 with sdpa attention." for g in hw["gpus"] if g["bf16"] is False]
    if hw["accelerator"] == "mps":
        notes.append("Apple Silicon: fine-tune with mlx-lm; CUDA-only engines will not run here.")
    return notes


def probe() -> dict:
    total, avail = _ram_gb()
    gpus = _nvidia()
    apple = platform.system() == "Darwin" and platform.machine() == "arm64"
    hosted = ("colab" if {"COLAB_RELEASE_TAG", "COLAB_GPU"} & set(os.environ)
              else "kaggle" if "KAGGLE_KERNEL_RUN_TYPE" in os.environ else None)
    hw = {
        "probed_utc": R.now(),
        # hashed, because workspaces get committed to git
        "machine": hashlib.sha256(platform.node().encode()).hexdigest()[:12],
        "os": f"{platform.system()} {platform.release()}",
        "arch": platform.machine(),
        "python": platform.python_version(),
        "cpu_count": os.cpu_count(),
        "ram_total_gb": None if total is None else round(total, 1),
        "ram_free_gb": None if avail is None else round(avail, 1),
        "disk_free_gb": round(shutil.disk_usage(Path.cwd()).free / 2**30, 1),
        "accelerator": "cuda" if gpus else ("mps" if apple else "cpu"),
        "gpus": gpus,
        "hosted": hosted,
    }
    hw["notes"] = _notes(hw)
    return hw


def summary(hw: dict) -> str:
    ram = f"RAM {hw['ram_total_gb']} GB" + (f" ({hw['ram_free_gb']} free)" if hw["ram_free_gb"] else "")
    gpu = "; ".join(f"{g['name']} {g['vram_free_gb']}/{g['vram_total_gb']} GB free"
                    for g in hw["gpus"]) or "no NVIDIA GPU"
    return f"{hw['accelerator']} | {hw['cpu_count']} cores | {ram} | {gpu} | disk {hw['disk_free_gb']} GB free"


if __name__ == "__main__":
    hw = probe()
    print(summary(hw))
    for note in hw["notes"]:
        print("note:", note)
    print(json.dumps(hw, indent=1))
