"""ft-plan: picks every fine-tune setting for the GPU that will train, sizes its memory and writes plan.json.

Usage: python plan.py --gpu t4                   dry run: the settings, the memory estimate and the gates
       python plan.py --gpu t4 --apply           also write novibes/06L-ft-plan/plan.json and the receipt
       python plan.py --gpu t4 --apply --colab   also write novibes-colab.zip and novibes-colab.ipynb next to
                                                 the workspace (the project, its data and the novibes skills;
                                                 never the workspace key)
Options: --ws DIR           workspace folder (default: novibes)
         --gpu NAME         the GPU that will train: t4 (free Colab or Kaggle), l4, a100-40, a100-80
         --hardware FILE    or a hardware.json written by novibes-start's probe.py on the machine that will train
         --set KEY=VALUE    change one setting (repeat): method (lora, qlora), dtype (float16, bfloat16), epochs,
                            lr, lora_r, effective_batch, eval_every, eval_rows, seed, max_minutes, max_usd,
                            usd_per_hour, hang_minutes
Reads 05L-sft-data/render.json (the model's size and max_length) and its render rows (counts and lengths).
Every setting the trainer uses is in plan.json, with no library default left: the trainer refuses a plan with
a missing key, and refuses to start when the live GPU has less free memory or an older architecture than here.
Exit: 0 ok | 1 a gate failed | 2 usage | 3 an upstream receipt is missing or stale
"""
from __future__ import annotations

import argparse
import json
import math
import shutil
import sys
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import receipt as R  # noqa: E402
import vault as V  # noqa: E402

STAGE, UPSTREAM = "06L-ft-plan", "05L-sft-data"
HEADROOM = 0.85  # plan to use at most this share of the free memory: fragmentation and spikes need the rest
GPUS = {  # nvidia-smi's total and fresh-session free GiB, and compute capability. The trainer checks them live.
    "t4": ("Tesla T4", 15.0, 14.7, 7.5), "l4": ("NVIDIA L4", 22.5, 22.2, 8.9),
    "a100-40": ("NVIDIA A100-SXM4-40GB", 40.0, 39.5, 8.0), "a100-80": ("NVIDIA A100-SXM4-80GB", 80.0, 79.3, 8.0)}
SETTABLE = {  # key: (type, check, what is allowed)
    "method": (str, lambda v: v in ("lora", "qlora"), "lora or qlora"),
    "dtype": (str, lambda v: v in ("float16", "bfloat16"), "float16 or bfloat16"),
    "epochs": (int, lambda v: 1 <= v <= 20, "1 to 20"),
    "lr": (float, lambda v: 1e-6 <= v <= 1e-3, "1e-6 to 1e-3"),
    "lora_r": (int, lambda v: v in (4, 8, 16, 32, 64, 128), "4, 8, 16, 32, 64 or 128"),
    "effective_batch": (int, lambda v: 1 <= v <= 256, "1 to 256"),
    "eval_every": (int, lambda v: v >= 1, "1 or more"),
    "seed": (int, lambda v: v >= 0, "0 or more"),
    "eval_rows": (int, lambda v: v >= 1, "1 or more"),
    "hang_minutes": (float, lambda v: 0.05 <= v <= 60, "0.05 to 60"),
    "max_minutes": (float, lambda v: v >= 0, "0 or more (0 fails the budget gate)"),
    "max_usd": (float, lambda v: v >= 0, "0 or more"),
    "usd_per_hour": (float, lambda v: v >= 0, "0 or more"),
}
MIN_STEPS, MIN_EVALS = 20, 3
SKIP = {".git", ".venv", "venv", "__pycache__", "node_modules", ".ipynb_checkpoints"}


def parse_sets(pairs) -> dict:
    out = {}
    for p in pairs:
        key, _, raw = p.partition("=")
        if key not in SETTABLE:
            R.die(f"--set {p!r}: unknown setting; one of {', '.join(SETTABLE)}", R.USAGE)
        kind, ok, allowed = SETTABLE[key]
        try:
            value = kind(raw)
        except ValueError:
            value = None
        if value is None or not ok(value):
            R.die(f"--set {p!r}: {key} must be {allowed}", R.USAGE)
        out[key] = value
    return out


def model_size(m: dict) -> dict:
    """Parameter counts from the config.json fields render.py records. ValueError when they are not enough."""
    if m.get("num_local_experts") or m.get("num_experts"):
        raise ValueError("mixture-of-experts models are not sized by this version")
    need = ("hidden_size", "num_hidden_layers", "intermediate_size", "vocab_size", "num_attention_heads")
    if any(not isinstance(m.get(k), int) or m[k] <= 0 for k in need):
        raise ValueError(f"render.json's model block lacks {', '.join(k for k in need if not m.get(k))}")
    h, layers, inter, vocab, heads = (m[k] for k in need)
    kv, hd = m.get("num_key_value_heads") or heads, m.get("head_dim") or h // heads
    q, k = heads * hd, kv * hd
    return {"body": layers * (2 * h * q + 2 * h * k + 3 * h * inter),  # q, o, k, v and a gated MLP per layer
            "embed": vocab * h * (1 if m.get("tie_word_embeddings") else 2),
            "lora_per_r": layers * ((h + q) * 2 + (h + k) * 2 + (h + inter) * 3),
            "hidden": h, "layers": layers, "inter": inter, "vocab": vocab}


def vram(size: dict, method: str, batch: int, seq: int, r: int) -> tuple[float, dict]:
    """(GiB, parts) for a step at full length. Gradient checkpointing on; logits upcast to float32 for the loss.
    shortcut: a rule of thumb within ~20%; ft-run's smoke test measures the real peak on the longest rows."""
    gib, tokens = 2 ** 30, batch * seq
    parts = {
        "cuda_context": 0.6 * gib,
        "weights": size["body"] * (0.55 if method == "qlora" else 2) + size["embed"] * 2,  # embeddings stay 16-bit
        "adapter_and_optimizer": size["lora_per_r"] * r * 16,  # fp32 weight, grad and two Adam moments
        "activations": tokens * size["hidden"] * 2 * size["layers"] + tokens * (8 * size["hidden"] + 3 * size["inter"]) * 2,
        "logits": tokens * size["vocab"] * 10,  # 16-bit logits, their float32 copy and its gradient
    }
    total = sum(parts.values()) * 1.15  # allocator fragmentation
    return round(total / gib, 2), {k: round(v / gib, 2) for k, v in parts.items()}


def gpu_of(args) -> dict:
    if args.hardware:
        try:
            hw = json.loads(Path(args.hardware).read_text(encoding="utf-8"))
            g = hw["gpus"][0] if hw.get("gpus") else {}
        except (OSError, ValueError, KeyError, TypeError) as e:
            R.die(f"--hardware {args.hardware}: not a probe.py hardware.json ({e})", R.USAGE)
        return {"name": g.get("name"), "total_gb": g.get("vram_total_gb"), "free_gb": g.get("vram_free_gb"),
                "compute_capability": g.get("compute_capability"), "accelerator": hw.get("accelerator"),
                "source": f"probe {hw.get('probed_utc', '?')}" + (f" ({len(hw['gpus'])} GPUs; plans for the first)"
                                                                  if len(hw.get("gpus") or []) > 1 else "")}
    if args.gpu not in GPUS:
        R.die(f"--gpu {args.gpu!r}: one of {', '.join(GPUS)}, or --hardware with a probe of your own machine", R.USAGE)
    name, total, free, cc = GPUS[args.gpu]
    return {"name": name, "total_gb": total, "free_gb": free, "compute_capability": cc, "accelerator": "cuda",
            "source": f"profile {args.gpu}"}


def render_stats(sft: Path) -> dict:
    """Row counts and trained-token lengths from the render rows (streamed: they are big)."""
    rows, trained = {}, []
    for s in ("train", "valid"):
        rows[s] = 0
        path = sft / "render" / f"{s}.jsonl"
        with open(path, encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                rows[s] += 1
                if s == "train":
                    trained.append(sum(v != -100 for v in json.loads(line)["labels"]))
    trained.sort()
    return {"rows": rows, "answer_p99": trained[min(len(trained) - 1, int(0.99 * len(trained)))] if trained else 0}


def make_plan(head: dict, size: dict, gpu: dict, stats: dict, sets: dict) -> dict:
    seq, limit = head["max_length"], gpu["free_gb"] * HEADROOM if gpu["free_gb"] else 0
    r = sets.get("lora_r", 16)
    fits = lambda m, b: vram(size, m, b, seq, r)[0] <= limit  # noqa: E731
    method = sets.get("method") or ("lora" if fits("lora", 1) else "qlora")
    eff = sets.get("effective_batch", 16)
    batch = next((b for b in (8, 4, 2, 1) if b <= eff and fits(method, b)), 1)
    estimate, parts = vram(size, method, batch, seq, r)
    rows = stats["rows"]["train"]
    epochs = sets.get("epochs", 3 if rows < 2000 else 2 if rows < 20000 else 1)
    accum = max(1, round(eff / batch))
    steps = math.ceil(rows * epochs / (batch * accum))
    cc = gpu["compute_capability"] or 0
    return {
        "model": head["tokenizer"], "tokenizer_sha256": head.get("tokenizer_sha256"), "gpu": gpu,
        "method": method, "dtype": sets.get("dtype", "bfloat16" if cc >= 8.0 else "float16"), "attention": "sdpa",
        "max_length": seq, "batch_size": batch, "grad_accum": accum, "effective_batch": batch * accum,
        "epochs": epochs, "steps": steps, "lr": sets.get("lr", 2e-4), "warmup_steps": max(1, round(0.03 * steps)),
        "schedule": "cosine", "weight_decay": 0.0, "max_grad_norm": 1.0,
        "lora": {"r": r, "alpha": r, "dropout": 0.0, "targets": "all-linear"},
        "eval_every": sets.get("eval_every", max(1, steps // 10)), "seed": sets.get("seed", 0),
        "eval_rows": min(stats["rows"]["valid"], sets.get("eval_rows", 200)),
        "max_new_tokens": min(seq, stats["answer_p99"] + 32),
        "caps": {"max_minutes": sets.get("max_minutes", 120.0), "max_usd": sets.get("max_usd", 0.0),
                 "usd_per_hour": sets.get("usd_per_hour", 0.0)},
        "smoke": {"steps": 30, "lr": min(1e-3, sets.get("lr", 2e-4) * 5)},
        "watch": {"spike": 3.0, "window": 20, "warmup": 10, "hang_minutes": sets.get("hang_minutes", 10.0)},
        "vram": {"estimate_gb": estimate, "limit_gb": round(limit, 2), "parts": parts},
        "rows": stats["rows"], "set": sets,
    }


def gates(plan: dict) -> list[dict]:
    gpu, v, caps = plan["gpu"], plan["vram"], plan["caps"]
    cc, name = gpu["compute_capability"], gpu["name"] or "no GPU"
    on_gpu = gpu["accelerator"] == "cuda" and bool(gpu["free_gb"]) and cc is not None
    evals = plan["steps"] // plan["eval_every"]
    return [
        R.gate("trains_on_a_gpu", on_gpu,
               f"{name}, {gpu['free_gb']} GiB free, SM{round(cc * 10)} ({gpu['source']})" if on_gpu else
               "Apple Silicon: mlx-lm training comes in a later version; plan for a Colab or Kaggle T4 (--gpu t4)"
               if gpu["accelerator"] == "mps" else
               f"no NVIDIA GPU with known memory and compute capability ({gpu['source']}): plan for the GPU that "
               "will train, --gpu t4 for free Colab, or --hardware with probe.py's output from that machine"),
        R.gate("fits_in_vram", on_gpu and v["estimate_gb"] <= v["limit_gb"],
               f"{plan['method']} at batch {plan['batch_size']} x {plan['max_length']} tokens needs about "
               f"{v['estimate_gb']} GiB, over {HEADROOM:.0%} of {gpu['free_gb']} GiB free: use qlora, re-render with "
               "a smaller --max-length, a smaller model or a bigger GPU" if on_gpu and v["estimate_gb"] > v["limit_gb"]
               else f"about {v['estimate_gb']} GiB of {v['limit_gb']} ({HEADROOM:.0%} of free): "
                    + ", ".join(f"{k} {g}" for k, g in v["parts"].items()) if on_gpu else "skipped: no GPU to fit"),
        R.gate("dtype_matches_gpu", plan["dtype"] == "float16" or (cc or 0) >= 8.0,
               f"bfloat16 needs SM80 or newer and {name} is SM{round((cc or 0) * 10)}: train in float16"
               if plan["dtype"] == "bfloat16" and (cc or 0) < 8.0 else
               f"{plan['dtype']}, {plan['attention']} attention (FlashAttention-2 is not used: it needs SM80 and a "
               "matching build)"),
        R.gate("budget_capped", caps["max_minutes"] > 0 and (not caps["usd_per_hour"] or caps["max_usd"] > 0),
               "max_minutes is 0: give the run a wall-clock cap" if caps["max_minutes"] <= 0 else
               f"usd_per_hour {caps['usd_per_hour']} with max_usd 0: set the most you will spend"
               if caps["usd_per_hour"] and caps["max_usd"] <= 0 else
               f"stops at {caps['max_minutes']:g} min" + (f" or ${caps['max_usd']:g}, whichever comes first "
                                                          f"(${caps['usd_per_hour']:g}/h)" if caps["usd_per_hour"] else
                                                          " (free GPU)")),
        R.gate("enough_steps", plan["steps"] >= MIN_STEPS and evals >= MIN_EVALS,
               f"{plan['steps']} optimizer steps ({plan['rows']['train']} rows x {plan['epochs']} epochs / batch "
               f"{plan['effective_batch']}) and {evals} evals: a run this short shows nothing; lower effective_batch, "
               f"raise epochs or eval more often (need {MIN_STEPS} steps and {MIN_EVALS} evals)"
               if plan["steps"] < MIN_STEPS or evals < MIN_EVALS else
               f"{plan['steps']} steps ({plan['epochs']} epochs, batch {plan['batch_size']} x {plan['grad_accum']} "
               f"accumulated), valid loss every {plan['eval_every']} steps"),
    ]


def pack(ws: Path, out: Path) -> int:
    """Zip the project folder and the novibes skills for a hosted GPU. The workspace key stays on this machine."""
    root, skills = ws.resolve().parent, Path(__file__).resolve().parents[2]
    keys = V.key_dir().resolve()
    n = 0
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
        for base, prefix in ((root, ""), (skills, "skills/")):
            for p in sorted(base.rglob("*")):
                rel = p.relative_to(base)
                if (p.is_dir() or SKIP & set(rel.parts) or p.resolve() == out.resolve()
                        or p.name.startswith("novibes-colab") or keys in p.resolve().parents or p.resolve() == keys
                        or (prefix and not rel.parts[0].startswith(R.NAME + "-"))):
                    continue
                z.write(p, prefix + rel.as_posix())
                n += 1
    return n


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--ws", default=R.NAME, help="workspace folder (default: %(default)s)")
    where = ap.add_mutually_exclusive_group(required=True)
    where.add_argument("--gpu", help=f"the GPU that will train: {', '.join(GPUS)}")
    where.add_argument("--hardware", help="hardware.json from probe.py on the machine that will train")
    ap.add_argument("--set", action="append", default=[], metavar="KEY=VALUE", help="change one setting")
    ap.add_argument("--apply", action="store_true", help="write plan.json and the receipt")
    ap.add_argument("--colab", action="store_true", help="with --apply: also write novibes-colab.zip and .ipynb")
    args = ap.parse_args()
    sets = parse_sets(args.set)

    ws = Path(args.ws)
    R.require(ws, UPSTREAM)
    sft = ws / UPSTREAM
    head = json.loads((sft / "render.json").read_text(encoding="utf-8"))
    try:
        size = model_size(head.get("model") or {})
    except ValueError as e:
        R.die(f"cannot size the model: {e}. Rerun the current templates/render.py of novibes-sft-data, which "
              "records the model's config", R.USAGE)
    plan = make_plan(head, size, gpu_of(args), render_stats(sft), sets)
    gs = gates(plan)
    passed = all(g["pass"] for g in gs)
    print(f"{R.skill(STAGE)}: {'apply' if args.apply else 'dry run (nothing written)'}  ({plan['model']}, "
          f"{(size['body'] + size['embed']) / 1e9:.2f}B parameters, {plan['gpu']['name']})")
    print(f"  {plan['method']} r={plan['lora']['r']}, {plan['dtype']}, batch {plan['batch_size']} x accum "
          f"{plan['grad_accum']}, {plan['epochs']} epochs = {plan['steps']} steps, lr {plan['lr']:g}, max_length "
          f"{plan['max_length']}, cap {plan['caps']['max_minutes']:g} min")
    for g in gs:
        print(f"  {'ok  ' if g['pass'] else 'FAIL'} {g['id']:<18} {g['detail']}")
    if not args.apply or not passed:
        print("next: " + ("run plan.py --apply with the same options" if passed and not args.apply else
                          "nothing written: fix the problem above first" if args.apply else
                          "fix the problem above (or --set a setting) and rerun the dry run"))
        return R.OK if passed else R.GATE_FAILED
    out = R.write_json(ws / STAGE / "plan.json", plan)
    rec = R.write_receipt(ws, STAGE, gs, inputs=[args.hardware] if args.hardware else [], outputs=[out],
                          upstream=[UPSTREAM], metrics={k: plan[k] for k in ("method", "dtype", "batch_size", "steps")}
                          | {"vram_estimate_gb": plan["vram"]["estimate_gb"], "gpu": plan["gpu"]["name"]})
    print(f"wrote {out.as_posix()}; receipt status: {rec['status']}")
    if args.colab:
        dest = ws.resolve().parent / "novibes-colab.zip"
        n = pack(ws, dest)
        shutil.copyfile(Path(__file__).resolve().parent.parent / "templates" / "colab.ipynb", dest.with_suffix(".ipynb"))
        print(f"wrote {dest.as_posix()} ({n} files, {dest.stat().st_size / 2**20:.1f} MiB; no key) and "
              f"{dest.with_suffix('.ipynb').name}. It holds your data: upload it only where the user agreed to.")
    print("next: novibes-ft-run (scripts/run.py on the GPU machine" + (", e.g. in novibes-colab.ipynb)" if args.colab
                                                                        else ")"))
    return R.OK


if __name__ == "__main__":
    sys.exit(main())
