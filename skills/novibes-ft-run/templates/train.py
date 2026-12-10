"""novibes train: the smoke test, the training run, generation and the merge, every setting from plan.json.

Run it in place, from the project root, with the Python of the training environment: PyTorch with CUDA,
transformers 4.56 or later and peft (bitsandbytes for qlora, llama-cpp-python for --gguf). novibes-ft-run's
scripts/run.py starts it with its bounded fixes as options; run it by hand only to debug.
  python train.py --smoke [--batch B]       the plan's batch of the longest train rows, trained plan.smoke.steps
                                            times: writes novibes/07L-ft-run/smoke.json
  python train.py --run [--batch B --accum G --lr LR]
                                            the planned run: writes metrics.jsonl, status.json and adapter/
  python train.py --generate IN OUT [--base | --model DIR | --gguf FILE]
                                            greedy answers to IN's prompts (jsonl: id, messages, optional full),
                                            from the tuned model unless told otherwise; OUT gets id, text, prefix_ok
  python train.py --merge OUT               the adapter merged into the 16-bit base model, saved to OUT
Training reads novibes-sft-data's render rows as they are: no chat template is applied to them here. This file has
no settings of its own: it refuses a plan.json missing a key, a live GPU weaker than the plan's, and a tokenizer
other than the one the rows were rendered with.
Tested with: pending the first T4 run (the M6 acceptance run).
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
import watch as W  # noqa: E402

PLAN = ("model", "gpu", "method", "dtype", "attention", "max_length", "batch_size", "grad_accum", "steps", "lr",
        "warmup_steps", "schedule", "weight_decay", "max_grad_norm", "lora", "eval_every", "eval_rows", "seed",
        "max_new_tokens", "caps", "smoke", "watch", "vram")
STAGE = "07L-ft-run"
T0 = time.time()  # the cap counts from process start, as run.py's watchdog does: loading and evals count too


def write(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=1) + "\n", encoding="utf-8")


def load(ws: Path) -> tuple[dict, dict]:
    plan = json.loads((ws / "06L-ft-plan" / "plan.json").read_text(encoding="utf-8"))
    if missing := [k for k in PLAN if k not in plan]:
        sys.exit(f"train: plan.json lacks {', '.join(missing)}; rerun novibes-ft-plan")
    return plan, json.loads((ws / "05L-sft-data" / "render.json").read_text(encoding="utf-8"))


def rows(ws: Path, split: str, limit: int | None = None) -> list:
    """(input_ids, labels) as int32 tensors, so 20k long rows fit in RAM."""
    import torch
    out = []
    with open(ws / "05L-sft-data" / "render" / f"{split}.jsonl", encoding="utf-8") as f:
        for line in f:
            if line.strip() and (limit is None or len(out) < limit):
                r = json.loads(line)
                out.append((torch.tensor(r["input_ids"], dtype=torch.int32), torch.tensor(r["labels"], dtype=torch.int32)))
    return out


def versions() -> dict:
    import importlib.metadata as md
    out = {}
    for p in ("torch", "transformers", "peft", "bitsandbytes", "llama-cpp-python"):
        try:
            out[p] = md.version(p)
        except md.PackageNotFoundError:
            pass
    return out


def live_gpu(plan: dict) -> dict:
    import torch
    if not torch.cuda.is_available():
        sys.exit(f"train: no CUDA GPU here; the plan is for {plan['gpu']['name']}")
    free, total = (x / 2**30 for x in torch.cuda.mem_get_info())
    major, minor = torch.cuda.get_device_capability()
    cc, name = major + minor / 10, torch.cuda.get_device_name()
    if plan["dtype"] == "bfloat16" and cc < 8.0:
        sys.exit(f"train: {name} (SM{major}{minor}) has no bfloat16; rerun novibes-ft-plan for this GPU")
    free += plan["vram"]["parts"].get("cuda_context", 0)  # the estimate counts the CUDA context, which now exists
    if free * 0.85 < plan["vram"]["estimate_gb"]:
        sys.exit(f"train: {name} has {free:.1f} GiB free and the plan needs about {plan['vram']['estimate_gb']} GiB "
                 "(85% of free); rerun novibes-ft-plan for this GPU, or free the memory")
    return {"name": name, "free_gb": round(free, 2), "total_gb": round(total, 2), "compute_capability": cc}


def tokenizer(plan: dict, ws: Path):
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(plan["model"])
    with open(ws / "05L-sft-data" / "render" / "train.jsonl", encoding="utf-8") as f:
        sample = [json.loads(line) for line, _ in zip(f, range(20)) if line.strip()]
    # the rows' own text encoded again: a file hash would differ across tokenizers versions with the same ids
    if any(tok(r["text"], add_special_tokens=False)["input_ids"][:len(r["input_ids"])] != r["input_ids"] for r in sample):
        sys.exit("train: this tokenizer is not the one the rows were rendered with; render again with this model")
    if tok.pad_token is None:  # padding is masked out of attention and loss, so any id will do
        tok.pad_token = tok.eos_token
    return tok


def model(plan: dict, adapter=None, path=None, sixteen: bool = False):
    import torch
    from transformers import AutoModelForCausalLM
    dtype = getattr(torch, plan["dtype"])
    # a 16-bit 7-8B model is bigger than a T4: let the rest spill to CPU RAM (slow, but merge and generate finish)
    kw = {"dtype": dtype, "attn_implementation": plan["attention"], "device_map": "auto" if sixteen or path else {"": 0}}
    if plan["method"] == "qlora" and not sixteen and path is None:  # merges and exports always start from 16 bits
        from transformers import BitsAndBytesConfig
        kw["quantization_config"] = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                                       bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=dtype)
    m = AutoModelForCausalLM.from_pretrained(path or plan["model"], **kw)
    if adapter:
        from peft import PeftModel
        m = PeftModel.from_pretrained(m, str(adapter))
    return m


def with_lora(plan: dict, m):
    import torch
    from peft import LoraConfig, get_peft_model
    torch.manual_seed(plan["seed"])  # the LoRA weights start the same in every run and retry
    m.config.use_cache = False
    m.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    m.enable_input_require_grads()
    lo = plan["lora"]
    m = get_peft_model(m, LoraConfig(r=lo["r"], lora_alpha=lo["alpha"], lora_dropout=lo["dropout"],
                                     target_modules=lo["targets"], task_type="CAUSAL_LM"))
    for p in m.parameters():
        if p.requires_grad:
            p.data = p.data.float()  # fp32 adapter weights: the fp16 loss scaler cannot unscale fp16 gradients
    return m


def tensors(chunk: list, pad: int):
    import torch
    n = max(len(a) for a, _ in chunk)
    ids = torch.full((len(chunk), n), pad, dtype=torch.long)
    lab, att = torch.full_like(ids, -100), torch.zeros_like(ids)
    for i, (a, b) in enumerate(chunk):
        ids[i, :len(a)], lab[i, :len(b)], att[i, :len(a)] = a, b, 1
    return ids.cuda(), lab.cuda(), att.cuda()


def trained(chunk: list) -> int:
    return sum(int((b[1:] != -100).sum()) for _, b in chunk)  # the first token is never predicted


def evaluate(m, data: list, batch: int, pad: int, dtype) -> float:
    import torch
    m.eval()
    total, n = 0.0, 0
    with torch.no_grad():
        for i in range(0, len(data), batch):
            chunk = data[i:i + batch]
            ids, lab, att = tensors(chunk, pad)
            with torch.autocast("cuda", dtype=dtype):
                loss = m(input_ids=ids, attention_mask=att, labels=lab).loss
            k = trained(chunk)
            total, n = total + float(loss) * k, n + k
    m.train()
    return total / max(n, 1)


def fit(plan: dict, m, data: list, steps: int, lr: float, batch: int, accum: int, warmup: int, schedule: str, pad: int,
        log, watch=None, on_step=None, cap_s=None):
    """The training loop. Returns None when every step ran, else (kind, why) for the rule that stopped it."""
    import torch
    torch.manual_seed(plan["seed"])
    rng, order = random.Random(plan["seed"]), []
    params = [p for p in m.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=plan["weight_decay"])
    cosine = lambda s: 0.5 * (1 + math.cos(math.pi * (s - warmup) / max(1, steps - warmup)))  # noqa: E731
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: (s + 1) / warmup if s < warmup else
                                              cosine(s) if schedule == "cosine" else 1.0)
    dtype, fp16 = getattr(torch, plan["dtype"]), plan["dtype"] == "float16"
    scaler, start = torch.amp.GradScaler("cuda", enabled=fp16), time.time()
    m.train()
    for step in range(1, steps + 1):
        chunks = []
        for _ in range(accum):
            if len(order) < batch:  # next epoch, reshuffled
                order += rng.sample(range(len(data)), len(data))
            chunks.append([data[i] for i in order[:batch]])
            order = order[batch:]
        counts = [trained(c) for c in chunks]
        total, loss_sum = sum(counts) or 1, 0.0
        for chunk, k in zip(chunks, counts):  # each micro-batch weighted by its trained tokens
            ids, lab, att = tensors(chunk, pad)
            with torch.autocast("cuda", dtype=dtype):
                loss = m(input_ids=ids, attention_mask=att, labels=lab).loss
            scaler.scale(loss * k / total).backward()
            loss_sum += float(loss) * k / total
        scaler.unscale_(opt)
        norm = float(torch.nn.utils.clip_grad_norm_(params, plan["max_grad_norm"]))
        used = opt.param_groups[0]["lr"]  # the rate this step trained with; sched.step() moves to the next one
        scaler.step(opt)  # skipped by the fp16 scaler when a gradient overflowed
        scaler.update()
        opt.zero_grad(set_to_none=True)
        sched.step()
        log({"step": step, "loss": loss_sum, "grad_norm": norm, "lr": used, "seconds": round(time.time() - start, 2)})
        if watch and (stop := watch.feed(step, loss_sum)):
            return stop
        if on_step:
            on_step(step)
        if cap_s and time.time() - T0 > cap_s:
            return "cap", f"stopped after step {step} of {steps}: the run's time or money cap"
    return None


def smoke(ws: Path, plan: dict, batch: int) -> None:
    import torch
    gpu, tok = live_gpu(plan), tokenizer(plan, ws)
    data = rows(ws, "train")
    longest = sorted(data, key=lambda r: -len(r[0]))[:batch]  # the worst case for memory and speed
    m = with_lora(plan, model(plan))
    torch.cuda.reset_peak_memory_stats()
    losses, times = [], []

    def log(r):  # each step rewrites smoke.json: run.py's heartbeat, and a killed smoke test still reads unfinished
        losses.append(r["loss"])
        times.append(r["seconds"])
        write(ws / STAGE / "smoke.json", {"losses": losses, "stopped": [
            "error", f"the smoke test stopped after step {r['step']} of {plan['smoke']['steps']}"]})

    stop = fit(plan, m, longest, plan["smoke"]["steps"], plan["smoke"]["lr"], len(longest), 1, 0, "constant",
               tok.pad_token_id, log)
    gaps = sorted(b - a for a, b in zip(times[1:], times[2:]))
    write(ws / STAGE / "smoke.json", {
        "losses": losses, "stopped": stop, "batch": len(longest), "tokens": len(longest[0][0]),
        "mean_tokens": round(sum(len(a) for a, _ in data) / len(data), 1),
        "seconds_per_step": gaps[len(gaps) // 2] if gaps else None,
        "peak_gb": round(torch.cuda.max_memory_reserved() / 2**30, 2), "gpu": gpu, "versions": versions()})


def train(ws: Path, plan: dict, batch: int, accum: int, lr: float) -> None:
    import torch
    out, gpu, tok = ws / STAGE, live_gpu(plan), tokenizer(plan, ws)
    data, valid = rows(ws, "train"), rows(ws, "valid", plan["eval_rows"])
    m = with_lora(plan, model(plan))
    dtype = getattr(torch, plan["dtype"])
    with open(out / "metrics.jsonl", "a", encoding="utf-8") as f:
        def log(r):
            f.write(json.dumps(r) + "\n")
            f.flush()  # run.py reads it live: its last change is the heartbeat
            print(json.dumps(r), flush=True)

        def ev(step):
            if valid and (step == 0 or step % plan["eval_every"] == 0 or step == plan["steps"]):
                log({"step": step, "eval_loss": evaluate(m, valid, batch, tok.pad_token_id, dtype)})

        ev(0)  # the base model's valid loss: the run must beat it
        stop = fit(plan, m, data, plan["steps"], lr, batch, accum, plan["warmup_steps"], plan["schedule"],
                   tok.pad_token_id, log, W.Watch(**{k: v for k, v in plan["watch"].items() if k != "hang_minutes"}),
                   ev, W.cap_minutes(plan["caps"]) * 60)
    m.save_pretrained(out / "adapter")  # kept after a stop too; the receipt says whether the run finished
    write(out / "status.json", {"status": stop[0] if stop else "done", "detail": stop[1] if stop else "every step ran",
                                "minutes": round((time.time() - T0) / 60, 2), "batch": batch, "accum": accum,
                                "lr": lr, "gpu": gpu, "versions": versions()})


def generate(ws: Path, plan: dict, render: dict, src: str, dest: str, base: bool, path, gguf) -> None:
    items = [json.loads(line) for line in open(src, encoding="utf-8") if line.strip()]
    texts, prefix = [], [None] * len(items)
    if gguf:
        from llama_cpp import Llama
        # n_gpu_layers: all on the GPU with a CUDA build, ignored by the CPU wheel; its default uses half the cores
        llm = Llama(model_path=gguf, n_ctx=2 * plan["max_length"] + plan["max_new_tokens"], n_gpu_layers=-1,
                    n_threads=os.cpu_count(), seed=plan["seed"], verbose=False)
        for it in items:
            try:
                out = llm.create_chat_completion(messages=it["messages"], temperature=0.0,
                                                 max_tokens=plan["max_new_tokens"])
                texts.append(out["choices"][0]["message"]["content"] or "")
            except ValueError:  # a prompt longer than the context: no answer, scored 0
                texts.append("")
    else:
        import torch
        tok = tokenizer(plan, ws)
        tok.padding_side = "left"
        m = model(plan, adapter=None if base or path else ws / STAGE / "adapter", path=path).eval()
        bs, prefix = plan["batch_size"], []
        for i in range(0, len(items), bs):
            chunk = items[i:i + bs]
            prompts = [tok.apply_chat_template(it["messages"], add_generation_prompt=True, tokenize=False) for it in chunk]
            # the prompt must be how the training text begins, or inference sees a template it never trained on
            prefix += [tok.apply_chat_template(it["full"], tokenize=False).startswith(p) if it.get("full") else None
                       for it, p in zip(chunk, prompts)]
            enc = tok(prompts, add_special_tokens=False, padding=True, return_tensors="pt").to("cuda")
            with torch.no_grad():
                gen = m.generate(**enc, max_new_tokens=plan["max_new_tokens"], do_sample=False,
                                 eos_token_id=render["stop_ids"], pad_token_id=tok.pad_token_id)
            texts += tok.batch_decode(gen[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)
    with open(dest, "w", encoding="utf-8") as f:
        f.writelines(json.dumps({"id": it["id"], "text": t, "prefix_ok": p}, ensure_ascii=False) + "\n"
                     for it, t, p in zip(items, texts, prefix))


def merge(ws: Path, plan: dict, dest: str) -> None:
    tok = tokenizer(plan, ws)
    m = model(plan, adapter=ws / STAGE / "adapter", sixteen=True).merge_and_unload()
    m.save_pretrained(dest, safe_serialization=True)
    tok.save_pretrained(dest)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    mode = ap.add_mutually_exclusive_group(required=True)
    mode.add_argument("--smoke", action="store_true")
    mode.add_argument("--run", action="store_true")
    mode.add_argument("--generate", nargs=2, metavar=("IN", "OUT"))
    mode.add_argument("--merge", metavar="OUT")
    ap.add_argument("--ws", default="novibes")
    ap.add_argument("--batch", type=int)
    ap.add_argument("--accum", type=int)
    ap.add_argument("--lr", type=float)
    which = ap.add_mutually_exclusive_group()
    which.add_argument("--base", action="store_true", help="--generate with the base model, no adapter")
    which.add_argument("--model", help="--generate with this merged model folder")
    which.add_argument("--gguf", help="--generate with this GGUF file (llama-cpp-python)")
    args = ap.parse_args()
    ws = Path(args.ws)
    plan, render = load(ws)
    batch = args.batch or plan["batch_size"]
    try:
        if args.smoke:
            smoke(ws, plan, batch)
        elif args.run:
            train(ws, plan, batch, args.accum or plan["grad_accum"], args.lr or plan["lr"])
        elif args.generate:
            generate(ws, plan, render, *args.generate, args.base, args.model, args.gguf)
        else:
            merge(ws, plan, args.merge)
    except Exception as e:  # torch.cuda.OutOfMemoryError included: run.py decides what to try next
        kind = "oom" if "out of memory" in str(e).lower() else "error"
        if args.smoke or args.run:
            write(ws / STAGE / ("smoke.json" if args.smoke else "status.json"),
                  {"status": kind, "stopped": [kind, str(e)[:500]], "detail": f"{type(e).__name__}: {str(e)[:500]}",
                   "batch": batch, "versions": versions()})
        raise
    return 0


if __name__ == "__main__":
    sys.exit(main())
