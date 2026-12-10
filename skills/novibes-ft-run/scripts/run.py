"""ft-run: the smoke test, then the planned fine-tune, watched; the receipt is written from what the run logged.

Usage: python run.py --python EXE            smoke test, then the full run (on the GPU machine)
       python run.py --python EXE --smoke    the smoke test only: memory, speed, and that the pipeline learns
Options: --ws DIR          workspace folder (default: novibes)
         --python EXE      the training environment's Python (PyTorch with CUDA, transformers, peft)
         --trainer FILE    the training code (default: this skill's templates/train.py). The receipt hashes it;
                           novibes-verdict and novibes-ship call the same file
Bounded fixes, each logged in run.json and the receipt: out of memory -> half the batch and twice the gradient
accumulation (same effective batch); NaN or a loss spike -> half the learning rate, once; a hang -> one retry.
At most 2 fixes in all. The trainer is killed when it writes nothing for the plan's hang_minutes, or runs past
its cap. Every gate is computed here from smoke.json, metrics.jsonl and status.json, not taken from the trainer.
Exit: 0 ok | 1 a gate failed | 2 usage | 3 an upstream receipt is missing or stale
"""
from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import receipt as R  # noqa: E402
import watch as W  # noqa: E402

STAGE, UPSTREAM = "07L-ft-run", "06L-ft-plan"
MAX_FIXES = 2
PADDING = 1.2  # real batches are padded to their longest row: project speed from the mean length plus this
TRAINER = Path(__file__).resolve().parent.parent / "templates" / "train.py"


def launch(cmd: list, root: Path, beats: list, hang_s: float, cap_s: float | None) -> str | None:
    """Runs the trainer in its own process. Kills it when none of the beat files changed for hang_s seconds, or
    when it runs well past the cap (it should stop itself at the cap). Returns 'hang', 'cap' or None."""
    start = last = time.time()
    proc = subprocess.Popen(cmd, cwd=root)
    while proc.poll() is None:
        time.sleep(min(5.0, hang_s / 4))
        last = max([last] + [p.stat().st_mtime for p in beats if p.exists()])
        now = time.time()
        late = cap_s is not None and now - start > cap_s + max(60.0, 0.1 * cap_s)
        if now - last > hang_s or late:
            proc.kill()
            proc.wait()
            return "cap" if late else "hang"
    return None


def read(path: Path) -> dict | None:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def metrics(path: Path) -> list:
    out = []
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            try:
                out.append(json.loads(line))
            except ValueError:
                pass  # a line cut by a kill
    return out


def smoke_gates(sm: dict, plan: dict, accum: int) -> tuple[list, float | None]:
    losses, stop = sm.get("losses") or [], sm.get("stopped")
    ok = not stop and W.learned(losses)
    said = f"loss {losses[0]:.4g} -> {losses[-1]:.4g} over {len(losses)} steps on the {sm.get('batch')} longest rows" \
        if losses else "no loss logged"
    gates = [R.gate("smoke_learned", ok,
                    f"{said}, peak memory {sm.get('peak_gb')} GiB (plan estimate {plan['vram']['estimate_gb']})" if ok
                    else f"the smoke test stopped: {stop[1]}" if stop else
                    f"{said}: one batch seen {len(losses)} times must be memorised (last 3 losses at most half the "
                    "first 3). Labels that never reach the loss, a learning rate of 0 or frozen weights stay flat")]
    minutes = None
    if ok and sm.get("seconds_per_step") and sm.get("tokens"):
        scale = min(1.0, sm["mean_tokens"] * PADDING / sm["tokens"])
        minutes = plan["steps"] * accum * sm["seconds_per_step"] * scale / 60
        cap = W.cap_minutes(plan["caps"])
        gates.append(R.gate("projected_within_cap", minutes <= cap,
                            f"about {minutes:.0f} min projected for {plan['steps']} steps, over the {cap:g} min cap: "
                            "fewer epochs or rows, a shorter max_length, or a bigger cap in novibes-ft-plan"
                            if minutes > cap else f"about {minutes:.0f} min projected, cap {cap:g} min"))
    return gates, minutes


def run_gates(plan: dict, log: list, st: dict, fixes: list) -> list:
    steps, evals = [r for r in log if "loss" in r], [r["eval_loss"] for r in log if "eval_loss" in r]
    watch, stop = W.Watch(**{k: v for k, v in plan["watch"].items() if k != "hang_minutes"}), None
    for r in steps:  # the trainer's own rules, replayed on what it logged
        if stop := watch.feed(r["step"], float(r["loss"])):
            break
    last = steps[-1]["step"] if steps else 0
    done = st.get("status") == "done" and last == plan["steps"]
    cap, minutes = W.cap_minutes(plan["caps"]), st.get("minutes")
    fixed = f" after {len(fixes)} fix(es): {'; '.join(fixes)}" if fixes else ""
    return [
        R.gate("loss_finite", not (stop and stop[0] == "nan"), stop[1] if stop and stop[0] == "nan" else
               f"{len(steps)} steps logged, every loss finite"),
        R.gate("no_loss_spike", not (stop and stop[0] == "spike"), stop[1] if stop and stop[0] == "spike" else
               f"no loss over {plan['watch']['spike']:g}x the recent median"),
        R.gate("run_finished", done, f"all {plan['steps']} steps ran{fixed}" if done else
               f"stopped at step {last} of {plan['steps']} ({st.get('status')}: {st.get('detail')}){fixed}"),
        R.gate("valid_loss_fell", len(evals) >= 2 and evals[-1] < evals[0],
               f"valid loss {evals[0]:.4g} (base model) -> {evals[-1]:.4g}, best {min(evals):.4g}"
               if len(evals) >= 2 and evals[-1] < evals[0] else
               f"valid loss {evals[0]:.4g} (base model) -> {evals[-1]:.4g}: the run did not improve on held-out rows"
               if len(evals) >= 2 else "fewer than 2 valid losses logged (no valid rows, or the run stopped early)"),
        R.gate("within_budget", minutes is not None and minutes <= cap * 1.05,
               f"{minutes} min of the {cap:g} min cap" if minutes is not None and minutes <= cap * 1.05 else
               f"ran {minutes} min against a {cap:g} min cap: the trainer did not stop at its cap"
               if minutes is not None else "the trainer reported no run time"),
    ]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--ws", default=R.NAME, help="workspace folder (default: %(default)s)")
    ap.add_argument("--python", required=True, help="the training environment's Python")
    ap.add_argument("--trainer", default=str(TRAINER), help="training code (default: templates/train.py)")
    ap.add_argument("--smoke", action="store_true", help="run the smoke test only")
    args = ap.parse_args()
    ws, trainer = Path(args.ws), Path(args.trainer).resolve()
    if not trainer.is_file():
        R.die(f"--trainer {args.trainer}: no such file", R.USAGE)
    R.require(ws, UPSTREAM)
    plan = json.loads((ws / UPSTREAM / "plan.json").read_text(encoding="utf-8"))
    out, root = ws / STAGE, ws.resolve().parent
    hang_s, cmd = plan["watch"]["hang_minutes"] * 60, [args.python, str(trainer)]
    batch, accum, lr, fixes = plan["batch_size"], plan["grad_accum"], plan["lr"], []
    print(f"{R.skill(STAGE)}: {plan['model']} {plan['method']} on {plan['gpu']['name']} (plan), {plan['steps']} steps")

    out.mkdir(parents=True, exist_ok=True)
    while True:  # 1. the smoke test
        (out / "smoke.json").unlink(missing_ok=True)
        killed = launch(cmd + ["--smoke", "--batch", str(batch), "--ws", str(ws)], root, [out / "smoke.json"],
                        hang_s, None)
        sm = read(out / "smoke.json") or {"stopped": ["error", "the trainer wrote no smoke.json (see its output)"]}
        if killed:
            sm["stopped"] = [killed, f"no progress for {plan['watch']['hang_minutes']:g} min"]
        kind = (sm.get("stopped") or [None])[0]
        if len(fixes) < MAX_FIXES and kind == "oom" and batch > 1:
            fixes.append(f"smoke out of memory at batch {batch}: batch {batch // 2}, accumulation {accum * 2}")
            batch, accum = batch // 2, accum * 2
        elif len(fixes) < MAX_FIXES and kind == "hang" and not any("hung" in f for f in fixes):
            fixes.append("smoke hung: retried once")
        else:
            break
    gates, projected = smoke_gates(sm, plan, accum)
    for g in gates:
        print(f"  {'ok  ' if g['pass'] else 'FAIL'} {g['id']:<20} {g['detail']}")
    if args.smoke or not all(g["pass"] for g in gates):
        print("next: " + ("run.py without --smoke starts the full run" if args.smoke and all(g["pass"] for g in gates)
                          else "fix the problem above; the full run did not start"))
        if not args.smoke:
            R.write_receipt(ws, STAGE, gates, inputs=[trainer], upstream=[UPSTREAM],
                            outputs=[out / "smoke.json"] if (out / "smoke.json").exists() else [])
        return R.OK if all(g["pass"] for g in gates) else R.GATE_FAILED

    attempts = []
    while True:  # 2. the full run, with bounded fixes
        for p in (out / "metrics.jsonl", out / "status.json"):
            p.unlink(missing_ok=True)
        shutil.rmtree(out / "adapter", ignore_errors=True)
        killed = launch(cmd + ["--run", "--batch", str(batch), "--accum", str(accum), "--lr", repr(lr), "--ws", str(ws)],
                        root, [out / "metrics.jsonl", out / "status.json"], hang_s, W.cap_minutes(plan["caps"]) * 60)
        st = read(out / "status.json") or {"status": "error", "detail": "the trainer wrote no status.json (see its output)"}
        if killed:
            st = {"status": killed, "detail": f"killed: no progress for {plan['watch']['hang_minutes']:g} min"
                  if killed == "hang" else "killed: ran well past its cap"}
        attempts.append({"batch": batch, "accum": accum, "lr": lr, "status": st["status"], "detail": st.get("detail")})
        fix = None
        if len(fixes) < MAX_FIXES:
            if st["status"] == "oom" and batch > 1:
                fix, batch, accum = f"out of memory at batch {batch}: batch {batch // 2}, accumulation {accum * 2}", \
                    batch // 2, accum * 2
            elif st["status"] in ("nan", "spike") and not any("learning rate" in f for f in fixes):
                fix, lr = f"{st['status']}: learning rate halved to {lr / 2:g}", lr / 2
            elif st["status"] == "hang" and not any("hung" in f for f in fixes):
                fix = "hung: retried once"
        if not fix:
            break
        fixes.append(fix)
        print(f"  fix {len(fixes)}: {fix}")

    log = metrics(out / "metrics.jsonl")
    gates += run_gates(plan, log, st, fixes)
    evals = [r["eval_loss"] for r in log if "eval_loss" in r]
    R.write_json(out / "run.json", {"attempts": attempts, "fixes": fixes, "projected_minutes": projected,
                                    "final": {"batch": batch, "accum": accum, "lr": lr}})
    outputs = [out / f for f in ("smoke.json", "metrics.jsonl", "status.json", "run.json") if (out / f).exists()]
    outputs += sorted(p for p in (out / "adapter").rglob("*") if p.is_file())
    rec = R.write_receipt(ws, STAGE, gates, inputs=[trainer], outputs=outputs, upstream=[UPSTREAM], metrics={
        "status": st["status"], "steps": max((r["step"] for r in log if "loss" in r), default=0),
        "base_eval_loss": evals[0] if evals else None, "final_eval_loss": evals[-1] if evals else None,
        "minutes": st.get("minutes"), "fixes": fixes, "peak_gb": sm.get("peak_gb"), "versions": st.get("versions")})
    for g in gates[len(gates) - 5:]:
        print(f"  {'ok  ' if g['pass'] else 'FAIL'} {g['id']:<20} {g['detail']}")
    print(f"receipt: {(out / 'RECEIPT.json').as_posix()} (status: {rec['status']})")
    if rec["status"] != "pass":
        return R.GATE_FAILED
    print("next: novibes-verdict (scripts/llm.py, base vs tuned, then the sealed test set)")
    return R.OK


if __name__ == "__main__":
    sys.exit(main())
