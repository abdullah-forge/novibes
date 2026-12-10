"""ship: checks the exported fine-tune against what the verdict approved, and writes its model card from receipts.

Usage: python ship.py --python EXE --merged DIR --gguf FILE --license ID            dry run: the checks
       python ship.py --python EXE --merged DIR --gguf FILE --license ID --apply    also write 10-ship/ship.json,
                                                                                     MODEL_CARD.md, Modelfile, receipt
Make the files first, on the GPU machine (novibes-colab.ipynb has these cells):
  python <novibes-ft-run>/templates/train.py --merge DIR       the adapter merged into the 16-bit base model
  python llama.cpp/convert_hf_to_gguf.py DIR --outfile model-f16.gguf --outtype f16
  llama.cpp/build/bin/llama-quantize model-f16.gguf model-Q4_K_M.gguf Q4_K_M
Options: --ws DIR              workspace folder (default: novibes)
         --python EXE          the training environment's Python (runs the trainer's --generate mode)
         --merged DIR          the merged 16-bit model folder
         --gguf FILE           the quantized GGUF file
         --quant NAME          the quantization it must have (default: Q4_K_M)
         --license ID          the base model's license id, as its model page states it (e.g. apache-2.0)
         --name NAME           the model's name on the card and in Ollama (default: the project folder's name)
         --waive GATE=REASON   accept merge_keeps_score, gguf_keeps_score or license_allows_use on purpose
Answers on the valid conversations come from the merged model and from the GGUF (through llama-cpp-python), and
are scored like the verdict scored the tuned model. Nothing is uploaded: publishing is the user's own step.
Exit: 0 ok | 1 a gate failed | 2 usage | 3 an upstream receipt is missing or failed (any verdict but SHIP)
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import answers as A  # noqa: E402
import gguf as G  # noqa: E402
import receipt as R  # noqa: E402
import referee as RF  # noqa: E402

STAGE, UPSTREAM = "10-ship", "09-verdict"
WAIVABLE = ("merge_keeps_score", "gguf_keeps_score", "license_allows_use")
TOL = 0.03  # the most an export may lose on valid, in the metric's units
ROWS = 100  # valid conversations answered per model: enough to see a broken export
OPEN = {"apache-2.0": "", "mit": "", "bsd-2-clause": "", "bsd-3-clause": "", "cc-by-4.0": "attribution",
        "cc-by-sa-4.0": "attribution, share-alike"}
TERMS = ("llama", "gemma", "openrail", "deepseek", "phi")  # usable, under the maker's own terms and use policy
NONCOMMERCIAL = ("-nc", "research", "non-commercial", "noncommercial", "mnpl")


def license_gate(lic: str) -> dict:
    lic = lic.strip().lower()
    if lic in OPEN:
        return R.gate("license_allows_use", True, f"{lic}" + (f" ({OPEN[lic]})" if OPEN[lic] else ""))
    if any(t in lic for t in NONCOMMERCIAL):
        return R.gate("license_allows_use", False, f"{lic} allows research or non-commercial use only: waive with "
                      "the user's stated use (e.g. 'internal research only'); it goes on the card")
    if lic.startswith(TERMS):
        return R.gate("license_allows_use", True, f"{lic}: usable under the model maker's own license and "
                      "acceptable-use policy; the card links them")
    return R.gate("license_allows_use", False, f"{lic!r} is not a license this check knows: read it on the model "
                  "page and waive with what it allows")


def export_gates(cfg: dict, head: dict, render: dict, quant: str) -> list:
    meta = head["metadata"]
    dtype = str(cfg.get("dtype") or cfg.get("torch_dtype") or "")
    sixteen = "quantization_config" not in cfg and dtype in ("float16", "bfloat16")
    tpl = meta.get("tokenizer.chat_template")
    named = {k.split(".", 2)[2]: v for k, v in meta.items() if k.startswith("tokenizer.chat_template.")}
    forms = [tpl] + ([{"default": tpl, **named}] if named else [])  # a tokenizer with several templates keeps a dict
    shas = {hashlib.sha256(json.dumps(f, sort_keys=True).encode("utf-8")).hexdigest() for f in forms}
    eos, bos = meta.get("tokenizer.ggml.eos_token_id"), meta.get("tokenizer.ggml.bos_token_id")
    ftype = G.FTYPES.get(meta.get("general.file_type"), str(meta.get("general.file_type")))
    wrong = [w for ok, w in (
        (ftype == quant, f"it is {ftype}, not {quant}"),
        (tpl is not None, "it has no chat template: runtimes would guess one"),
        (tpl is None or render.get("chat_template_sha256") in shas, "its chat template is not the one the model was "
                                                                     "trained with"),
        (eos in render["stop_ids"], f"its end-of-text id {eos} is not a stop id the model was trained to write "
                                    f"({render['stop_ids']}): answers would never end"),
        (bos is None or render.get("bos_id") is None or bos == render["bos_id"],
         f"its BOS id {bos} is not the tokenizer's {render.get('bos_id')}"),
    ) if not ok]
    return [
        R.gate("merged_into_16bit_base", sixteen, f"the merged model is {dtype or 'of unknown dtype'}" + (
            " with a quantization_config: merging into a 4-bit base bakes its rounding into every weight; merge "
            "with train.py --merge, which loads the base in 16 bits" if "quantization_config" in cfg else "")
               if not sixteen else f"merged into a {dtype} base"),
        R.gate("gguf_matches_render", not wrong, f"the GGUF does not match the trained model: {'; '.join(wrong)}"
               if wrong else f"{ftype}, {head['tensors']} tensors, the trained chat template and stop id {eos}"),
    ]


def card(ws: Path, name: str, lic: str, ship: dict, plan: dict) -> str:
    """MODEL_CARD.md: every number is read from a receipt-checked file of this workspace."""
    brief = json.loads((ws / "00-start" / "brief.json").read_text(encoding="utf-8"))
    v = json.loads((ws / UPSTREAM / "verdict.json").read_text(encoding="utf-8"))
    conv = json.loads((ws / "05L-sft-data" / "convert.json").read_text(encoding="utf-8"))
    run = R.check(ws, "07L-ft-run")[0]["metrics"]
    t, val, m = v["test"], v["valid"], v["metric"]
    ci = lambda x: f"{x[0]} [{x[1]}, {x[2]}]"  # noqa: E731
    events = R.ledger_read(ws)[0]
    receipts = {e["stage"]: e["sha256"] for e in events if e.get("event") == "receipt"}
    waived = []
    for stage in R.TRACKS["llm"][:R.TRACKS["llm"].index(STAGE)]:
        rec = R.check(ws, stage, need_pass=False)[0] or {}
        waived += [f"{stage} {g['id']}: {g['waived']}" for g in rec.get("gates", []) if g.get("waived")]
    lines = [
        f"# {name}", "", f"A LoRA fine-tune of `{plan['model']}`. Goal: {brief.get('goal')}", "",
        f"Reviewer 2 ruled **{v['ruling']}** (test set opened {v['opened']}x). License: {lic}.", "",
        "## Results", "", f"| {m} | score [95% CI] |", "|---|---|",
        f"| Tuned, test | {ci(t['tuned'])} |", f"| Base model, test | {ci(t['base'])} |",
        f"| Gain over the base, test | {ci(t['gain'])} |", f"| Tuned, valid | {ci(val['tuned'])} |",
        f"| Merged 16-bit, valid (first {ship['rows']}) | {ship['merged']} |",
        f"| GGUF {ship['quant']}, valid (first {ship['rows']}) | {ship['gguf']} |", "",
        f"Test: {t['items']} conversations from {t['units']} different "
        f"{brief.get('entity_key') + ' values' if brief.get('entity_key') else 'rows'}; the base model got "
        "the same prompts. Intervals are paired bootstraps over whole units.", "",
        "## Training", "",
        f"- {plan['method']} r={plan['lora']['r']} on all linear layers, {plan['dtype']}, lr {plan['lr']:g}, "
        f"{plan['epochs']} epochs = {plan['steps']} steps of {plan['effective_batch']} conversations, max_length "
        f"{plan['max_length']}",
        f"- {run.get('minutes')} min on {plan['gpu']['name']}; valid loss {run.get('base_eval_loss')} (base) -> "
        f"{run.get('final_eval_loss')}; automatic fixes: {'; '.join(run.get('fixes') or []) or 'none'}",
        f"- {', '.join(f'{n} {s}' for s, n in conv['rows'].items())} conversations after conversion; removed: "
        f"{conv['removed']['invalid']} invalid, "
        f"{conv['removed']['contaminated']} overlapping a benchmark ({', '.join(Path(e['path']).name for e in conv['evals']) or 'none named'})",
        "", "## Files", "",
        f"- `{Path(ship['gguf_file']).name}`: {ship['gguf_mib']} MiB, sha256 `{ship['gguf_sha256'][:16]}...`",
        f"- Run it: `ollama create {name} -f Modelfile`, or `llama-cli -m {Path(ship['gguf_file']).name}`", "",
        "## Waivers", "", *([f"- {w}" for w in waived] or ["none"]), "", "## Receipts", "",
        *[f"- {s}: `{h[:16]}...`" for s, h in receipts.items()], "",
        f"Made with {R.NAME}: every number above comes from the receipts in `{R.NAME}/`. Check a report against them "
        "with novibes-verdict's scripts/claims.py.", ""]
    return "\n".join(lines)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--ws", default=R.NAME, help="workspace folder (default: %(default)s)")
    ap.add_argument("--python", required=True, help="the training environment's Python")
    ap.add_argument("--merged", required=True, help="the merged 16-bit model folder")
    ap.add_argument("--gguf", required=True, help="the quantized GGUF file")
    ap.add_argument("--quant", default="Q4_K_M", help="the quantization it must have (default: %(default)s)")
    ap.add_argument("--license", required=True, help="the base model's license id, e.g. apache-2.0")
    ap.add_argument("--name", help="the model's name (default: the project folder's name)")
    ap.add_argument("--apply", action="store_true", help="write ship.json, MODEL_CARD.md, Modelfile and the receipt")
    ap.add_argument("--waive", action="append", default=[], metavar="GATE=REASON")
    args = ap.parse_args()
    waived = R.waivers(args.waive, WAIVABLE)
    ws = Path(args.ws)
    R.require(ws, UPSTREAM)  # a verdict other than SHIP is a failed receipt: this exits 3
    root = ws.resolve().parent
    name = args.name or re.sub(r"[^a-z0-9-]+", "-", root.name.lower()).strip("-") or "model"
    brief = json.loads((ws / "00-start" / "brief.json").read_text(encoding="utf-8"))
    plan = json.loads((ws / "06L-ft-plan" / "plan.json").read_text(encoding="utf-8"))
    render = json.loads((ws / "05L-sft-data" / "render.json").read_text(encoding="utf-8"))
    metric, trainer = A.metric(brief), root / R.check(ws, "07L-ft-run")[0]["inputs"][0]["path"]
    try:
        cfg = json.loads((Path(args.merged) / "config.json").read_text(encoding="utf-8"))
        head = G.read(args.gguf)
    except (OSError, ValueError) as e:
        R.die(f"cannot read the export ({e}): make it with the commands in this script's docstring", R.USAGE)

    gates = export_gates(cfg, head, render, args.quant)
    valid = A.valid_items(ws, brief)[0][:ROWS]
    tuned = {r["id"]: r["tuned"] for r in map(json.loads, (ws / UPSTREAM / "valid_answers.jsonl")
                                               .read_text(encoding="utf-8").splitlines())}
    tmp = Path(tempfile.mkdtemp(prefix=f"{R.NAME}-ship-"))  # outside the project; removed below
    try:
        gen = A.Answers(args.python, trainer, ws, tmp)
        merged, quant = gen(valid, "--model", str(Path(args.merged).resolve())), gen(valid, "--gguf", str(Path(args.gguf).resolve()))
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    mean = lambda texts: round(sum(A.score(metric, texts[it["id"]], it["ref"]) for it in valid) / len(valid), 4)  # noqa: E731
    s_tuned, s_merged = mean(tuned), mean({k: r["text"] for k, r in merged.items()})
    s_gguf = mean({k: r["text"] for k, r in quant.items()})
    same = lambda a, b: sum(a[it["id"]] == b[it["id"]]["text"] for it in valid)  # noqa: E731
    gates += [
        R.gate("merge_keeps_score", s_merged >= s_tuned - TOL,
               f"{metric} on {len(valid)} valid conversations: adapter {s_tuned}, merged {s_merged} "
               f"({same(tuned, merged)} identical answers)" + (f": the merge lost over {TOL}" if s_merged < s_tuned - TOL
                                                                else "")),
        R.gate("gguf_keeps_score", s_gguf >= s_merged - TOL,
               f"merged {s_merged}, GGUF {args.quant} {s_gguf} ({same({k: r['text'] for k, r in merged.items()}, quant)} "
               "identical answers)" + (f": the export lost over {TOL}; try Q5_K_M or Q8_0, or check the GGUF's chat "
                                       "template" if s_gguf < s_merged - TOL else "")),
        license_gate(args.license),
        RF.gate(ws),
    ]
    notes = R.waive(gates, waived)
    print(f"{R.skill(STAGE)}: {'apply' if args.apply else 'dry run (nothing written)'}  ({name}, {args.gguf})")
    for g in gates:
        print(f"  {'ok  ' if g['pass'] else 'FAIL'} {g['id']:<22} {g['detail']}")
    for n in notes:
        print(f"  note: {n}")
    if not args.apply or not all(g["pass"] for g in gates):
        print("next: " + ("run ship.py --apply with the same options" if all(g["pass"] for g in gates) else
                          "fix the problem above" + (": nothing written" if args.apply else "")))
        return R.OK if all(g["pass"] for g in gates) else R.GATE_FAILED

    gguf = Path(args.gguf)
    ship = {"name": name, "license": args.license, "quant": args.quant, "rows": len(valid), "metric": metric,
            "tuned": s_tuned, "merged": s_merged, "gguf": s_gguf, "gguf_file": gguf.as_posix(),
            "gguf_mib": round(gguf.stat().st_size / 2**20, 1), "gguf_sha256": R.sha256_file(gguf),
            "merged_config": cfg, "gguf_metadata": {k: v for k, v in head["metadata"].items() if not isinstance(v, (list, dict))}}
    out = ws / STAGE
    outputs = [R.write_json(out / "ship.json", ship), out / "MODEL_CARD.md", out / "Modelfile"]
    outputs[1].write_text(card(ws, name, args.license, ship, plan), encoding="utf-8")
    ids = {i: t for t, i in render.get("markers", {}).items()}
    where = Path(os.path.relpath(gguf.resolve(), out.resolve())).as_posix()  # Ollama reads FROM next to the Modelfile
    outputs[2].write_text(f"FROM {where}\nPARAMETER temperature 0\n" + "".join(
        f'PARAMETER stop "{ids[i]}"\n' for i in render["stop_ids"] if i in ids), encoding="utf-8")
    rec = R.write_receipt(ws, STAGE, gates, inputs=[trainer, gguf], outputs=outputs, upstream=[UPSTREAM],
                          metrics={"quant": args.quant, "gguf_mib": ship["gguf_mib"], "merged": s_merged,
                                   "gguf": s_gguf, "license": args.license,
                                   "waived": [g["id"] for g in gates if g.get("waived")]})
    print(f"wrote {out.as_posix()}/MODEL_CARD.md and Modelfile; receipt status: {rec['status']}")
    print(f"next: show the user the card. Publishing is their own step: `ollama create {name} -f "
          f"{(out / 'Modelfile').as_posix()}` runs it locally; a Hugging Face Hub upload needs their account.")
    return R.OK


if __name__ == "__main__":
    sys.exit(main())
