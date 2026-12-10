"""novibes render: token ids and loss labels for 05L-sft-data/messages, made with the model's own chat template.

Run it in place, from the project root, with the Python of your training environment:
  python <this skill>/templates/render.py --model MODEL --max-length N
MODEL is a Hugging Face model id or a local folder; only its tokenizer files and config.json are read (downloaded
once if needed).
It writes to novibes/05L-sft-data/:
  render/train.jsonl, render/valid.jsonl   one row per conversation: row, messages_sha256, text, input_ids,
                                           labels, offsets, length (tokens before cutting to N)
  render.json                              tokenizer, its hash, chat template hash, bos_id, stop_ids, markers,
                                           and the model's size from config.json (novibes-ft-plan sizes VRAM from it)
and prints token-length percentiles to help choose N. Then run scripts/preflight.py.
labels follow scripts/preflight.py (imported, so both read one rule): each assistant message's tokens and the
template tokens after it up to and including its stop token keep their id; everything else is -100. The
trainer (novibes-ft-run) reads these rows as they are and never applies a template itself, so what preflight
checked is what trains. Use your own renderer if you like: preflight checks any file with these fields.
Needs: transformers 4.45 or later with a fast tokenizer (for offsets).
"""
import argparse
import hashlib
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
import preflight as P  # noqa: E402


def sha(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def size(model: str) -> dict:
    """The config.json fields novibes-ft-plan needs to size memory (the text model's, for multimodal configs)."""
    from transformers import AutoConfig
    cfg = AutoConfig.from_pretrained(model)
    text = cfg.get_text_config() if hasattr(cfg, "get_text_config") else cfg
    keys = ("hidden_size", "num_hidden_layers", "intermediate_size", "vocab_size", "num_attention_heads",
            "num_key_value_heads", "head_dim", "tie_word_embeddings", "num_local_experts", "num_experts")
    return {"model_type": cfg.model_type, "dtype": str(getattr(cfg, "torch_dtype", None) or "").replace("torch.", ""),
            **{k: getattr(text, k, None) for k in keys}}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--model", required=True, help="Hugging Face model id or local folder with the tokenizer")
    ap.add_argument("--max-length", type=int, required=True, help="tokens per row; longer rows are cut")
    ap.add_argument("--ws", default="novibes", help="workspace folder (default: %(default)s)")
    args = ap.parse_args()
    from transformers import AutoTokenizer, GenerationConfig

    tok = AutoTokenizer.from_pretrained(args.model)
    if not tok.is_fast:
        sys.exit("render: this tokenizer has no fast version, so token offsets are unknown")
    if not tok.chat_template:
        sys.exit("render: this tokenizer has no chat template; use the model's chat or instruct version")
    stops = {tok.eos_token_id} - {None}
    try:  # chat models often stop on an end-of-turn token listed only in generation_config.json
        eos = GenerationConfig.from_pretrained(args.model).eos_token_id
        stops |= set(eos if isinstance(eos, list) else [eos]) - {None}
    except (OSError, ValueError):
        pass
    out = Path(args.ws) / P.STAGE
    lengths = []
    for split in ("train", "valid"):
        src = out / "messages" / f"{split}.jsonl"
        if not src.exists():
            continue
        dest = out / "render" / f"{split}.jsonl"
        dest.parent.mkdir(parents=True, exist_ok=True)
        with open(dest, "w", encoding="utf-8", newline="\n") as f:  # one row at a time: rendered rows are big
            for i, msgs in enumerate(m["messages"] for m in P.lines(src)):
                try:
                    text = tok.apply_chat_template(msgs, tokenize=False)
                except Exception as e:  # a Jinja error raised by the template itself
                    sys.exit(f"render: the chat template refused {split} row {i}: {e}. If it says the system role "
                             "is not supported, rerun convert.py with --merge-system.")
                enc = tok(text, add_special_tokens=False, return_offsets_mapping=True)
                ids, offs = enc["input_ids"], [list(o) for o in enc["offset_mapping"]]
                labels = P.labels(text, ids, offs, msgs, stops)
                n = args.max_length
                f.write(json.dumps({"row": i, "messages_sha256": P.digest(msgs), "text": text, "input_ids": ids[:n],
                                    "labels": labels[:n], "offsets": offs[:n], "length": len(ids)},
                                   ensure_ascii=False) + "\n")
                lengths.append(len(ids))
    if not lengths:
        sys.exit(f"render: nothing to render in {(out / 'messages').as_posix()}; run convert.py --apply first")
    markers = {**tok.get_added_vocab(), **{t: tok.convert_tokens_to_ids(t) for t in tok.all_special_tokens}}
    (out / "render.json").write_text(json.dumps({
        "tokenizer": args.model, "tokenizer_sha256": sha(tok.backend_tokenizer.to_str()),
        "chat_template_sha256": sha(json.dumps(tok.chat_template, sort_keys=True)), "bos_id": tok.bos_token_id, "stop_ids": sorted(stops),
        "max_length": args.max_length, "markers": markers, "model": size(args.model)}, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    s = sorted(lengths)
    pct = {q: s[min(len(s) - 1, int(q * len(s)))] for q in (0.5, 0.95, 0.99)}
    print(f"render: {len(s)} rows; tokens p50 {pct[0.5]}, p95 {pct[0.95]}, p99 {pct[0.99]}, max {s[-1]}; "
          f"{sum(n > args.max_length for n in s)} longer than --max-length {args.max_length}")
    print("next: python scripts/preflight.py (in this skill)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
