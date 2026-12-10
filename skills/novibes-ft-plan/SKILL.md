---
name: novibes-ft-plan
description: Plans a LoRA or QLoRA fine-tune for the GPU that will actually train it, before any GPU time is spent. Reads the model's size and the rendered rows from novibes-sft-data, estimates memory part by part (weights, adapter and optimizer, activations, logits), picks LoRA or QLoRA, the batch size, gradient accumulation, steps and evals, uses bfloat16 only on SM80 or newer, puts a wall-clock and dollar cap on the run and writes every setting to plan.json so no library default is left. Packs the project for a free Colab T4 when asked. Use after novibes-sft-data, or when the user asks whether a model fits their GPU, which batch size or LoRA settings to use, bf16 or fp16 on a T4, how to fine-tune on free Colab or Kaggle, or how long and how much a fine-tune will take. Not for tabular models, inference-only serving, or full fine-tuning of every weight.
license: MIT
compatibility: Python 3.10+ standard library only, no network. Needs a passing novibes-sft-data receipt whose render.json records the model's config (render.py of this version).
---

# novibes-ft-plan: every training setting decided, sized and capped

`plan.py` turns the rendered data and a GPU into `plan.json`, the only settings file the trainer (`novibes-ft-run`) reads. It needs a passing `05L-sft-data` receipt; without one it exits 3.

Run the commands from the user's project root; script paths are relative to this skill's folder.

## 1. Ask where it will train

**"Which GPU will train this?"** Most people use a free Colab or Kaggle T4.

| Answer | Option |
|---|---|
| Free Colab or Kaggle T4 (16 GB, no bf16) | `--gpu t4` |
| Colab Pro L4, or an A100 40 or 80 GB | `--gpu l4`, `--gpu a100-40`, `--gpu a100-80` |
| Their own NVIDIA machine | run novibes-start's `scripts/probe.py` there, save its JSON, pass `--hardware FILE` |
| A Mac | not yet: mlx-lm training comes later. Plan for a Colab T4 |
| No GPU at all | plan for a Colab T4; this machine cannot fine-tune |

Never state GPU memory from memory: the profiles above are what those cards report, and the trainer re-checks the live GPU and refuses to start on a weaker one.

## 2. Plan

```bash
python scripts/plan.py --gpu t4                    # dry run: settings, memory estimate, gates
python scripts/plan.py --gpu t4 --apply            # writes 06L-ft-plan/plan.json and the receipt
```

It prints the parameter count, the chosen settings and each gate. Show the user the memory line: it splits the estimate into weights, adapter and optimizer, activations and logits, so they see what to cut.

How settings are chosen:
- **Method:** LoRA on 16-bit weights when that fits at batch 1, else QLoRA (4-bit weights).
- **Batch:** the largest of 8, 4, 2, 1 whose estimate stays under 85% of free memory; gradient accumulation brings the effective batch to 16.
- **dtype:** bfloat16 on SM80 or newer (A100, L4), float16 below (T4). Attention is PyTorch sdpa; FlashAttention-2 is not used.
- **Length:** `max_length` is the one the rows were rendered with. Change it by rendering again, never here.
- **Epochs:** 3 under 2,000 rows, 2 under 20,000, else 1. Learning rate 2e-4 with 3% warmup and cosine decay, LoRA r 16 on every linear layer.

Change a setting with `--set KEY=VALUE` (repeat it): `method`, `dtype`, `epochs`, `lr`, `lora_r`, `effective_batch`, `eval_every`, `eval_rows`, `seed`, `max_minutes`, `max_usd`, `usd_per_hour`, `hang_minutes` (how long the trainer may write nothing before it is killed; raise it for a big model's first download). Say what you changed and why; plan.json records every `--set`.

| Gate | Fails when | Usual fix |
|---|---|---|
| `trains_on_a_gpu` | the target has no NVIDIA GPU with known memory and compute capability | `--gpu t4` or a probe from the training machine |
| `fits_in_vram` | the estimate at batch 1 is over 85% of free memory | `--set method=qlora`, render with a smaller `--max-length`, a smaller model, a bigger GPU |
| `dtype_matches_gpu` | bfloat16 on a GPU older than SM80 | leave dtype alone: float16 on a T4 |
| `budget_capped` | no wall-clock cap, or a paid GPU without `max_usd` | `--set max_minutes=120`, `--set usd_per_hour=1.2 --set max_usd=5` |
| `enough_steps` | under 20 optimizer steps or under 3 evals: the run would show nothing | `--set effective_batch=4`, more epochs, `--set eval_every=N` |

The memory estimate is a rule of thumb (within about 20%). The smoke test in `novibes-ft-run` measures the real peak on the longest rows before the full run starts.

## 3. Get it to the GPU

On the user's own GPU machine, go on to `novibes-ft-run` there. For Colab:

```bash
python scripts/plan.py --gpu t4 --apply --colab
```

It writes `novibes-colab.zip` (the project folder with its data and workspace, plus the novibes skills) and `novibes-colab.ipynb` next to the workspace. The workspace key that opens the sealed test set is never in the zip.

**Ask before you suggest uploading:** "This zip holds your data. Uploading it to Google Colab sends it to Google. OK?" Then tell the user: open colab.research.google.com, upload the notebook, pick a T4 runtime, run the cells in order. The notebook runs the smoke test and the training run (`novibes-ft-run`), asks for the key file only for the verdict (`novibes-verdict`), exports a GGUF (`novibes-ship`) and downloads the workspace at the end. Unzip the download over the local project so the receipts continue here.

| Exit | Meaning | Do |
|---|---|---|
| 0 | Dry run: every gate passes | Run with `--apply` |
| 0 | `--apply`: plan written, status pass | Next: `novibes-ft-run` on the GPU machine |
| 1 | A gate failed | See the table above |
| 2 | Bad `--set` or `--hardware`, or render.json without the model's config | Fix the option, or render again with this version |
| 3 | The sft-data receipt is missing, failed or stale | Rerun the stage named in the message |

## Limits

- One engine: a plain PyTorch loop with transformers and PEFT (QLoRA via bitsandbytes). Unsloth and Apple's mlx-lm come later.
- Dense decoder models only: mixture-of-experts models are refused because their memory is not sized here.
- One GPU. Multi-GPU and full fine-tuning are out of scope.

## Safety

- No network. The zip is written locally; uploading it is the user's choice.
- The workspace key stays in `~/.novibes/keys` (or `$NOVIBES_KEYS`) and is never packed.
