---
name: novibes-ft-run
description: Runs the planned LoRA or QLoRA fine-tune and babysits it. First a smoke test trains one batch of the longest rows until it must be memorised, measuring peak memory and speed and projecting the full run against its time cap; only then the full run starts. A watcher stops the run on NaN, loss spikes, out-of-memory or a hang, applies at most two logged fixes (half batch with doubled accumulation, half learning rate, one retry), and the receipt is computed from the logged losses, never from the trainer's own word. Use after novibes-ft-plan, on the GPU machine or in the Colab notebook, or when the user asks to start, resume or watch a fine-tune, why the loss is NaN, why training ran out of memory, or whether a run actually learned. Not for tabular models, pretraining, multi-GPU or full fine-tuning.
license: MIT
compatibility: scripts/run.py and scripts/watch.py need Python 3.10+ standard library only. templates/train.py runs on an NVIDIA GPU with PyTorch, transformers 4.56+ and peft (bitsandbytes for QLoRA).
---

# novibes-ft-run: smoke test first, then a watched run

`run.py` starts `templates/train.py` twice: a smoke test, then the full run of `06L-ft-plan/plan.json`. It needs a passing plan receipt; without one it exits 3. It runs where the GPU is: the user's machine, or the cell in `novibes-colab.ipynb` that `novibes-ft-plan --colab` wrote.

Run the commands from the user's project root; script paths are relative to this skill's folder.

## 1. Before you start

- The training environment needs PyTorch with CUDA, `transformers` 4.56+, `peft`, and `bitsandbytes` for QLoRA. Ask before installing anything. On Colab they are installed by the notebook.
- The base model downloads on first use (several GB). Say so before the run.
- The run takes the plan's minutes. Do not start it on a laptop that will sleep.

## 2. Run

```bash
python scripts/run.py --python python            # smoke test, then the full run
python scripts/run.py --python python --smoke    # smoke test only
```

`--python` is the training environment's interpreter. `--trainer FILE` swaps in other training code with the same command-line contract (read `templates/train.py`'s docstring); the receipt hashes whichever file ran, and the verdict and export call that same file.

**The smoke test** trains one batch of the longest rows over and over. It must memorise them: the last 3 losses average at most half of the first 3. It measures the peak memory (compare it with the plan's estimate) and the seconds per step, and projects the full run's time from the mean row length. If the smoke test fails, the full run never starts.

**The full run** logs every step to `metrics.jsonl` and the valid loss at step 0 (the base model), every `eval_every` steps and at the end. It saves the LoRA adapter to `07L-ft-run/adapter/`.

**Bounded fixes**, each logged in `run.json` and the receipt, at most 2 in all:

| Event | Fix |
|---|---|
| Out of memory | half the batch, twice the accumulation: same effective batch |
| NaN loss or a loss spike (over 3x the median of the last 20 steps) | half the learning rate, once |
| No file written for the plan's `hang_minutes` (default 10) | kill and retry once |

Nothing else is changed automatically. Tell the user every fix that was applied.

## 3. Gates

| Gate | Fails when | Usual fix |
|---|---|---|
| `smoke_learned` | the smoke loss does not halve, or the smoke test crashed | read the trainer's error; a flat loss means labels never reach the loss: rerun novibes-sft-data |
| `projected_within_cap` | the projected run is longer than the cap | fewer epochs, a shorter max_length, or a bigger cap in novibes-ft-plan |
| `loss_finite` | a logged training loss is NaN or infinite | lower the learning rate in the plan; in float16, try QLoRA or a model trained in fp16 |
| `no_loss_spike` | a step's loss is over 3x the recent median | lower the learning rate; look for broken rows |
| `run_finished` | the run stopped before its last step (cap, crash, out of memory, hang) | see the status detail |
| `valid_loss_fell` | the final valid loss is not below the base model's | more steps, check the data; the fine-tune taught nothing that holds on valid |
| `within_budget` | the run outlived its cap | the trainer ignored the cap: use templates/train.py |

Report the smoke test's peak memory next to the plan's estimate, the base and final valid loss, and every fix.

| Exit | Meaning | Do |
|---|---|---|
| 0 | Every gate passed; adapter saved | Next: `novibes-verdict` (`scripts/llm.py`) |
| 1 | A gate failed | See the table above |
| 2 | Bad `--trainer` path | Fix the option |
| 3 | The plan receipt is missing, failed or stale | Rerun the stage named in the message |

## Limits

- One GPU, LoRA or QLoRA only, no packing, no resume from a checkpoint: a run that is cut off starts again.
- A falling valid loss is not a better model. The verdict compares base and tuned answers on valid and the test set.
- The trainer has not been run on a real GPU in this version's tests; its first real run is the T4 validation run.

## Safety

- run.py starts the trainer as an argument list, never through a shell, and kills only the process it started.
- Training reads only the render rows of novibes-sft-data, made from the split's train and valid files. Never the test set.
