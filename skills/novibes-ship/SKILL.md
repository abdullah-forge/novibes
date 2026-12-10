---
name: novibes-ship
description: Exports a model that Reviewer 2 ruled SHIP and proves the export is the same model. Fine-tunes - checks that the LoRA adapter was merged into a 16-bit base (never a 4-bit one), reads the GGUF header without loading weights (quantization, chat template, stop and BOS ids must match training), answers the valid conversations with the merged model and the GGUF and refuses an export that loses more than 0.03 of the metric, gates the base model's license, and writes an Ollama Modelfile. Tabular models - a skops file whose valid predictions, calibration and threshold match the approved model and that loads without trusting custom code. Both get a MODEL_CARD.md in which every number comes from a receipt. Use after a SHIP verdict, or when the user asks to export or save the approved model, merge a LoRA, convert to GGUF, quantize to Q4_K_M, run the model in Ollama or llama.cpp, check that a quantized model still works, or write a model card. Not for serving infrastructure or uploading for the user.
license: MIT
compatibility: Python 3.10+ standard library only, no network. The merge and the answers run the fine-tune trainer on the GPU machine; the GGUF is made with llama.cpp and answered through llama-cpp-python. A tabular export runs the user's training code, which needs skops.
---

# novibes-ship: the export is the model the verdict approved

`ship.py` (fine-tunes, steps 1-3) and `tabular.py` (tabular models, step 4) check an export and write the card. Both need a passing verdict receipt, so a model ruled DON'T SHIP or INCONCLUSIVE cannot ship: they exit 3. For a fine-tune, the Colab notebook from `novibes-ft-plan` makes the export and runs `ship.py`; on the user's own GPU machine, run the same commands.

Run the commands from the user's project root; script paths are relative to this skill's folder.

## 1. Ask

1. **"What license does the base model have?"** Read it from the model's page with the user (for example `apache-2.0` for Qwen2.5-1.5B-Instruct). Never guess it.
2. **"Is this for commercial use or research?"** A non-commercial or research license fails `license_allows_use`; waive it only with the user's own answer as the reason.

## 2. Make the export (GPU machine)

```bash
python <novibes-ft-run>/templates/train.py --merge novibes/10-ship/merged
python llama.cpp/convert_hf_to_gguf.py novibes/10-ship/merged --outfile novibes/10-ship/model-f16.gguf --outtype f16
llama.cpp/build/bin/llama-quantize novibes/10-ship/model-f16.gguf novibes/10-ship/model-Q4_K_M.gguf Q4_K_M
```

It needs a llama.cpp checkout with `llama-quantize` built, `sentencepiece`, and `llama-cpp-python` to answer with the GGUF (see Limits for what not to install). Ask before installing them.

## 3. Check and write the card

```bash
python scripts/ship.py --python python --merged novibes/10-ship/merged --gguf novibes/10-ship/model-Q4_K_M.gguf --license apache-2.0
python scripts/ship.py ... --apply
```

| Gate | Fails when | Usual fix | Waivable |
|---|---|---|---|
| `merged_into_16bit_base` | the merged model has a quantization config or no 16-bit dtype | merge with `train.py --merge` | no |
| `gguf_matches_render` | the GGUF is another quantization, has no or another chat template, or its end-of-text or BOS id is not the trained one | convert the merged folder again; keep the tokenizer files it saved | no |
| `merge_keeps_score` | the merged model scores more than 0.03 below the adapter on valid | merge again from the run's adapter | yes |
| `gguf_keeps_score` | the GGUF scores more than 0.03 below the merged model | a bigger quantization (`--quant Q5_K_M`, `Q8_0`); check the template | yes |
| `license_allows_use` | the license is non-commercial or research-only, or unknown to the check | the user's stated use as the waiver reason | yes |
| `referee_locked` | a test or grader changed after the verdict without a logged unlock and lock | put it back, or unlock with the reason, lock, and rerun the verdict | no |

`scripts/gguf.py FILE` prints a GGUF's metadata on its own, without loading weights.

The card (`10-ship/MODEL_CARD.md`) has the test and valid scores with their intervals, the base model's scores, the merged and GGUF scores, training settings and minutes, data counts, every waiver from every stage, and each stage's receipt hash. Show it to the user. Do not add numbers to it by hand; check any README or post with novibes-verdict's `scripts/claims.py`.

| Exit | Meaning | Do |
|---|---|---|
| 0 | Dry run: every gate passes | Run with `--apply` |
| 0 | `--apply`: card, Modelfile and receipt written | Show the card; publishing is the user's step |
| 1 | A gate failed | See the table above |
| 2 | The merged folder or GGUF is missing or unreadable, a bad option | Make the export first |
| 3 | The verdict is missing, not SHIP, or stale | Rerun the stage named in the message |

## 4. Tabular models: `scripts/tabular.py`

The training code the verdict attacked makes the export. The ladder template from `novibes-tabular` has the mode; it needs `skops` in the training environment (ask before installing it):

```bash
python ladder.py --export novibes/10-ship
python scripts/tabular.py --python .venv/bin/python
python scripts/tabular.py --python .venv/bin/python --apply --name churn-v1
```

`--export DIR` refits the chosen rung on all of train with every seed, as the verdict did, and saves `model.skops` with `model.json` beside it: columns, classes, the frozen calibrator and threshold, and the types the file asks a loader to trust. It refuses to save a model that needs anything but classes from scikit-learn, numpy and scipy, plus `functools.partial` and `sklearn.utils.validation.check_array`, which a gradient-boosting model needs. The check also calls `--predict DIR SCORE OUT` (the template has it), which loads the export trusting only those (never another function: `builtins.exec` in a file would run code; a `partial` around one lists that function too), and writes `row,pred` and, for a binary task, `calibrated,act`. A user's own training code needs both modes, added before the verdict; its `model.json` must hold `format` (skops), `file`, `task`, `target`, `rung`, `positive`, `numeric`, `categorical`, `seeds`, `calibration`, `threshold` and `untrusted_types`.

| Gate | Fails when | Usual fix | Waivable |
|---|---|---|---|
| `export_matches_approved` | on valid, the export's predictions differ from the approved rung refit on train by more than 1e-6 (any label, multiclass), or it is another rung | export again with the code the verdict attacked, unchanged | no |
| `export_keeps_valid_score` | its valid score is not the verdict card's | the same | no |
| `export_loads_safely` | the file is not skops, or `model.json` lists a type to trust outside scikit-learn, numpy and scipy, besides the two names above (custom code would run on load) | keep functions and custom classes out of the saved model | no |
| `calibration_matches` | binary: its calibrated probabilities or decisions differ from the frozen calibrator and threshold | export again; never recalibrate after the verdict | no |
| `referee_locked` | as for fine-tunes | | no |

The card (`10-ship/MODEL_CARD.md`) has the test, dummy, valid and CV scores with their intervals, the export's valid score, the decision threshold with its test precision, recall and cost, the features, row counts, waivers, each stage's receipt hash and the predict command. The exit codes are the same as `ship.py`'s.

## Limits

- Tabular export is skops only; ONNX is not checked yet. Load a skops file with the scikit-learn version that saved it (recorded in `model.json`): another version may predict differently.
- The merge and the merged model's answers load the 16-bit base. On a 16 GB T4, a model above about 6B parameters spills to CPU RAM: slower, and free Colab's 12.7 GB of RAM ends it near 8B.
- The GGUF answers through llama-cpp-python with the chat template stored in the GGUF; other runtimes (Ollama) may render it their own way. With the notebook's CPU build, 100 answers take about 15 minutes for a 1.7B model. A prompt longer than twice the trained length gets no answer and scores 0.
- Do not install llama.cpp's `requirements-convert_hf_to_gguf.txt` into the training environment: it pins a CPU-only PyTorch. The converter needs only `sentencepiece` there; it uses the checkout's own `gguf-py`.

## Safety

- No network and no upload. `ollama create` and a Hugging Face Hub upload are the user's own steps, with their own account.
- The trainer and llama.cpp run as argument lists, never through a shell.
