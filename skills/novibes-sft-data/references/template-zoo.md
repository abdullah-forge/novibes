# Template Zoo: eight ways chat data breaks a fine-tune silently

None of these raise an error. Training runs, the loss goes down, and the model comes out worse. Each one is
a planted defect in `tests/selftest.py`, and preflight refuses each one. The samples below use a Llama-3-style
template; `[[...]]` marks the tokens the loss is computed on.

A correct row looks like this:

```
<|begin_of_text|><|start_header_id|>user<|end_header_id|>

How do I reset my password?<|eot_id|><|start_header_id|>assistant<|end_header_id|>

[[Open Settings, then Security, and tap Reset password.<|eot_id|>]]
```

Only the answer and the stop token after it are trained. The model learns what to say and when to stop.

## 1. Doubled BOS (`one_bos`)

```
<|begin_of_text|><|begin_of_text|><|start_header_id|>user ...
```

The template already writes BOS, and tokenizing its text with `add_special_tokens=True` adds another. The model
trains on a start it never sees at inference. Fix: tokenize templated text with `add_special_tokens=False`
(render.py does).

## 2. Missing EOS (`eos_labelled`)

```
... assistant<|end_header_id|>

[[Open Settings, then Security, and tap Reset password.]]
```

No stop token after the answer, so the model never learns to stop: it keeps writing, often a fake next user
turn. Common causes: a base model's tokenizer whose EOS is not the chat template's end-of-turn token, or a
template that ends turns with a token the model does not treat as a stop. Fix: render with the chat model's
own tokenizer; render.py also counts the end-of-turn ids in `generation_config.json` as stops.

## 3. Masked EOS (`eos_labelled`)

```
[[Open Settings, then Security, and tap Reset password.]]<|eot_id|>
```

The stop token is there but has label -100. Classic cause: the pad token is the EOS token, and a collator
masks every pad id, which masks the real EOS too. Same symptom as a missing EOS. Fix: mask padding by position,
never by id.

## 4. Prompt tokens trained (`assistant_only_loss`)

```
[[<|begin_of_text|><|start_header_id|>user<|end_header_id|>

How do I reset my password?<|eot_id|> ... tap Reset password.<|eot_id|>]]
```

The model spends its capacity learning to write the user's side and the template markers, and learns to
continue past its own answer into a new user turn. Fix: labels only on assistant answers (render.py).

Shifted labels are a variant: `labels[i] = input_ids[i+1]`. Trainers shift labels themselves, so shifting
them beforehand trains every token to predict the one two places ahead. Preflight reports it separately.

## 5. More than 1% truncated (`truncated_under_1pct`)

Rows longer than `--max-length` are cut at the end, which is where the answer is. A cut answer has no stop
token and teaches the model to end mid-sentence. Fix: raise `--max-length` (render.py prints percentiles),
or shorten or drop the longest rows upstream. Waive only with a reason the user gives.

## 6. Answer cut away completely (`every_row_trains`)

```
<|begin_of_text|> ... a very long pasted log ... <<cut at max_length: 812 more tokens>>
```

The whole answer is past the cut, so the row trains nothing. It still costs GPU time and, in some trainers,
divides by zero or turns the loss into NaN. Fix as in 5.

## 7. Template from another model (`markers_are_single_tokens`)

```
<|im_start|>user
How do I reset my password?<|im_end|>
```

rendered with a Llama tokenizer: `<|im_start|>` is not a token there, so it becomes several ordinary pieces
of text. The model learns a made-up format that no inference server will send it.
It happens when a template is copied from another model's card, or when the base tokenizer is paired with
an adapter trained on another family. Fix: use the tokenizer of the exact model you fine-tune.

A dropped system prompt is a related defect (`every_message_rendered`): some templates silently ignore
the system role, so rows train without the instructions you think they have. Fix: `convert.py --merge-system`.

## 8. Benchmark contamination (`no_eval_overlap`)

A training row contains a benchmark question word for word. The model memorises it, and the benchmark score
measures memory, not skill. Preflight looks for any run of 13 words shared with a benchmark item, after
normalising case, full-width characters and Urdu letter forms. Fix: drop those rows (`--drop-contaminated`,
with the user's consent) and say so when reporting the score.

## What preflight does not catch

- Paraphrased benchmark items (only copied 13-word runs are found).
- A template that is right for the tokenizer but wrong for your inference server. Serve with the same
  template the receipt names (`chat_template_sha256`).
- Bad answers. Preflight checks the tokens, not whether the answers are good.
