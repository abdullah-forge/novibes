# Reviewer 2: what each attack asks, and what a failure usually means

Reviewer 2 assumes the score is wrong until the model survives the attacks. Each attack retrains the chosen model through its fit-predict mode on files the verdict prepares, and scores it on valid. Nothing here touches the test set; that opens once, at the end, only if every attack passes.

## The attacks

### Shuffled labels must fall to chance (`shuffled_labels_fall_to_chance`)

**Question:** if the training labels are noise, does the model still score?

The train labels are shuffled three ways and the model is retrained on each. Each score is compared with chance for those same predictions: the predictions shuffled against the valid labels. One shuffle can line up with the truth by luck (a model on a few coarse bins sometimes orders them right), so the gate fails only when every shuffle keeps half or more of the lift over the dummy. A real leak keeps it every time.

A failure means the model gets the labels from somewhere other than the training labels it was given. Usual causes:
- the code reads the valid or test file, or a file joined from it
- a feature built from the target over the whole dataset (target encoding, a churn flag from a later table)
- a cache: predictions or a fitted model saved from an earlier run and loaded again

This gate cannot be waived. Find the source and retrain.

### No single column carries the score (`no_single_column_carries_it`)

**Question:** does the score stand on one column?

Each feature is dropped in turn. If dropping one removes half or more of the lift over the dummy, that column carries the model. A strong honest feature can do that, and so can a post-outcome column (recorded after the outcome), an ID that encodes the label, or a timestamp that gives the answer away.

Only the user can say which it is. Ask: **"Is `<column>` known at the prediction moment, before the outcome happens?"** Use the prediction moment from the brief. If yes, waive with their answer as the reason. If no, drop it in `novibes-clean` and retrain.

### That column never saw the outcomes (`column_never_saw_outcomes`)

**Question:** was the column that carries the score made from the answers?

It is asked only when the attack above fires, and it needs an answer of its own. A credit score that a vendor fitted on these same applications is there before every decision, so the timing question gets an honest yes. It still leaks: for these rows it remembers the outcome, and for new applications it does not. The sealed test set cannot show the drop, because its rows were in the vendor's data too. In our own replay such a column took a model to 0.88 on the sealed test set and 0.56 on new rows.

Ask: **"How was `<column>` made? Did whatever made it already know the outcomes of these rows?"** Usual cases:
- a score from a vendor or an older model that was fitted on these rows
- an average or a rate of the target per customer, store or region, computed over the whole file
- a rating or a segment that people revised after they saw the result

If the answer is no, waive with it as the reason. If it is yes, or nobody knows, drop the column in `novibes-clean` and retrain. To keep such a score, measure it on rows whose outcomes came after it was made.

### The score holds when re-split (`holds_when_resplit`)

**Question:** does the score survive a split the model has not been fitted around?

Train and valid are pooled and cut the way the original split did not cut: by entity if it split by time or at random (whole customers held out), forward in time if it split by entity or at random (the latest 20% of rows held out). If valid's score is above the top of the re-split score's 95% interval, the model leans on what the split kept together: the same customers on both sides, or a period whose pattern does not last.

Report the re-split score as the honest one, or re-split the data with `novibes-split` by that cut and retrain. Waive only when the cut does not match how the model will be used (for example, it will only ever score existing customers), with that reason.

### The test set opened once (`test_opened_once`)

Counts every open of the test set since the split (`unseal.py`, earlier verdicts). Each look lets choices fit the test set. The card always states the count; a waiver records why, it does not hide it.

### Beats the dummy on test (`beats_dummy_on_test`)

After the attacks pass, the test set is decrypted in memory and the model, with its frozen calibrator and threshold, is scored next to a constant (the train base rate, mean or majority class). Each gets a 95% bootstrap interval that resamples whole entities. The model's interval must clear the dummy's.

## The ruling

| Ruling | When |
|---|---|
| SHIP | every gate passed |
| DON'T SHIP | an attack failed, or on test the model is no better than the constant |
| INCONCLUSIVE | the intervals overlap with the model ahead, or the test set was opened more than once |

The script computes the ruling. The agent reports it; it never upgrades INCONCLUSIVE to SHIP in prose.

## Telling the user

- Show the card as printed. Lead with the ruling and the honest test score with its interval.
- If a claimed number is struck out, say plainly that no measurement in the receipts backs it, and give the honest number next to it.
- Name the failed attack and its most likely cause from the lists above, then the one next step.
- Do not soften DON'T SHIP. A model that fails an attack today saves a worse surprise in production.

## Not covered

- Fine-tuned LLMs: base-versus-tuned comparisons, contamination checks and judge swaps come with the LLM track.
- Fairness across groups: per-slice numbers come from `novibes-calibrate`; what counts as fair is the user's call.
- Drift after launch: the verdict is a snapshot of this data.
