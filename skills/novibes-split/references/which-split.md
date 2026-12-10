# Which split

The test set must look like the data the model meets after deployment. Pick the split from how the model will be used, never from which split gives the best score.

## Questions for the user

1. **"When the model runs, will it see people or things it was trained on?"** Same customers next month: time. New customers, new patients, new users: group.
2. **"Does the future matter?"** Anything that predicts a later moment (churn, demand, default, fraud) needs train to end before test starts. Otherwise the model learns from the future it is asked to predict.
3. **"Can one person or thing have many rows?"** Customer-months, patient visits, the turns of one conversation, several photos of one product. Rows of one entity are near copies: if some are in train and some in test, the score measures memory.

## Common cases

| Data | Split | Why |
|---|---|---|
| Customer-months, predict next month's churn for current customers | `--by time`, waive `no_shared_entities` ("the model scores known customers each month") | Deployment sees the same customers in a new month |
| Customer-months, model will score new sign-ups | `--by group`, waive `time_order` if it fails ("the model scores new customers, any month") | Deployment sees customers never seen in training |
| Patient visits, diagnose a new patient | `--by group` on the patient ID | Visits of one patient share everything but the label |
| Daily sales, forecast next weeks | `--by time` | The future must not train the model |
| Chat conversations for fine-tuning | `--by group` on the conversation ID (the brief's `entity_key`) | The turns of one chat repeat each other |
| One row per independent item, no time | `--by random` (stratified by class) | Nothing to leak through |

## What each gate protects against

| Gate | The leak it stops |
|---|---|
| `no_shared_entities` | The model memorises a customer from train and "predicts" them in test |
| `time_order` | Training on rows after the test period: the model knows the future |
| `no_exact_twins` | A test row whose features equal a train row: the score measures lookup, not learning |
| `few_near_twins` | Near-copied text (templates, copy-paste, the same answer with a typo) across the split |
| `time_complete` | Rows a time split cannot place |
| `splits_not_empty` | A test or train set with nothing in it |

## Waiver reasons

A waiver is a decision about deployment, written by the user. Good reasons:
- "The model scores the same customers every month; seen customers are the real case."
- "Plans and regions are coarse categories; identical feature rows are normal here and the label differs."
- "These are standard support answers; deployment will see the same templates."

Not reasons:
- "The gate failed." / "To make it pass." / "The score is better this way."
- Anything the agent wrote without asking the user.

## When the shares look wrong

Entities and time steps are never cut. With six months of data, test is one month (about 17%), not exactly 15%. With one very large customer, that customer goes to train. If a split comes out empty, lower `--test` or `--valid`, or use a finer time column.
