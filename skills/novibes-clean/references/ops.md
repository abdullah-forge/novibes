# rules.json reference

```json
{"input": "churn.csv", "encoding": "utf-8-sig", "steps": [...], "keep_values": [...]}
```

| Key | Meaning |
|---|---|
| `input` | The raw file to clean: one of the brief's `data` files. Default: the audit's main file. |
| `encoding` | Optional. The file's text encoding when it is not UTF-8, e.g. `cp1252` or `latin-1`. |
| `steps` | The program. Steps run top to bottom, each on the result of the one before. |
| `keep_values` | `[{"column": ..., "value": ..., "reason": ...}]`: values the audit flagged as sentinels that are real. |

A typical order: `drop_columns`, `trim`, `null_sentinels`, `replace`, `cast`, `join`, `drop_rows`, `dedupe`.

## Ops

Cells are compared as text: an empty cell is empty, `true`/`false` for booleans.

### trim
`{"op": "trim", "columns": [...]}`
Strips leading and trailing spaces. A cell that becomes empty is set to empty (null).

### null_sentinels
`{"op": "null_sentinels", "columns": [...], "values": ["-999", "N/A"], "reason": ...}`
A cell whose text equals one of `values` becomes empty. `values` are texts. On the target column it needs a decision.

### replace
`{"op": "replace", "column": ..., "map": {"Basic": "basic"}, "reason": ...}`
Exact whole-cell match. On the target column it needs a decision.

### cast
`{"op": "cast", "column": ..., "to": "int" | "float" | "bool" | "date", "format": ..., "on_fail": "quarantine", "allow_leading_zeros": true}`
- **int, float**: plain decimals only (`-12`, `3.5`, `1e3`). No thousands separators, currency, spaces, `nan` or `inf`. `3.0` is not an int.
- **bool**: true/false, yes/no, y/n, t/f, any case.
- **date**: needs `format`, one strptime format (`"%d/%m/%Y"`) or a list tried in order. Written as ISO `YYYY-MM-DD`, or with the time when the format has one. Time zones are converted to UTC.
- Refuses when any value does not parse. With `"on_fail": "quarantine"` those rows move to the quarantine instead.
- Refuses int and float casts on values with leading zeros unless `"allow_leading_zeros": true`.
- Refuses a format containing `CHOOSE`: the placeholder `--init` writes for ambiguous dates.

### dedupe
`{"op": "dedupe"}`
Drops exact duplicate rows (all current columns equal), keeping the first. Each dropped row names the row it duplicates.

### drop_columns
`{"op": "drop_columns", "columns": [...], "reason": ...}`
Never drops the target.

### drop_rows (needs a decision)
`{"op": "drop_rows", "where": {"column": ..., "op": ">", "value": 5}, "reason": ..., "decision": "D1"}`
`op` is one of `==`, `!=`, `>`, `>=`, `<`, `<=`, `is_null`.
- A numeric `value` compares numbers. For `>`, `>=`, `<` and `<=`, a text value that reads as a number (`"5"`) does too.
- Any other text compares as text, so ISO dates (`"2026-03-01"`) order correctly.
- Empty cells never match, except with `is_null`.

### scale
`{"op": "scale", "column": ..., "factor": 0.01, "where": {"column": "source", "equals": "eu"}, "reason": ...}`
Multiplies numbers, optionally only where another column equals a value (cents to dollars for one source). Refuses a non-number. On the target column it needs a decision.

### join
`{"op": "join", "file": "accounts.csv", "on": "customer_id", "how": "left" | "inner", "columns": [...], "encoding": ...}`
- `file` must be one of the brief's `data` files.
- Brings in all other columns of `file`, or only `columns`.
- Refuses when the key repeats in `file` (the join would duplicate rows), when no row matches (check the key's type and spelling in both files), when `file` has malformed records, and when a brought-in column already exists.
- `left` keeps unmatched rows with empty new columns. `inner` drops them, and then it needs a decision.

## Decisions

A step that needs a decision runs only when `"decision"` names a key in `novibes/02-clean/answers.json` with a non-empty answer: the user's own words.

```json
{"D1": "tickets above 5 are internal test accounts", "D2": "drop customers without an account row"}
```
