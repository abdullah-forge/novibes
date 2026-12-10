# Recognizers

What `scrub.py` detects, in the order it looks. An earlier kind claims its text first, so a card number is never also read as an Aadhaar number. Urdu and Arabic-Indic digits are read as ASCII digits before matching. The column with role `time` is not scanned.

When a match fails its check, the search moves on by one character, so `05 Jan 2026 4111 1111 1111 1111` still finds the card after the year. An IBAN that fails is checked again without its last group, so the word after it (`... 6702 PKR`) is not taken as part of it.

| Kind | Matches | Check | Example (fake or documented test value) |
|---|---|---|---|
| `secret` | A private key block (`-----BEGIN ... PRIVATE KEY-----`, to its END line or the end of the cell) | none | |
| `secret` | API tokens: AWS (`AKIA`, `ASIA`), GitHub (`ghp_`, `gho_`, `ghu_`, `ghs_`, `ghr_`, `github_pat_`), OpenAI and Anthropic (`sk-`, `sk-proj-`, `sk-ant-`), Stripe live keys, Slack (`xoxb-` and others), Google (`AIza`), Hugging Face (`hf_`), JSON Web Tokens (`eyJ...`) | none | `AKIAIOSFODNN7EXAMPLE` (AWS docs) |
| `email` | `name@domain.tld` | none | `ali.khan@example.com` |
| `iban` | Two letters, two digits, 11 to 30 letters or digits, unspaced or in groups of four | mod-97 | `GB82 WEST 1234 5698 7654 32` |
| `cnic` | Pakistani CNIC `NNNNN-NNNNNNN-N`, first digit 1 to 7 | none (the dashes are the signal) | `12345-1234567-1` |
| `card` | 4-4-4-4 groups, Amex 4-6-5 groups, or 13 to 19 bare digits, first digit 2 to 6 | Luhn | `4111 1111 1111 1111` (Visa test card) |
| `aadhaar` | 12 digits, first 2 to 9, as `NNNN NNNN NNNN`, `NNNN-NNNN-NNNN` or bare | Verhoeff. Bare 12 digits also need the word Aadhaar, Aadhar or UID in the cell or column name | `9999 9999 9999` |
| `pan` | Indian PAN `AAAAA9999A` with a valid holder type (4th letter) | none | `ABCPE1234F` |
| `phone` | `+` and 8 to 15 digits (any country, spaces or dashes allowed), or a Pakistani mobile `03NN NNNNNNN` | none | `+92 300 1234567`, `+91 98765 43210`, `0300-1234567` |

## Near misses

A card, IBAN or Aadhaar shape that fails its check is a near miss: it is counted in the report and in `findings.jsonl` with action `left as is`, and the text stays. Most are order numbers, invoice references or typos. If the user says a column of near misses is personal anyway, drop or replace that column in `novibes-clean`.

## Pseudonyms

`[KIND_<12 letters>]`, from an HMAC of the kind and a canonical form of the value. Letters only, so a rescan never reads a pseudonym as a card, phone or Aadhaar number.

| Kind | Canonical form | So these match |
|---|---|---|
| `email` | lowercase | `Ali.Khan@Example.com` and `ali.khan@example.com` |
| `phone`, `cnic`, `aadhaar`, `card` | digits only, Urdu digits as ASCII | `0300-1234567`, `03001234567` and `۰۳۰۰۱۲۳۴۵۶۷` |
| `iban`, `pan`, `secret` | spaces removed | `GB82 WEST ...` and `GB82WEST...` |

Note: `+92 300 1234567` and `0300 1234567` are the same number written two ways; they get different pseudonyms.

## Not detected

- Names of people, street addresses, cities, dates of birth
- Personal details written in words ("my husband's account")
- Passport, driving licence and national IDs of other countries; bank account numbers that are not IBANs
- Phone numbers without `+` other than Pakistani mobiles (`98765 43210` alone is ambiguous)
- Secrets with no known prefix (a password in a note)

Read `sample.jsonl` with the user for these. A gap that matters for a dataset is a reason to drop or rewrite that column in `novibes-clean`.

## False positives

- A long numeric ID (13 to 19 digits, first digit 2 to 6) passes Luhn 1 time in 10 and is then replaced as a `card`. The same value always gets the same pseudonym, so the ID still joins and stays unique, but its format changes. The report lists card hits per column: card hits in an ID column are usually this.
- Any `+` followed by 8 to 15 digits is read as a phone number.
