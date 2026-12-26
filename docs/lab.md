# Lab

The lab says what the model did inside while it served: which experts
NemoChonk's routed layers picked, and how the checks of its drafts ended. It only
observes, but for a [draft list](#a-draft-list) that you give it. Replies, `/status` and the
server's flags stay as they are, and a lab that fails answers an error while the
engine serves on.

- [Switch it on](#switch-it-on)
- [Calls](#calls)
- [Fields](#fields)
- [What is counted](#what-is-counted)
- [Drafts](#drafts)
- [A draft list](#a-draft-list)
- [Limits and cost](#limits-and-cost)

## Switch it on

The switch is in the server's environment:

| Variable | Meaning |
| --- | --- |
| `SPLASH_LAB=1` | Serves the calls below. Without it, or with another value, each answers `404`, and the engine keeps and measures nothing |
| `SPLASH_LAB_EXPERT_TRACE` | The expert trace's mode at the start: `off` (the default), `counts` or `tokens`. Another value is reported on the console and means `off` |
| `SPLASH_LAB_DRAFT_LIST` | A file with the tokens the built-in draft head can propose ([A draft list](#a-draft-list)) |

The mode holds for every engine a restart starts after it.

## Calls

A call takes the API key as every other does. Fields go into a JSON body, since
the server ignores query strings; an unknown field is a `400`.

| Call | Answer |
| --- | --- |
| `GET /v1/lab/experts/trace` | The mode |
| `POST /v1/lab/experts/trace` with `{"mode": "off"}`, `"counts"` or `"tokens"` | Sets the mode, from the engine's next command on. A request that runs at a change gets no counters |
| `GET /v1/lab/experts/requests` | The kept list: the last 64 requests that ended, the oldest first |
| `POST /v1/lab/experts/usage` with `{"request": "<reply id>"}` | One kept request's counters. `"latest"` names the one that ended last, with `"session": "<id>"` the last of that session |
| The same with `"tokens": {"from": 0, "count": 500}` | A page of that request's output tokens in place of its counters. `from` is 0 by default, `count` 2,000, which is also the most |
| `GET /v1/lab/experts/usage` | The totals |
| `POST /v1/lab/experts/reset` with `{}` | Sets the totals to zero. A request that runs then is left out of them; kept requests stay |
| `GET /v1/lab/drafts/usage` | How the checks of all drafts ended since the engine started ([Drafts](#drafts)) |
| `POST /v1/lab/drafts/usage` with `{"request": "<reply id>"}` | The same of one kept request, named as for the experts |

```sh
curl -s localhost:8000/v1/lab/experts/usage \
  -H 'Content-Type: application/json' -d '{"request": "latest"}'
```

Errors have the API's shape, with these codes:

| Status and code | When |
| --- | --- |
| `404 not_found` | The server runs without `SPLASH_LAB=1` |
| `404 request_not_kept` | No such request among the last 64 |
| `413 lab_too_large` | The answer would pass the 32 MiB of an engine frame |
| `501 lab_unsupported` | The model is of a family without a lab: every one but NemoChonk |
| `503 lab_no_memory` | The memory budget has no room for the trace. The mode stays as it was |
| `503 engine_busy`, `engine_recovering`, `runtime_unavailable` | The engine did not answer within 5 s, restarts, or failed. A mode that got no answer may still be in force: `GET` tells |

## Fields

Every answer on experts names the build and the mode:

| Field | Meaning |
| --- | --- |
| `build` | `{"model", "weights", "weights_bytes"}`: the served model's name, its weights file's name (the first one's, of several) and the bytes of all its files. Do not add up the counters of two builds |
| `mode` | The expert trace's mode now, not the one a request was counted in |
| `since` | When the totals began, in Unix seconds: the engine's last start or the last reset |

The kept list has them and `requests`, where each request has:

| Field | Meaning |
| --- | --- |
| `id` | The reply's own `id`, such as `chatcmpl-…`, `cmpl-…`, `resp_…` or `msg_…`; a scoring request's, whose answer has none, is bare |
| `session` | The request's `Session-Id` header, its first 256 characters, or `null` |
| `ended_at` | When it ended, in Unix seconds |
| `prompt_tokens`, `completion_tokens` | As in the reply's usage; the prompt's cached tokens are included |
| `counted` | Whether the engine counted its experts. `false` where the trace was off or changed while it ran, or its engine has been restarted since |
| `prompt_rows`, `generated_rows`, `replayed_rows` | The rows counted ([What is counted](#what-is-counted)); `null` where `counted` is `false` |

A request that failed is not listed; one that its client cancelled is.

One request's counters are `request`, with the fields above, and `prompt` and
`generated`, each `null` where `counted` is `false`, else:

| Field | Meaning |
| --- | --- |
| `counts` | 28 lists of 512 numbers, one list for each routed layer in the model's order: how often the layer picked each expert |
| `share` | The same shape: the sum of the router's weights for the expert, where one row's ten weights add up to 1 |

The totals have `prompt` and `generated` too, with `requests` (how many were
counted, those running included), `prompt_rows`, `generated_rows` and
`replayed_rows`.

A page of tokens is `request` and `tokens`, which is `null` for a request that
did not run in the mode `tokens`, else:

| Field | Meaning |
| --- | --- |
| `from`, `count` | The page: its first token's index in the output, and how many it holds |
| `available` | How many of the output's tokens the engine still has |
| `complete` | `false` where the memory limit left some out: the last ones, or all |
| `entries` | For each token its `index`, its id `token`, and `experts` and `share`: 28 lists of 10, the experts it picked (`null` for a pick of none) and their weights |

## What is counted

A row is one token's pass through the model. A routed layer picks ten experts
for a row, so in each layer `counts` add up to ten times the rows and `share` to
the rows.

- **Prompt rows** are the prompt's tokens that ran. Tokens read from the prefix
  cache did not run, and are not counted.
- **Generated rows** are the rows that read the reply's own tokens. The rows of
  rejected drafts are left out. A reply that ends by itself has a row for each
  of its tokens; one cut at its output limit has none for its last token. With
  stop strings the engine may run a few rows more than the reply shows.
- **Replayed rows** ran again because the request lost its place and came back.
  They are in no other count.
- Not counted: the draft head's own experts, and the warm-up.

## Drafts

A decode step drafts tokens, and the model checks them in the same step: it keeps
the first ones that are its own and drops the rest. With the lab on every check
is counted, whatever the trace's mode.

The totals have `build`, `since` (the engine's last start), `draft_list` and
`drafts`; one request's answer has `build`, `request` and `drafts`, which is
`null` where the engine has been restarted since.

`draft_list` says what the built-in draft head can propose, `null` where the
server runs without that head: `rows` (its base tokens), `changed` (how many
rows hold another token than their own number), `hash` (FNV-1a in 64 bits over
the rows' tokens in order, each as 4 bytes, the lowest first) and `ring_rows` (how
many other recent tokens it can propose too).

`drafts` has `head` (the built-in draft head), `lookup` (copies of earlier text)
and `model` (an external draft model), each with:

| Field | Meaning |
| --- | --- |
| `checks` | The drafts checked. A step without a draft has none |
| `drafted`, `accepted` | Their tokens, as in the reply's `timings.draft_n` and `draft_n_accepted` for a request that ended normally |
| `all_accepted` | 7 numbers: the drafts accepted whole, by their length from 1 |
| `rejected` | 7 numbers: the drafts whose first wrong token was at place 1 to 7 |
| `rejected_outside_list` | Those of `rejected` where the built-in head could not have proposed the model's token: it had no row for it. Zeros for `lookup` and `model` |
| `stopped` | 7 numbers: the drafts whose check ended at place 1 to 7 as the model's token ended the reply or its thinking there. That is no reject: the draft may have been right |
| `failed` | The checks without a usable result, whose requests failed |

## A draft list

The built-in draft head can propose 32,768 base tokens, the ids below that, and a
ring of the last 512 others the engine saw. `SPLASH_LAB_DRAFT_LIST` names a file
with other base tokens. The engine reads it at each start, only with
`SPLASH_LAB=1`. A list changes how many drafts are right, not the model's own
choice of a token.

The file has 32,768 lines, a token id each; line r is the token of row r, from 0.
Every id is below the vocabulary's size and listed once, and the first 1,000 rows
hold their own number, as they are the control tokens. The head passes on only the
best 4 of every 32 neighbouring rows, so tokens you keep should keep their rows.
With a file that breaks a rule, or that it cannot read, the engine does not start
and says why. So it does where it has no use for a list, as with an external
draft model. One line on the console tells the list's changes and hash.

`make BUILD=build/ring4096 DRAFT_RING_ROWS=4096` builds an engine with a ring of
4,096 tokens, the largest, in a folder of its own.

## Limits and cost

- The tokens of all kept requests share 64 MB, 1,124 bytes each. The requests
  that ended first lose theirs first; their counters stay.
- The trace holds two numbers of 4 bytes for each pick of a command: 9 MB with
  all experts in memory, and up to 37 MB where they are read from the SSD. The
  memory budget covers it. A request's counters take 0.46 MB in the engine, so 64
  of them 29 MB, outside that budget as the tokens are.
- The kernels write the same numbers to another place, so the GPU does no more.
  Adding a 4,096-row prefill chunk to the counters takes 0.6 ms of host time on
  an M5 Ultra, and a decode step's four rows 3 µs.
