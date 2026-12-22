# Claude Opus 5.6 — Challenge100, holdouts v2

Claude Opus 5.6 passed all five frozen holdout worlds on **91 of 100 tasks**.
The first attempts contributed 71 passes. Retrying only responses that hit
the token cap without an evaluable answer added 20 more.

| Set | Strictly evaluable | Training pass | Holdout-v2 pass |
| --- | ---: | ---: | ---: |
| Challenge100 | 100/100 | 94/100 | 91/100 |
| Challenge64 | 64/64 | 61/64 | 58/64 |
| New36 | 36/36 | 33/36 | 33/36 |

## Attempts and selection

| Thinking effort | Requests | New evaluable answers | New training passes | New holdout passes |
| --- | ---: | ---: | ---: | ---: |
| MAX | 100 | 72 | 72 | 71 |
| XHIGH | 28 | 25 | 22 | 20 |
| HIGH | 3 | 3 | 0 | 0 |

Each task kept its first evaluable formula, even if incorrect. Only training
passes advanced to holdout testing. No answers required normalization or
symbolic repair. Both [leaderboards](leaderboard.md) use all tasks in each
set as the denominator.

All attempts used `claude-opus-5-6` with adaptive thinking, the same prompt
per task, no tools, and a 128,000-token output cap including thinking. All
100 originals, the two XHIGH pilot retries, and the three HIGH retries used
the standard Anthropic Messages API. The other 26 XHIGH retries ran in one
Anthropic Message Batch.

The 131 attempts used 867,915 input tokens and 9,037,785 output tokens.
Output includes thinking once and counts all capped attempts.

The [per-task scores and attempt histories](../eval/opus56_challenge100_holdout_v2.json)
and [extracted formulas](../predictions/opus56_challenge100_predictions_v2.jsonl.gz)
are copies of verified results. Publication required no model calls or
rescoring. Raw responses and private reasoning are excluded.
