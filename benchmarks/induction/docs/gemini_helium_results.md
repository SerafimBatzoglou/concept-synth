# Gemini Helium — Challenge100, holdouts v2

Gemini Helium passed training on 84 tasks. On 67 of those tasks, the same
formula passed all five frozen holdout worlds. Only training passes qualified
for holdout evaluation. The percentages on the [leaderboards](leaderboard.md)
use all tasks in each set as the denominator.

| Set | Strictly evaluable | Training pass | Holdout-v2 pass |
| --- | ---: | ---: | ---: |
| Challenge100 | 100/100 | 84/100 | 67/100 |
| Challenge64 | 64/64 | 54/64 | 39/64 |
| New36 | 36/36 | 30/36 | 28/36 |

All 100 first attempts used `gemini-helium` on the Google Gemini Interactions
API, Flex tier, with XHIGH thinking. The output budget included thinking and
was 1,048,576 tokens minus the counted prompt length. Eight responses used
that entire budget for thinking and returned no visible answer. Each received
one HIGH retry with the same prompt and token budget. All eight retries
produced strictly evaluable formulas, but none passed training.

The combined result retains the first evaluable formula for each task,
including incorrect answers. No answer needed normalization or symbolic
repair. The 108 Flex requests used 37,974,989 output tokens, including
37,965,900 thinking tokens and 9,089 visible tokens.

The [per-task scores and attempt history](../eval/gemini_helium_challenge100_holdout_v2.json)
and [extracted formulas](../predictions/gemini_helium_challenge100_predictions_v2.jsonl.gz)
come from verified stored results. Publication involved no model calls or
rescoring. Raw responses and private reasoning are excluded.
