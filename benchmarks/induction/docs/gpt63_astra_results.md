# GPT-6.3 Astra — Challenge100, holdouts v2

GPT-6.3 Astra produced a strictly evaluable formula and passed training on every
task. On 94 of the 100 tasks, the same formula passed all five frozen holdout
worlds. No formula needed normalization or symbolic repair.

| Set | Strictly evaluable | Training pass | Holdout-v2 pass |
| --- | ---: | ---: | ---: |
| Challenge100 | 100/100 | 100/100 | 94/100 |
| Challenge64 | 64/64 | 64/64 | 59/64 |
| New36 | 36/36 | 36/36 | 35/36 |

The ten-task paired pilot contributed eight holdout passes; the remaining 90
contributed 86. The combined result preserves the pilot scores. Each task used
the direct OpenAI Responses API with `gpt-6.3-astra`, MAX reasoning, and a
128,000-token output cap including reasoning. All 100 accepted generations ran
on Standard. Ten pilot Flex requests were rejected before acceptance; no task
had a second accepted generation. The remaining 90 ran with up to 50 workers.

Reported usage was 584,685 input tokens and 1,876,971 output tokens (2,461,656
total). The output count already includes 1,870,245 reasoning tokens.

The [per-task scores](../eval/gpt63_astra_challenge100_holdout_v2.json) and
[extracted formulas](../predictions/gpt63_astra_challenge100_predictions_v2.jsonl.gz)
are copies of verified results. No model request or rescoring was needed to
publish them. Raw responses and private reasoning are not included.
