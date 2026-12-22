# INDUCTION Challenge64 Leaderboard: Round 1 (Pre-Symbolic)

**Holdouts v2:** five worlds per task; only the three changed Challenge64 tasks re-evaluated. [Version details](challenge_holdouts_v2.md) · [v1 results](challenge64_round1_results_holdout_v1.md).

GPT-6.1 Terra used holdouts v2 from the start, Flex and bounded non-evaluable-only lower-effort retries. [Protocol and accounting](terra61_results.md).

Claude Haiku 5.5 used holdouts v2 from the start with bounded non-evaluable-only lower-effort retries. [Protocol and accounting](haiku55_results.md).

Inception Mercury 3 used holdouts v2 from the start and includes authorized non-evaluable-only retries and residual passes. [Protocol and accounting](mercury3_results.md).

Each configuration contributes one direct Round-1 formula per task. The release contains no symbolic repair or simplification outputs. Rows are ranked by Holdout Correct % over all problems, then Train Correct, Evaluable coverage, and model name.

| Model | Holdout Correct %<br>(all problems) | Train Correct | Evaluable | Formula Complexity<br>(AST mean/median) |
|---|---:|---:|---:|---:|
| GPT-6.2 Astra | 96.9% (62/64) | 64/64 (100.0%) | 64/64 | 16.7 / 18.0 |
| GPT-6.3 Astra | 92.2% (59/64) | 64/64 (100.0%) | 64/64 | 17.7 / 18.0 |
| Claude Opus 5.6 | 90.6% (58/64) | 61/64 (95.3%) | 64/64 | 17.7 / 18.0 |
| GPT-6 Astra | 87.5% (56/64) | 63/64 (98.4%) | 63/64 | 20.6 / 18.0 |
| Gemini 4 Neon | 75.0% (48/64) | 51/64 (79.7%) | 64/64 | 17.1 / 18.0 |
| Gemini Carbon | 73.4% (47/64) | 57/64 (89.1%) | 64/64 | 30.8 / 18.0 |
| GPT-6.1 Sol | 67.2% (43/64) | 61/64 (95.3%) | 63/64 | 45.7 / 18.0 |
| GPT-6.2 Sol | 60.9% (39/64) | 62/64 (96.9%) | 64/64 | 33.1 / 18.0 |
| Gemini Helium | 60.9% (39/64) | 54/64 (84.4%) | 64/64 | 30.8 / 18.0 |
| Claude Opus 5.5 | 56.2% (36/64) | 46/64 (71.9%) | 59/64 | 26.0 / 18.0 |
| Gemini Hydrogen | 50.0% (32/64) | 53/64 (82.8%) | 61/64 | 49.7 / 18.0 |
| Claude Sonnet 5.5 | 42.2% (27/64) | 32/64 (50.0%) | 64/64 | 19.6 / 18.0 |
| GPT-6 Sol | 39.1% (25/64) | 42/64 (65.6%) | 64/64 | 93.0 / 18.0 |
| Gemini 4 Argon | 39.1% (25/64) | 42/64 (65.6%) | 64/64 | 55.9 / 18.0 |
| GPT-6.1 Terra | 35.9% (23/64) | 53/64 (82.8%) | 64/64 | 134.9 / 38.0 |
| GPT-5.6 Sol | 31.2% (20/64) | 37/64 (57.8%) | 63/64 | 143.0 / 18.0 |
| Fable 5.1 | 31.2% (20/64) | 22/64 (34.4%) | 47/64 | 17.6 / 16.0 |
| Claude Opus 5 | 28.1% (18/64) | 21/64 (32.8%) | 62/64 | 19.2 / 16.0 |
| Kimi K3.1 Pro | 26.6% (17/64) | 30/64 (46.9%) | 63/64 | 49.3 / 20.5 |
| GPT-5.6 Terra | 26.6% (17/64) | 24/64 (37.5%) | 62/64 | 68.8 / 18.0 |
| Fable 5 | 25.0% (16/64) | 27/64 (42.2%) | 63/64 | 50.3 / 18.0 |
| Grok 4.6 | 25.0% (16/64) | 23/64 (35.9%) | 62/64 | 76.9 / 17.0 |
| Muse Spark 1.3 | 25.0% (16/64) | 23/64 (35.9%) | 59/64 | 47.6 / 17.0 |
| Qwen 3.8 Max | 23.4% (15/64) | 27/64 (42.2%) | 63/64 | 82.5 / 18.0 |
| Muse Spark 1.1 | 23.4% (15/64) | 21/64 (32.8%) | 56/64 | 49.8 / 17.0 |
| Claude Haiku 5.5 | 21.9% (14/64) | 15/64 (23.4%) | 63/64 | 16.4 / 16.0 |
| Grok 4.7 | 20.3% (13/64) | 22/64 (34.4%) | 64/64 | 62.9 / 17.5 |
| GPT-6 Luna | 20.3% (13/64) | 18/64 (28.1%) | 64/64 | 21.4 / 16.5 |
| Grok 4 | 18.8% (12/64) | 13/64 (20.3%) | 59/64 | 17.7 / 16.0 |
| GPT-5.4 | 15.6% (10/64) | 12/64 (18.8%) | 64/64 | 22.8 / 16.0 |
| Gemini 3.7 Flash | 15.6% (10/64) | 11/64 (17.2%) | 64/64 | 16.4 / 15.0 |
| DeepSeek 4.1 Flash-1017 | 14.1% (9/64) | 21/64 (32.8%) | 64/64 | 118.9 / 40.0 |
| Ox Alpha | 14.1% (9/64) | 12/64 (18.8%) | 54/64 | 25.5 / 16.0 |
| Grok 4.5 | 14.1% (9/64) | 11/64 (17.2%) | 64/64 | 20.1 / 15.0 |
| Gemini 3.8 Flash | 14.1% (9/64) | 9/64 (14.1%) | 64/64 | 15.6 / 16.0 |
| GPT-5.6 Luna | 12.5% (8/64) | 15/64 (23.4%) | 61/64 | 108.9 / 18.0 |
| Reflection Beam 501B | 12.5% (8/64) | 11/64 (17.2%) | 63/64 | 37.0 / 16.0 |
| Muse Spark 1.2 | 12.5% (8/64) | 11/64 (17.2%) | 59/64 | 29.1 / 17.0 |
| DeepSeek V4 Pro 0813 | 9.4% (6/64) | 15/64 (23.4%) | 64/64 | 130.9 / 77.0 |
| Gemini 3.5 Flash | 9.4% (6/64) | 7/64 (10.9%) | 63/64 | 16.6 / 15.0 |
| Grok 4.1 Fast | 9.4% (6/64) | 6/64 (9.4%) | 64/64 | 14.8 / 14.5 |
| Inception Mercury 3 | 7.8% (5/64) | 9/64 (14.1%) | 60/64 | 88.1 / 18.0 |
| Kimi K3 | 7.8% (5/64) | 7/64 (10.9%) | 64/64 | 22.9 / 17.0 |
| Claude Opus 4.6 | 7.8% (5/64) | 5/64 (7.8%) | 64/64 | 14.8 / 15.0 |
| DeepSeek V4.1 Flash | 6.2% (4/64) | 11/64 (17.2%) | 63/64 | 92.7 / 37.0 |
| DeepSeek V4 Pro | 6.2% (4/64) | 6/64 (9.4%) | 63/64 | 31.5 / 16.0 |
| Gemini 3.6 Flash | 6.2% (4/64) | 5/64 (7.8%) | 64/64 | 16.6 / 16.0 |
| Kimi K2.7 Code | 6.2% (4/64) | 5/64 (7.8%) | 64/64 | 36.0 / 15.0 |
| Claude Opus 4.8 | 6.2% (4/64) | 4/64 (6.2%) | 64/64 | 15.2 / 15.5 |
| GPT-5.2 | 4.7% (3/64) | 9/64 (14.1%) | 64/64 | 85.1 / 95.0 |
| Kimi K2.6 | 4.7% (3/64) | 3/64 (4.7%) | 62/64 | 15.3 / 15.0 |
| Claude Sonnet 5 | 4.7% (3/64) | 3/64 (4.7%) | 47/64 | 14.3 / 14.0 |
| DeepSeek V4 Flash | 3.1% (2/64) | 6/64 (9.4%) | 62/64 | 77.8 / 48.0 |
| Grok 4.3 | 3.1% (2/64) | 2/64 (3.1%) | 63/64 | 15.5 / 15.5 |
| Gemini 3 Pro Preview | 1.6% (1/64) | 3/64 (4.7%) | 64/64 | 31.0 / 23.0 |
| Gemini 3.1 Pro | 1.6% (1/64) | 1/64 (1.6%) | 64/64 | 12.0 / 12.0 |
| DeepSeek Reasoner | 1.6% (1/64) | 1/64 (1.6%) | 63/64 | 15.0 / 15.0 |
| Claude Opus 4.5 | 0.0% (0/64) | 0/64 (0.0%) | 64/64 | N/A |
| GPT-4o | 0.0% (0/64) | 0/64 (0.0%) | 64/64 | N/A |
| Hermes 4 | 0.0% (0/64) | 0/64 (0.0%) | 64/64 | N/A |
| Qwen 3.7 Max | 0.0% (0/64) | 0/64 (0.0%) | 59/64 | N/A |
| Qwen 3.5 | 0.0% (0/64) | 0/64 (0.0%) | 43/64 | N/A |

Holdout Correct %: train-correct formulas verified correct on all five holdout worlds, divided by all 64 problems. Unscored outcomes remain unknown, not measured failures, and receive no verified credit. Train correctness, evaluability, formula complexity and response selection are unchanged.

The v2 sidecar contains exactly five worlds for all 64 tasks. It is a post-selection diagnostic, never used for model prompting, response selection or symbolic search.
