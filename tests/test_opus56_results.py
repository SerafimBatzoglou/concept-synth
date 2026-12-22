"""Verify the final release, redaction, selection order, and additive score projection."""
from collections import Counter
import gzip
import hashlib
import json
from pathlib import Path

B = Path(__file__).resolve().parents[1] / 'benchmarks/induction'


def report():
    return json.loads((B/'eval/opus56_challenge100_holdout_v2.json').read_bytes())


def test_opus56_attempt_history_and_stored_scores():
    r = report()
    ts = r['tasks']
    assert len(ts)==len({t['task_id'] for t in ts})==100
    assert all(t['evaluable'] and t['strict_evaluable'] and not t['normalizations'] for t in ts)
    for subset,evaluable,train,holdout in [('challenge64',64,61,58),('new36',36,33,33)]:
        rows = [t for t in ts if t['subset']==subset]
        assert (len(rows),sum(t['train_correct'] for t in rows),
                sum(t['holdout_v2']['holdout_correct'] is True for t in rows)) == (evaluable,train,holdout)
    for t in ts:
        h = t['physical_history']
        assert [x['physical_attempt'] for x in h]==list(range(1, len(h)+1))
        assert next(x['physical_attempt'] for x in h if x['evaluable'])==t['physical_attempt']==len(h)
        assert all(x['remote_terminal'] and x['max_tokens']==128000 for x in h)
        assert bool(t['stored_train_score']['train_valid'])==t['train_correct']
        assert bool(t['stored_holdout_v2_score'])==t['train_correct']
        if t['train_correct']:
            assert t['holdout_v2']['holdout_world_count']==5
            assert bool(t['stored_holdout_v2_score']['train_valid'])==t['holdout_v2']['holdout_correct']
        assert [x['effort'] for x in h] == ['max', 'xhigh', 'high'][:len(h)]
        assert t['selected_effort'] == h[-1]['effort']
        assert h[-1]['outcome'] == 'end_turn'
        assert all(x['outcome']=='max_tokens' and x['usage']['output_tokens']==128000 for x in h[:-1])
        assert all(x['service_tier']=='standard' or x['effort']=='xhigh' for x in h)
    for attempt,counts in enumerate([(72,72,71),(25,22,20),(3,0,0)],1):
        rows = [t for t in ts if t['physical_attempt']==attempt]
        assert (len(rows),sum(t['train_correct'] for t in rows),
                sum(t['holdout_v2']['holdout_correct'] is True for t in rows)) == counts
    hs = [x for t in ts for x in t['physical_history']]
    u = r['usage']
    assert Counter(x['effort'] for x in hs)=={'max':100,'xhigh':28,'high':3}
    assert len(hs)==u['accepted_generations']==u['physical_requests']==131
    assert Counter(x['service_tier'] for x in hs)=={'standard':105,'batch':26}
    assert u['batch_submissions']==1 and not u['unknown_counts']['output_tokens']
    assert u['known_totals']['input_tokens']==sum(x['usage']['input_tokens'] for x in hs)==867915
    assert u['known_totals']['output_tokens']==sum(x['usage']['output_tokens'] for x in hs)==9037785


def test_opus56_public_projection_and_privacy():
    r = report()
    by_id = {t['task_id']:t for t in r['tasks']}
    with gzip.open(B/'predictions/opus56_challenge100_predictions_v2.jsonl.gz','rt') as f:
        ps = [json.loads(x) for x in f]
    assert len(ps)==100 and all(p['rawResponse'] is p['response'] is p['thinking'] is None for p in ps)
    assert {p['instanceId']:p['extractedFormula'] for p in ps}=={k:v['formula'] for k,v in by_id.items()}
    for private in ('/Users/', 'response_id', 'prompt_id', 'candidate_id', 'api_call_id', 'reasoning_content', 'API_KEY'):
        assert private not in json.dumps([r,ps])
    prefix = r['prior_release_preservation']['file_sha256_before_append']
    for p in (B/'eval').glob('induction_challenge64_round1*eval_cache_v2.jsonl'):
        lines = p.read_bytes().splitlines(keepends=True)
        assert hashlib.sha256(b''.join(lines[:3904])).hexdigest()==prefix[str(p.relative_to(B.parents[1]))]
        ours = [json.loads(x) for x in lines[3904:3968]]
        assert len(ours)==64 and {x['model_id'] for x in ours}=={'claude-opus-5-6'}
        assert sum(x['valid'] for x in ours)==(58 if 'holdout' in p.name else 61)
        assert all(x['prediction']['formula']==by_id[x['instance_id']]['formula'] for x in ours)
    table = (B/'docs/leaderboard.md').read_text()
    assert '| Claude Opus 5.6 | 91.0% (91/100) | 94/100' in table
    assert '| Claude Opus 5.6 | 90.6% (58/64) | 61/64' in table
