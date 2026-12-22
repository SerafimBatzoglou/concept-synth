import copy
import importlib.util
import json
from pathlib import Path
import re
import xml.etree.ElementTree as ET

import pytest
import yaml


BENCH = Path(__file__).resolve().parents[1] / 'benchmarks/induction'
SPEC = importlib.util.spec_from_file_location('token_table_renderer', BENCH / 'analysis/make_challenge100_leaderboard.py')
RENDER = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(RENDER)
REGISTRY = yaml.safe_load((BENCH / 'docs/challenge100_round1_model_registry_holdout_v2.yaml').read_text())
USAGE_PATH = BENCH / 'eval/challenge100_output_token_usage_v2.json'
NS = {'s': 'http://www.w3.org/2000/svg'}


def aligned_rows():
    rows = RENDER.render_challenge100(
        registry=REGISTRY,
        eval_path=BENCH / 'eval/induction_challenge64_round1_eval_cache_v2.jsonl',
        holdout_path=BENCH / 'eval/induction_challenge64_round1_holdout_eval_cache_v2.jsonl')
    return RENDER.token_aligned_rows(rows, REGISTRY, RENDER.load_token_usage(USAGE_PATH, REGISTRY))


def test_output_totals_include_unsuccessful_attempts_and_reasoning_once():
    usage = RENDER.load_token_usage(USAGE_PATH, REGISTRY)
    for path in (BENCH / 'eval').glob('*challenge100_round1_report.json'):
        report = json.loads(path.read_text())
        mid = report['model']
        if mid == 'qwen-3.8-max':
            expected = report['token_usage']['available_token_totals']['output']
        elif mid == 'gemini-4-argon':
            stats = report['known_physical_usage']
            expected = stats['output_tokens']
            assert expected == stats['visible_output_tokens'] + stats['reasoning_tokens_within_output']
            assert report['generation_calls']['terminal_evaluated'] == 145
        else:
            stats = (report.get('all_physical_response_token_usage') or
                     report.get('known_physical_usage') or report['overall']['token_usage'])
            expected = stats['output']['sum']
            if mid == 'grok-4.7':
                expected += stats['reasoning']['sum']
        assert usage[mid]['output_tokens'] == expected
    # All 129 unsuccessful Sonnet caps contribute 300000 output tokens each.
    sonnet = json.loads((BENCH / 'eval/claude_sonnet_5_5_challenge100_round1_report.json').read_text())
    selected = sonnet['overall']['token_usage']['output']['sum']
    assert usage['claude-sonnet-5-5']['output_tokens'] == selected + 129 * 300000


def test_separate_tables_have_identical_row_positions_and_no_repeated_model_names():
    rows = aligned_rows()
    assert len(rows) == 43
    assert all(row[5] == '—*' or re.fullmatch(r'\d+\.\d', row[5]) for row in rows)
    for name, tokens in [('GPT-6.2 Astra', '1.5'), ('GPT-6 Astra', '2.0'), ('GPT-6.2 Sol', '5.4'), ('Gemini 4 Neon', '27.3'), ('GPT-6.3 Astra', '1.9'), ('Gemini Helium', '38.0'), ('Claude Opus 5.6', '9.0')]:
        assert next(row[5] for row in rows if row[0] == name) == tokens
    svg = RENDER.render_challenge100_svg(rows)
    assert svg == (BENCH / 'docs/challenge100_leaderboard.svg').read_text()
    root = ET.fromstring(svg)
    left = root.find("s:g[@id='leaderboard']", NS)
    right = root.find("s:g[@id='token-usage']", NS)
    assert int(right.attrib['data-x']) - int(left.attrib['data-width']) == 24
    left_rows = left.findall("s:g[@class='data-row']", NS)
    right_rows = right.findall("s:g[@class='data-row']", NS)
    assert len(left_rows) == len(right_rows) == 43
    for i, (lrow, rrow) in enumerate(zip(left_rows, right_rows)):
        ltext = lrow.findall('s:text', NS)
        rtext = rrow.findall('s:text', NS)
        assert len(ltext) == 5 and len(rtext) == 1
        assert {t.attrib['y'] for t in ltext + rtext} == {str(56 + i * 32 + 21)}
        assert ltext[0].text == rows[i][0]
        assert rtext[0].text == rows[i][5]
    names = {m['display_name'] for m in REGISTRY['models']}
    assert not names.intersection(t.text for t in right.iter('{http://www.w3.org/2000/svg}text'))
    markdown = (BENCH / 'docs/leaderboard.md').read_text()
    assert '](challenge100_leaderboard.svg)' in markdown
    assert '<details>\n<summary>Text-only leaderboard and token usage</summary>' in markdown
    assert all('| ' + ' | '.join(row) + ' |' in markdown for row in rows)
    assert 'caveat' not in svg.lower()
    assert 'caveat' not in markdown.lower()


def test_missing_challenge64_usage_is_marked_without_removing_scores():
    rows = aligned_rows()
    marked = {row[0] for row in rows if row[5] == '—*'}
    assert marked == {'GPT-5.6 Sol', 'GPT-5.6 Terra', 'GPT-5.6 Luna', 'DeepSeek V4 Pro'}
    original = RENDER.render_challenge100(
        registry=REGISTRY,
        eval_path=BENCH / 'eval/induction_challenge64_round1_eval_cache_v2.jsonl',
        holdout_path=BENCH / 'eval/induction_challenge64_round1_holdout_eval_cache_v2.jsonl')
    assert [row[:5] for row in rows] == [
        [cell.strip() for cell in row.strip('|').split('|')] for row in original]
    usage = RENDER.load_token_usage(USAGE_PATH, REGISTRY)
    for model in REGISTRY['models']:
        row = next(r for r in rows if r[0] == model['display_name'])
        if model['display_name'] not in marked:
            assert row[5] == f"{usage[model['id']]['output_tokens'] / 1_000_000:.1f}"
    assert r'\* Challenge64 usage missing.' in (BENCH / 'docs/leaderboard.md').read_text()


@pytest.mark.parametrize('mutation', ['missing', 'duplicate', 'negative'])
def test_bad_usage_data_is_rejected(tmp_path, mutation):
    data = copy.deepcopy(json.loads(USAGE_PATH.read_text()))
    if mutation == 'missing': data['models'].pop()
    elif mutation == 'duplicate': data['models'].append(data['models'][0])
    else: data['models'][0]['output_tokens'] = -1
    path = tmp_path / 'usage.json'
    path.write_text(json.dumps(data))
    with pytest.raises(ValueError):
        RENDER.load_token_usage(path, REGISTRY)


def test_public_usage_data_contains_no_private_paths_or_raw_responses():
    data = USAGE_PATH.read_text()
    for forbidden in ['/Users/', '/tmp/', 'pipeline.sqlite', 'raw_text', 'provider_call_meta', 'OPENAI_API_KEY']:
        assert forbidden not in data
