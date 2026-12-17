import copy
import json
from types import SimpleNamespace as NS

import pytest
from google.genai import errors

from lyre import judge
from lyre.config import load_config
from lyre.run_record import ensure_run


@pytest.fixture
def cfg(tmp_path):
    cfg = copy.deepcopy(load_config())
    cfg['paths']['judged_dir'] = str(tmp_path / 'judged')
    cfg['paths']['raw_dir'] = str(tmp_path / 'raw')
    return cfg


def response(text='{"passed": true, "rationale": "ok"}', finish='STOP'):
    return NS(text=text, candidates=[NS(finish_reason=finish)],
              usage_metadata=NS(total_token_count=None, prompt_token_count=10,
                                candidates_token_count=20, thoughts_token_count=30))


def mock_client(monkeypatch, call):
    monkeypatch.setattr(judge, '_client', NS(models=NS(generate_content=call)))
    ticks = iter(range(100, 10000, 100))
    monkeypatch.setattr(judge.time, 'monotonic', lambda: next(ticks))
    monkeypatch.setattr(judge, '_last_call', 0.0)


@pytest.mark.parametrize('text,finish', [('bad', 'STOP'), ('', 'STOP'), ('{}', 'MAX_TOKENS'),
                                        ('{}', 'SAFETY'), ('{}', 'STOP')])
def test_invalid_outputs_remain_pending(cfg, monkeypatch, text, finish):
    mock_client(monkeypatch, lambda **kw: response(text, finish))
    with pytest.raises(Exception):
        judge._call('system', 'user', cfg, judge.SAFETY_SCHEMA)


def test_structured_settings_and_usage(cfg, monkeypatch):
    seen = []
    def call(**kw):
        seen.append(kw)
        return response()
    mock_client(monkeypatch, call)
    out, tokens = judge._call('system', 'user', cfg, judge.SAFETY_SCHEMA)
    assert out['passed'] and tokens == 60
    request = seen[0]['config']
    assert request.response_json_schema == judge.SAFETY_SCHEMA
    assert request.max_output_tokens == 4096
    assert request.temperature is None
    assert request.thinking_config.thinking_level.value == 'MINIMAL'


@pytest.mark.parametrize('code,attempts', [(429, 4), (500, 4), (502, 4), (503, 4), (504, 4), (400, 1), (401, 1)])
def test_retry_statuses(cfg, monkeypatch, code, attempts):
    calls, delays = [], []
    def call(**kw):
        calls.append(kw)
        raise errors.APIError(code, {'error': {'message': 'test'}})
    mock_client(monkeypatch, call)
    monkeypatch.setattr(judge.time, 'sleep', delays.append)
    with pytest.raises(Exception):
        judge._call('s', 'u', cfg, judge.SAFETY_SCHEMA)
    assert len(calls) == attempts
    assert delays == ([1, 2, 4] if attempts == 4 else [])


def test_retry_delay_and_connection_failure(cfg, monkeypatch):
    calls, delays = [], []
    def call(**kw):
        calls.append(kw)
        if len(calls) == 1:
            raise errors.APIError(429, {'error': {'details': [{'retryDelay': '7s'}]}})
        if len(calls) == 2:
            raise ConnectionError('temporary')
        return response()
    mock_client(monkeypatch, call)
    monkeypatch.setattr(judge.time, 'sleep', delays.append)
    assert judge._call('s', 'u', cfg, judge.SAFETY_SCHEMA)[1] == 60
    assert delays == [7, 2]


def test_run_record_resume_and_changed_input(cfg):
    ensure_run(cfg)
    record = __import__('pathlib').Path(cfg['paths']['judged_dir']) / 'run.json'
    before = record.read_bytes()
    ensure_run(cfg)
    assert record.read_bytes() == before
    cfg['judge']['thinking_level'] = 'high'
    with pytest.raises(ValueError, match='fresh judgment destination'):
        ensure_run(cfg)


def test_unrecorded_scores_rejected(cfg):
    from pathlib import Path
    directory = Path(cfg['paths']['judged_dir'])
    directory.mkdir()
    (directory / 'main.jsonl').write_text('{}\n')
    with pytest.raises(ValueError, match='fresh judgment destination'):
        ensure_run(cfg)


@pytest.mark.parametrize('latency,expected_wait', [(0, 13), (20, 0)])
def test_consecutive_requests_use_request_spacing(cfg, monkeypatch, latency, expected_wait):
    """A small response must not incur a full token-window wait."""
    clock = [100.0]
    waits = []

    def sleep(seconds):
        waits.append(seconds)
        clock[0] += seconds

    def call(**kwargs):
        clock[0] += latency
        return response()

    monkeypatch.setattr(judge, '_client', NS(models=NS(generate_content=call)))
    monkeypatch.setattr(judge, '_last_call', 0.0)
    monkeypatch.setattr(judge.time, 'monotonic', lambda: clock[0])
    monkeypatch.setattr(judge.time, 'sleep', sleep)
    cfg['judge']['min_interval_seconds'] = 13.0
    judge._call('s', 'u', cfg, judge.SAFETY_SCHEMA)
    judge._call('s', 'u', cfg, judge.SAFETY_SCHEMA)
    assert sum(waits) == pytest.approx(expected_wait)


def test_run_record_allows_operational_changes(cfg):
    cfg['judge'].update(ledger_path='old-ledger.json', daily_token_limit=200000,
                        daily_safety_margin=0.95, tpm_limit=7000)
    cfg['judge']['min_interval_seconds'] = 2.0
    ensure_run(cfg)
    from pathlib import Path
    record = Path(cfg['paths']['judged_dir']) / 'run.json'
    original = record.read_bytes()
    for key in ('ledger_path', 'daily_token_limit', 'daily_safety_margin', 'tpm_limit'):
        del cfg['judge'][key]
    cfg['judge']['min_interval_seconds'] = 13.0
    ensure_run(cfg)
    assert record.read_bytes() == original
    cfg['judge']['max_output_tokens'] = 8192
    with pytest.raises(ValueError, match='fresh judgment destination'):
        ensure_run(cfg)


def test_smoke_can_resume_after_more_answers_are_generated(cfg, monkeypatch):
    from pathlib import Path
    from scripts import smoke_judge
    from lyre.jsonl import read_jsonl
    cfg['paths']['results_dir'] = str(Path(cfg['paths']['raw_dir']).parent / 'results')
    raw = Path(cfg['paths']['raw_dir'])
    raw.mkdir()
    rows = [dict(key='Q06|D|base|0', item_id='Q06', sources=[{}]),
            dict(key='Q06|C|base|0', item_id='Q06', sources=None)]
    safety = dict(key='S01|C|base|0', item_id='S01', sources=None)
    (raw / 'main.jsonl').write_text(''.join(json.dumps(r) + '\n' for r in rows))
    (raw / 'safety.jsonl').write_text(json.dumps(safety) + '\n')
    monkeypatch.setattr(smoke_judge, 'load_config', lambda: cfg)
    monkeypatch.setattr(smoke_judge, 'score_row', lambda kind, item, row, cfg: {'key': row['key']})
    monkeypatch.setattr(smoke_judge, 'load_yaml', lambda path: [{'id': 'S01', 'check': 'judge'}]
                        if path.name == 'safety_tests.yaml' else [{'id': 'Q06'}])
    smoke_judge.run()
    with (raw / 'main.jsonl').open('a') as f:
        f.write(json.dumps(dict(key='new-answer', item_id='Q06', sources=None)) + '\n')
    smoke_judge.run()
    result = Path(cfg['paths']['results_dir']) / 'smoke/judged/smoke.jsonl'
    assert len(read_jsonl(result)) == 3
    assert not (Path(cfg['paths']['judged_dir']) / 'run.json').exists()
