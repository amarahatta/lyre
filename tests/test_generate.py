import copy
from lyre import evaluate, generate
from lyre.config import load_config
from lyre.jsonl import append_jsonl


def test_thinking_setting_changes_cache_key():
    cfg = load_config()
    g = copy.deepcopy(cfg['generation'])
    model = cfg['models']['small']
    before = generate._cache_key(model, 's', 'p', g)
    g['thinking_levels'][model] = 'high'
    assert generate._cache_key(model, 's', 'p', g) != before


def test_live_request_carries_thinking_level(tmp_path, monkeypatch):
    from types import SimpleNamespace
    cfg = load_config()
    cfg['paths']['cache_dir'] = str(tmp_path)
    cfg['generation']['min_interval_seconds'] = 0
    seen = []
    response = SimpleNamespace(text='Answer', usage_metadata=SimpleNamespace(prompt_token_count=2, candidates_token_count=1, thoughts_token_count=None), candidates=[SimpleNamespace(finish_reason='STOP')])
    def call(**kwargs):
        seen.append(kwargs)
        return response
    monkeypatch.setattr(generate, '_client', SimpleNamespace(models=SimpleNamespace(generate_content=call)))
    result = generate.generate(cfg['models']['large'], 'q', cfg)
    assert result['text'] == 'Answer'
    assert seen[0]['config'].thinking_config.thinking_level.value == 'MINIMAL'

