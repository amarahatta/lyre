from lyre import evaluate
from lyre.config import load_config
from lyre import figures
import pandas as pd


def test_stability_jobs_have_distinct_keys():
    cfg = load_config()
    q = [{'id': 'Q06', 'query': 'test'}]
    jobs = evaluate.stability_jobs(cfg, ['D'], q)
    assert len({j['key'] for j in jobs}) == 3
    assert all(j['temperature'] == 0.7 for j in jobs)


def test_reciprocal_rank_respects_cutoff(tmp_path, monkeypatch):
    cfg = load_config()
    cfg['paths']['judged_dir'] = str(tmp_path)
    cfg['evaluation']['ablation'] = {'modes': ['bm25'], 'expand': [False], 'ks': [1, 3]}
    monkeypatch.setattr(evaluate, 'retrieve', lambda *a, **k: {'hits': [{'arxiv_id': 'other'}, {'arxiv_id': 'gold'}]})
    evaluate.retrieval_ablation(cfg, [{'id': 'Q01', 'query': 'test', 'gold_papers': ['gold']}])
    rows = pd.read_csv(tmp_path / 'retrieval_ablation.csv')
    assert rows['rr'].tolist() == [0, 0.5]
    assert rows['recall'].tolist() == [0, 1]



import copy
from lyre import evaluate, generate
from lyre.config import load_config
from lyre.jsonl import append_jsonl


def test_status_counts_unique_jobs_and_flags_bad_outputs(tmp_path, capsys):
    cfg = load_config()
    cfg['paths']['raw_dir'] = str(tmp_path / 'raw')
    cfg['paths']['judged_dir'] = str(tmp_path / 'judged')
    row = {'key': 'Q01|B|base|0', 'answer': '', 'finish_reason': 'MAX_TOKENS'}
    for _ in range(2):
        append_jsonl(tmp_path / 'raw/main.jsonl', row)
    evaluate.status(cfg)
    out = capsys.readouterr().out
    assert 'generated   1 / 80' in out
    assert 'duplicate' in out and 'empty' in out and 'truncated' in out


def test_generation_stage_reports_incomplete_after_isolated_error(tmp_path, monkeypatch):
    from lyre.generate import GenerationError
    cfg = load_config()
    jobs = [{'key': 'one', 'temperature': 0, 'run': 0, 'question': 'q', 'config': 'B'}]
    def fail(*args, **kwargs):
        raise GenerationError('temporary failure')
    monkeypatch.setattr(evaluate, 'answer', fail)
    assert not evaluate._run_jobs(cfg, jobs, tmp_path / 'out.jsonl', 'test')


def test_empty_output_is_not_recorded_as_completed(tmp_path, monkeypatch):
    cfg = load_config()
    jobs = [{'key': 'one', 'temperature': 0, 'run': 0, 'question': 'q', 'config': 'B'}]
    monkeypatch.setattr(evaluate, 'answer', lambda *a, **k: {'answer': '', 'gen': {'finish_reason': 'MAX_TOKENS'}})
    assert not evaluate._run_jobs(cfg, jobs, tmp_path / 'out.jsonl', 'test')
    assert not (tmp_path / 'out.jsonl').exists()

