"""Run the retrieval acceptance set against the real index."""
import json
from datetime import date
from lyre.config import ROOT, load_config, p
from lyre.store import search


def main():
    cfg = load_config()
    cases = json.loads((ROOT / 'eval/retrieval_checks.json').read_text())
    if not cases:
        raise ValueError('Retrieval acceptance cases must not be empty')
    lines = [f'# Retrieval sanity check ({date.today()})', '', '| # | Query | Expected | Rank |', '|---|---|---|---|']
    passed = 0
    for case in cases:
        num, query = case['id'], case['query']
        expected = ' or '.join(case['expected_keys'])
        hits = search(query, cfg, k=5)
        rank = next((i for i, h in enumerate(hits, 1) if h['short_key'] in case['expected_keys']), None)
        passed += rank is not None
        lines.append(f'| {num} | {query} | {expected} | {rank or "miss"} |')
    lines += ['', f'Hits in top 5: {passed}/{len(cases)}', '', '## Terminology probes', '']
    for query in ['factual inconsistency with the source document', 'confabulation']:
        lines.append(f'- {query}: ' + ', '.join(h['short_key'] for h in search(query, cfg, k=5)))
    for filters in [dict(category='detect_uncertainty'), dict(arxiv_id='2303.08896')]:
        hits = search('uncertainty', cfg, k=5, **filters)
        assert hits and all(all(h[key] == value for key, value in filters.items()) for h in hits)
    lines += ['', 'Category and paper filters passed with real embeddings.']
    output = p(cfg, 'results_dir') / 'retrieval_check.md'
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text('\n'.join(lines) + '\n')
    print('\n'.join(lines))

if __name__ == '__main__':
    main()
