from lyre import evaluate
from lyre.config import load_config
from lyre import figures
import pandas as pd


def test_retrieval_ablation_figure(tmp_path):
    abl = pd.DataFrame([
        {'mode': 'bm25', 'expand': False, 'k': 1, 'recall': 0, 'rr': 0},
        {'mode': 'bm25', 'expand': False, 'k': 3, 'recall': 1, 'rr': 0.5},
    ])
    figures.fig_retrieval_ablation(abl, tmp_path)
    assert (tmp_path / 'fig11_retrieval_ablation.png').stat().st_size > 0

