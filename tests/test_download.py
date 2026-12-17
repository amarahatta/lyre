from lyre.download import parse_feed, title_score

FEED = """<feed xmlns="http://www.w3.org/2005/Atom">
 <entry><id>http://arxiv.org/abs/2501.03200v2</id><published>2025-01-06T18:28:04Z</published>
  <title>The FACTS Grounding
   Leaderboard: Benchmarking LLMs</title></entry>
 <entry><id>http://arxiv.org/api/errors#incorrect_id_format_for_1234</id><title>Error</title></entry>
</feed>"""


def test_parse_feed_extracts_id_version_date_title_and_skips_errors():
    out = parse_feed(FEED)
    assert list(out) == ["2501.03200"]
    assert out["2501.03200"]["version"] == "2"
    assert out["2501.03200"]["published"] == "2025-01-06"
    assert out["2501.03200"]["api_title"] == "The FACTS Grounding Leaderboard: Benchmarking LLMs"


def test_title_score_tolerates_punctuation_but_catches_wrong_paper():
    assert title_score("HalluLens: LLM Hallucination Benchmark", "HalluLens - LLM hallucination benchmark") > 0.95
    assert title_score("HalluLens: LLM Hallucination Benchmark", "Why Language Models Hallucinate") < 0.5
