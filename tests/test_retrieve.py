from lyre import assistant
from lyre.citations import check_citations, extract_ids
from lyre.config import load_config
from lyre.retrieve import expand_query, rrf


def test_rrf_rewards_agreement_between_retrievers():
    assert [cid for cid, _ in rrf([["a", "b"], ["c", "a"]])] == ["a", "c", "b"]


def test_expand_query_only_when_triggered():
    cfg = {"retrieval": {"expansions": [{"trigger": "hallucinat", "add": "confabulation"}]}}
    assert expand_query("what is hallucination", cfg).endswith("confabulation")
    assert expand_query("what is entropy", cfg) == "what is entropy"

