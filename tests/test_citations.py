from lyre import assistant
from lyre.citations import check_citations, extract_ids
from lyre.config import load_config
from lyre.retrieve import expand_query, rrf


def test_citation_check_flags_invented_and_unretrieved_ids():
    text = "Uses [arXiv:2303.08896] and [arXiv:9999.99999]; see arXiv:2303.08896 again."
    assert extract_ids(text) == ["2303.08896", "9999.99999"]
    c = check_citations(text, valid_ids={"2303.08896"}, retrieved=[])
    assert c["invalid"] == ["9999.99999"] and c["not_retrieved"] == ["2303.08896"]

