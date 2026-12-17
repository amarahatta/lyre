import pymupdf

from lyre.ingest import chunk_words, heading_of, read_blocks, split_sections


def test_heading_detection():
    assert heading_of("3.2 Semantic Entropy")
    assert heading_of("A.1 Prompts")
    assert heading_of("Related Work")
    assert heading_of("Appendix A Extra results")
    assert not heading_of("The model was trained for three epochs on the data.")
    assert not heading_of("12")


def test_chunk_words_windows_and_overlap():
    words = [(f"w{i}", 1) for i in range(700)]
    chunks = chunk_words(words, size=300, overlap=50, min_words=40)
    assert [len(c) for c in chunks] == [300, 300, 200]
    assert chunks[1][0][0] == "w250"  # starts 250 words after the first window (50-word overlap)


def test_chunk_words_drops_tiny_sections():
    assert chunk_words([("w", 1)] * 10, size=300, overlap=50, min_words=40) == []


def test_pdf_sections_and_reference_removal(tmp_path):
    pdf = tmp_path / "t.pdf"
    doc = pymupdf.open()
    page = doc.new_page()
    boxes = [
        ("1 Introduction", 60),
        ("Hallucination is a serious problem for language models. " * 6, 90),
        ("References", 300),
        ("Smith J. 2020. A cited paper nobody should retrieve. " * 3, 330),
        ("Appendix A Extra results", 520),
        ("Extra table description with enough words to survive. " * 4, 550),
    ]
    for text, y in boxes:
        page.insert_textbox(pymupdf.Rect(60, y, 540, y + 100), text, fontsize=10)
    doc.save(pdf)
    doc.close()

    sections = split_sections(read_blocks(pdf))
    names = [n for n, _ in sections]
    text = " ".join(w for _, ws in sections for w, _ in ws)
    assert "1 Introduction" in names
    assert any(n.startswith("Appendix") for n in names)
    assert "Hallucination is a serious problem" in text
    assert "cited paper nobody" not in text  # reference list dropped
    assert "Extra table description" in text  # appendix kept
