from src.preprocess import normalize_text


def test_normalize_text_collapses_spaces_and_lowercases():
    assert normalize_text("  Điều   kiện\nTốt nghiệp  ", use_word_segmentation=False) == (
        "điều kiện tốt nghiệp"
    )


def test_normalize_text_keeps_negation_words():
    normalized = normalize_text("Không được bỏ qua điều kiện", use_word_segmentation=False)
    assert "không" in normalized
    assert "được" in normalized
