"""Tiền xử lý văn bản tiếng Việt dùng chung cho câu hỏi và kho đoạn văn bản.

Quy trình mặc định:
1. Chuyển dữ liệu đầu vào về chuỗi an toàn.
2. Chuẩn hóa Unicode NFC và các loại khoảng trắng.
3. Chuyển chữ về chữ thường.
4. Thay dấu câu/ký tự điều khiển bằng khoảng trắng, giữ lại chữ và chữ số.
5. Tách từ tiếng Việt bằng Underthesea nếu được bật và thư viện khả dụng.

Không loại bỏ stopwords. Đặc biệt, các từ phủ định/điều kiện như
"không", "chưa", "được", "phải", "chỉ" được giữ nguyên vì có ý nghĩa
quan trọng trong văn bản quy định, quy chế.
"""

from __future__ import annotations

import re
import unicodedata
import warnings
from functools import lru_cache
from typing import Any

try:
    from underthesea import word_tokenize as _underthesea_word_tokenize
except (ImportError, AttributeError):
    _underthesea_word_tokenize = None


# Các ký tự khoảng trắng thường xuất hiện trong văn bản PDF/DOCX.
_SPECIAL_SPACES = "\u00a0\u2007\u202f\ufeff"
_WHITESPACE_RE = re.compile(r"\s+")


def _to_text(value: Any) -> str:
    """Chuyển giá trị đầu vào thành chuỗi; giá trị rỗng/NaN trả về chuỗi rỗng."""
    if value is None:
        return ""

    # Tránh phụ thuộc bắt buộc vào pandas trong module tiền xử lý.
    try:
        if value != value:  # NaN và một số giá trị NA dạng số
            return ""
    except (TypeError, ValueError):
        pass

    # Xử lý pandas.NA mà không import pandas.
    if str(value).strip().lower() in {"<na>", "nan", "nat", "none"}:
        return ""
    return str(value)


def clean_text(text: Any, lowercase: bool = True,
               remove_punctuation: bool = True) -> str:
    """Làm sạch văn bản nhưng chưa thực hiện tách từ tiếng Việt.

    Chữ cái Unicode và chữ số được giữ lại. Dấu câu được thay bằng khoảng
    trắng thay vì xóa trực tiếp để tránh nối hai từ nằm hai bên dấu câu.
    """
    value = _to_text(text)
    if not value:
        return ""

    value = unicodedata.normalize("NFC", value)
    value = value.translate({ord(char): " " for char in _SPECIAL_SPACES})
    value = value.replace("\r", " ").replace("\n", " ").replace("\t", " ")

    # Loại bỏ ký tự điều khiển/định dạng còn sót lại trong văn bản trích xuất.
    value = "".join(
        " " if unicodedata.category(char).startswith("C") else char
        for char in value
    )

    if lowercase:
        value = value.lower()

    if remove_punctuation:
        # Giữ chữ cái, dấu tiếng Việt, chữ số và khoảng trắng.
        # Dấu gạch nối trong số hiệu văn bản được tách thành khoảng trắng,
        # không làm mất các thành phần chữ/số của số hiệu.
        value = "".join(
            char if (char.isspace() or unicodedata.category(char)[0] in {"L", "N", "M"}) else " "
            for char in value
        )

    return _WHITESPACE_RE.sub(" ", value).strip()


@lru_cache(maxsize=1)
def is_underthesea_available() -> bool:
    """Cho biết môi trường hiện tại có cài đặt Underthesea hay không."""
    return _underthesea_word_tokenize is not None


def segment_words(text: str, strict: bool = False) -> str:
    """Tách từ tiếng Việt; có thể yêu cầu báo lỗi nếu thiếu Underthesea.

    Nếu strict=False và Underthesea chưa được cài đặt, hàm trả về văn bản
    đã làm sạch theo khoảng trắng. Cảnh báo được phát ra để tránh âm thầm
    đánh giá mô hình bằng hai quy trình tiền xử lý khác nhau.
    """
    if not text:
        return ""

    if _underthesea_word_tokenize is None:
        message = (
            "Chưa cài Underthesea; đang dùng cách tách theo khoảng trắng. "
            "Cài bằng lệnh: pip install underthesea"
        )
        if strict:
            raise ImportError(message)
        warnings.warn(message, RuntimeWarning, stacklevel=2)
        return text

    try:
        segmented = _underthesea_word_tokenize(text, format="text")
    except Exception as exc:
        if strict:
            raise RuntimeError(f"Underthesea không thể tách từ: {exc}") from exc
        warnings.warn(
            f"Underthesea gặp lỗi ({exc}); tạm dùng cách tách theo khoảng trắng.",
            RuntimeWarning,
            stacklevel=2,
        )
        return text

    return _WHITESPACE_RE.sub(" ", str(segmented)).strip()


def normalize_text(text: Any, use_word_segmentation: bool = True,
                   strict_word_segmentation: bool = False) -> str:
    """Chuẩn hóa văn bản và tùy chọn tách từ tiếng Việt.

    Tham số use_word_segmentation được giữ tương thích với các module đang
    gọi normalize_text(text, use_word_segmentation).
    """
    cleaned = clean_text(text)
    if not cleaned or not use_word_segmentation:
        return cleaned
    return segment_words(cleaned, strict=strict_word_segmentation)


def prepare_query(text: Any, use_word_segmentation: bool = True,
                  strict_word_segmentation: bool = False) -> str:
    """Chuẩn bị câu hỏi đầu vào theo đúng quy trình xử lý văn bản kho dữ liệu."""
    return normalize_text(
        text,
        use_word_segmentation=use_word_segmentation,
        strict_word_segmentation=strict_word_segmentation,
    )


def prepare_documents(texts: Any, use_word_segmentation: bool = True,
                      strict_word_segmentation: bool = False) -> list[str]:
    """Tiền xử lý một danh sách nội dung văn bản theo cùng cấu hình."""
    return [
        normalize_text(
            text,
            use_word_segmentation=use_word_segmentation,
            strict_word_segmentation=strict_word_segmentation,
        )
        for text in texts
    ]
