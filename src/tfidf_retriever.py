"""TF-IDF + Cosine Similarity retriever cho kho chunks HUMG.

Lưu ý:
- Chỉ lập chỉ mục các chunk có ``truy_xuat = 1``.
- Câu hỏi và nội dung chunk dùng chung một pipeline tiền xử lý.
- Có thể bật chế độ strict để yêu cầu Underthesea phải hoạt động,
  tránh đánh giá bằng pipeline fallback ngoài ý muốn.
"""

from __future__ import annotations

from pathlib import Path
import warnings
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

ROOT = Path(__file__).resolve().parents[1]
try:
    from .preprocess import normalize_text
except ImportError:
    from preprocess import normalize_text


DEFAULT_CHUNKS = ROOT / "data" / "processed" / "chunks.csv"
DEFAULT_MODEL_DIR = ROOT / "models"
REQUIRED_COLUMNS = {"chunk_id", "doc_id", "noi_dung", "text_for_index"}
RETRIEVAL_FLAG_COLUMN = "truy_xuat"


def _is_retrieval_enabled(value: Any) -> bool:
    """Đọc cờ truy_xuat từ CSV với quy tắc rõ ràng, không đoán giá trị lạ."""
    if pd.isna(value):
        return False

    if isinstance(value, (bool, np.bool_)):
        return bool(value)

    if isinstance(value, (int, float, np.integer, np.floating)):
        if float(value) == 1.0:
            return True
        if float(value) == 0.0:
            return False
        raise ValueError(f"Giá trị truy_xuat không hợp lệ: {value!r}")

    normalized = str(value).strip().lower()
    if normalized in {"1", "true", "yes", "y", "co", "có"}:
        return True
    if normalized in {"0", "false", "no", "n", "khong", "không", ""}:
        return False

    raise ValueError(f"Giá trị truy_xuat không hợp lệ: {value!r}")


class TfidfRetriever:
    """Lập chỉ mục và truy xuất chunks bằng TF-IDF kết hợp cosine similarity."""

    def __init__(
        self,
        ngram_range: tuple[int, int] = (1, 2),
        min_df: int | float = 1,
        max_features: int | None = None,
        sublinear_tf: bool = True,
        use_word_segmentation: bool = True,
        strict_word_segmentation: bool = False,
    ):
        self.vectorizer = TfidfVectorizer(
            ngram_range=ngram_range,
            min_df=min_df,
            max_features=max_features,
            sublinear_tf=sublinear_tf,
            norm="l2",
            token_pattern=r"(?u)\b\w+\b",
        )
        self.use_word_segmentation = use_word_segmentation
        self.strict_word_segmentation = strict_word_segmentation
        self.chunks: pd.DataFrame | None = None
        self.matrix = None

    def _prepare(self, text: Any) -> str:
        """Dùng cùng cấu hình tiền xử lý cho cả chunk và câu hỏi."""
        return normalize_text(
            text,
            use_word_segmentation=self.use_word_segmentation,
            strict_word_segmentation=self.strict_word_segmentation,
        )

    @staticmethod
    def _validate_chunks(chunks: pd.DataFrame) -> None:
        if not isinstance(chunks, pd.DataFrame):
            raise TypeError("chunks phải là một pandas.DataFrame.")

        missing = REQUIRED_COLUMNS - set(chunks.columns)
        if missing:
            raise ValueError(
                f"chunks.csv thiếu cột bắt buộc: {sorted(missing)}"
            )

        if RETRIEVAL_FLAG_COLUMN not in chunks.columns:
            raise ValueError(
                "chunks.csv thiếu cột 'truy_xuat'. "
                "Cần xác định rõ chunk nào được phép đưa vào kho truy xuất."
            )

    def fit(self, chunks: pd.DataFrame) -> "TfidfRetriever":
        """Tiền xử lý và lập chỉ mục các chunk được phép truy xuất."""
        self._validate_chunks(chunks)
        data = chunks.copy()

        # Chỉ lấy các dòng có cờ truy xuất hợp lệ và bật.
        retrieval_mask = data[RETRIEVAL_FLAG_COLUMN].map(
            _is_retrieval_enabled
        )
        excluded_count = int((~retrieval_mask).sum())
        data = data.loc[retrieval_mask].copy()

        data["text_for_index"] = data["text_for_index"].fillna("").astype(str)
        data = data[data["text_for_index"].str.strip().ne("")].copy()
        data = data.reset_index(drop=True)

        if data.empty:
            raise ValueError(
                "Không có chunk hợp lệ được phép truy xuất "
                "(truy_xuat=1 và text_for_index không rỗng)."
            )

        data["_normalized"] = data["text_for_index"].map(self._prepare)
        data = data[data["_normalized"].str.strip().ne("")].reset_index(drop=True)

        if data.empty:
            raise ValueError(
                "Tất cả chunk được phép truy xuất đều rỗng sau tiền xử lý."
            )

        self.matrix = self.vectorizer.fit_transform(data["_normalized"])
        self.chunks = data.drop(columns=["_normalized"])

        if excluded_count:
            warnings.warn(
                f"Đã loại {excluded_count} chunk có truy_xuat=0/không xác định "
                "khỏi chỉ mục.",
                UserWarning,
                stacklevel=2,
            )

        return self

    def search(self, query: str, top_k: int = 5) -> pd.DataFrame:
        """Trả về top-k chunk phù hợp nhất, kèm điểm cosine similarity."""
        if self.matrix is None or self.chunks is None:
            raise RuntimeError("Mô hình chưa được fit hoặc load.")

        if not isinstance(top_k, (int, np.integer)) or isinstance(top_k, bool):
            raise TypeError("top_k phải là số nguyên dương.")
        if top_k < 1:
            raise ValueError("top_k phải lớn hơn hoặc bằng 1.")

        q = self._prepare(query)
        if not q:
            return pd.DataFrame(columns=["similarity", *self.chunks.columns])

        q_vec = self.vectorizer.transform([q])
        scores = cosine_similarity(q_vec, self.matrix).ravel()

        # Stable sort giúp kết quả có thứ tự xác định khi điểm bằng nhau.
        order = np.argsort(-scores, kind="stable")[:top_k]
        result = self.chunks.iloc[order].copy()
        result.insert(0, "similarity", scores[order])
        return result.reset_index(drop=True)

    def save(self, model_dir: str | Path = DEFAULT_MODEL_DIR) -> Path:
        """Lưu vectorizer, ma trận, chunks và cấu hình tiền xử lý."""
        if self.matrix is None or self.chunks is None:
            raise RuntimeError("Chưa có mô hình để lưu.")

        model_dir = Path(model_dir)
        model_dir.mkdir(parents=True, exist_ok=True)
        model_path = model_dir / "tfidf_model.joblib"

        joblib.dump(
            {
                "format_version": 2,
                "vectorizer": self.vectorizer,
                "matrix": self.matrix,
                "chunks": self.chunks,
                "use_word_segmentation": self.use_word_segmentation,
                "strict_word_segmentation": self.strict_word_segmentation,
            },
            model_path,
        )
        return model_path

    @classmethod
    def load(cls, model_path: str | Path | None = None) -> "TfidfRetriever":
        """Nạp model mới hoặc model cũ (chưa có strict_word_segmentation)."""
        path = Path(model_path) if model_path else DEFAULT_MODEL_DIR / "tfidf_model.joblib"
        if not path.is_file():
            raise FileNotFoundError(f"Không tìm thấy model TF-IDF: {path}")

        obj = joblib.load(path)
        required = {"vectorizer", "matrix", "chunks", "use_word_segmentation"}
        missing = required - set(obj)
        if missing:
            raise ValueError(
                f"File model không đúng cấu trúc; thiếu khóa: {sorted(missing)}"
            )

        model = cls(
            use_word_segmentation=bool(obj["use_word_segmentation"]),
            strict_word_segmentation=bool(
                obj.get("strict_word_segmentation", False)
            ),
        )
        model.vectorizer = obj["vectorizer"]
        model.matrix = obj["matrix"]
        model.chunks = obj["chunks"]
        return model


def build_model(
    chunks_path: str | Path = DEFAULT_CHUNKS,
    model_dir: str | Path = DEFAULT_MODEL_DIR,
    use_word_segmentation: bool = True,
    strict_word_segmentation: bool = False,
) -> TfidfRetriever:
    """Đọc chunks.csv, huấn luyện TF-IDF và lưu model."""
    chunks_path = Path(chunks_path)
    if not chunks_path.is_file():
        raise FileNotFoundError(f"Không tìm thấy chunks.csv: {chunks_path}")

    chunks = pd.read_csv(chunks_path, encoding="utf-8-sig")
    retriever = TfidfRetriever(
        use_word_segmentation=use_word_segmentation,
        strict_word_segmentation=strict_word_segmentation,
    ).fit(chunks)

    model_path = retriever.save(model_dir)
    assert retriever.chunks is not None
    assert retriever.matrix is not None
    print(f"Đã lập chỉ mục {len(retriever.chunks)} chunks.")
    print(f"Kích thước ma trận TF-IDF: {retriever.matrix.shape}")
    print(f"Tách từ tiếng Việt: {retriever.use_word_segmentation}")
    print(f"Chế độ strict Underthesea: {retriever.strict_word_segmentation}")
    print(f"Đã lưu mô hình: {model_path}")
    return retriever


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(
        description="Huấn luyện và thử tìm kiếm TF-IDF cho kho quy chế HUMG."
    )
    parser.add_argument(
        "--chunks",
        default=str(DEFAULT_CHUNKS),
        help="Đường dẫn tới chunks.csv",
    )
    parser.add_argument("--query", default="Điều kiện để được xét công nhận tốt nghiệp là gì?")
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument(
        "--no-word-segmentation",
        action="store_true",
        help="Không dùng Underthesea; chỉ chuẩn hóa và tách theo khoảng trắng.",
    )
    parser.add_argument(
        "--strict-word-segmentation",
        action="store_true",
        help="Báo lỗi nếu Underthesea thiếu hoặc không thể tách từ.",
    )
    args = parser.parse_args()

    retriever = build_model(
        chunks_path=args.chunks,
        use_word_segmentation=not args.no_word_segmentation,
        strict_word_segmentation=args.strict_word_segmentation,
    )
    results = retriever.search(args.query, args.top_k)
    display_columns = [
        column
        for column in (
            "similarity",
            "chunk_id",
            "ten_van_ban",
            "truy_xuat",
            "noi_dung",
        )
        if column in results.columns
    ]
    if results.empty:
        print("Không tìm thấy kết quả phù hợp.")
    else:
        print(results[display_columns].to_string(index=False, max_colwidth=180))
