"""Word2Vec + Cosine Similarity retriever cho kho quy chế HUMG.

Huấn luyện chỉ trên chunks.csv (không đọc question bank/Test_30).
Mỗi câu/đoạn được biểu diễn bằng trung bình vector các token có trong vocabulary.
"""
from __future__ import annotations

import argparse
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from gensim.models import Word2Vec
from sklearn.metrics.pairwise import cosine_similarity

ROOT = Path(__file__).resolve().parents[1]
CHUNKS_FILE = ROOT / "data" / "processed" / "chunks.csv"
MODEL_DIR = ROOT / "models"


def tokenize(text: str) -> list[str]:
    """Chuẩn hóa và tách từ tiếng Việt bằng Underthesea."""
    try:
        from .preprocess import normalize_text
    except ImportError:
        from preprocess import normalize_text

    normalized = normalize_text(
        text,
        use_word_segmentation=True,
        strict_word_segmentation=True
    )

    return normalized.split() if normalized else []


class Word2VecRetriever:
    def __init__(
        self, vector_size: int = 200, window: int = 5, min_count: int = 1,
        sg: int = 1, epochs: int = 100, seed: int = 42,
    ) -> None:
        self.params: dict[str, int] = dict(
            vector_size=vector_size,
            window=window,
            min_count=min_count,
            sg=sg,
            epochs=epochs,
            seed=seed,
        )
        self.model: Word2Vec | None = None
        self.chunks: pd.DataFrame | None = None
        self.doc_vectors: np.ndarray | None = None

    @staticmethod
    def _mean_vector(tokens: list[str], model: Word2Vec) -> np.ndarray:
        vectors = [model.wv[t] for t in tokens if t in model.wv]
        if not vectors:
            return np.zeros(model.vector_size, dtype=np.float32)
        return np.mean(vectors, axis=0).astype(np.float32)

    def fit(self, chunks: pd.DataFrame) -> "Word2VecRetriever":
        required = {"chunk_id", "text_for_index"}
        missing = required - set(chunks.columns)

        if missing:
            raise ValueError(f"chunks.csv thiếu cột: {sorted(missing)}")

        data = chunks.copy().fillna("")
        data["text_for_index"] = data["text_for_index"].astype(str)

        data = data[
            data["text_for_index"].str.strip().ne("")
        ].reset_index(drop=True)

        # Tiền xử lý mỗi chunk đúng một lần
        tokenized_all = [
            tokenize(text)
            for text in data["text_for_index"]
        ]

        # Chỉ dùng các chunk có token để huấn luyện Word2Vec
        training_sentences = [
            tokens for tokens in tokenized_all if tokens
        ]

        if not training_sentences:
            raise ValueError(
                "Không có token hợp lệ để huấn luyện Word2Vec."
            )

        self.model = Word2Vec(
            sentences=training_sentences,
            vector_size=self.params["vector_size"],
            window=self.params["window"],
            min_count=self.params["min_count"],
            workers=1,
            sg=self.params["sg"],
            epochs=self.params["epochs"],
            seed=self.params["seed"],
        )

        self.chunks = data

        # Tạo vector theo đúng thứ tự các chunk ban đầu
        self.doc_vectors = np.vstack([
            self._mean_vector(tokens, self.model)
            for tokens in tokenized_all
        ])

        return self

    def encode(self, text: str) -> np.ndarray:
        if self.model is None:
            raise RuntimeError("Word2Vec chưa được huấn luyện hoặc nạp.")
        return self._mean_vector(tokenize(text), self.model)

    def search(self, query: str, top_k: int = 5) -> pd.DataFrame:
        if self.model is None or self.chunks is None or self.doc_vectors is None:
            raise RuntimeError("Retriever chưa được fit hoặc load.")
        q = self.encode(query).reshape(1, -1)
        if not np.any(q):
            scores = np.zeros(len(self.chunks), dtype=float)
        else:
            scores = cosine_similarity(q, self.doc_vectors).ravel()
        order = np.argsort(-scores)[:max(1, int(top_k))]
        result = self.chunks.iloc[order].copy()
        result.insert(0, "similarity", scores[order])
        return result.reset_index(drop=True)

    def save(self, path: Path | None = None) -> Path:
        if self.model is None:
            raise RuntimeError("Chưa có mô hình để lưu.")
        path = Path(path) if path else MODEL_DIR / "word2vec_model.joblib"
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump({
            "model": self.model, "chunks": self.chunks,
            "doc_vectors": self.doc_vectors, "params": self.params,
        }, path)
        return path

    @classmethod
    def load(cls, path: Path | None = None) -> "Word2VecRetriever":
        path = Path(path) if path else MODEL_DIR / "word2vec_model.joblib"
        saved = joblib.load(path)
        obj = cls(**saved["params"])
        obj.model = saved["model"]
        obj.chunks = saved["chunks"]
        obj.doc_vectors = saved["doc_vectors"]
        return obj


def build_model(
    chunks_path: Path = CHUNKS_FILE,
    model_dir: Path = MODEL_DIR
) -> Word2VecRetriever:
    try:
        from .preprocess import is_underthesea_available
    except ImportError:
        from preprocess import is_underthesea_available

    # Kiểm tra Underthesea trước khi huấn luyện
    if not is_underthesea_available():
        raise RuntimeError(
            "Chưa cài đặt Underthesea. "
            "Hãy chạy: pip install underthesea"
        )

    print("Đã kích hoạt tách từ tiếng Việt bằng Underthesea.")

    chunks = pd.read_csv(
        chunks_path,
        encoding="utf-8-sig"
    )

    retriever = Word2VecRetriever().fit(chunks)

    path = retriever.save(
        Path(model_dir) / "word2vec_model.joblib"
    )

    assert retriever.chunks is not None
    assert retriever.model is not None
    assert retriever.doc_vectors is not None
    print(f"Đã huấn luyện Word2Vec trên {len(retriever.chunks)} chunks.")
    print(f"Vocabulary: {len(retriever.model.wv)} từ")
    print(f"Ma trận vector đoạn: {retriever.doc_vectors.shape}")
    print(f"Đã lưu mô hình: {path}")

    return retriever


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--query", default="Điều kiện để được xét công nhận tốt nghiệp là gì?")
    parser.add_argument("--top-k", type=int, default=5)
    args = parser.parse_args()
    retriever = build_model()
    result = retriever.search(args.query, args.top_k)
    cols = [c for c in ["similarity", "chunk_id", "ten_van_ban", "truy_xuat", "noi_dung"] if c in result]
    print(result[cols].to_string(index=False, max_colwidth=180))
