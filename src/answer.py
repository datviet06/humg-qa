"""
answer.py
---------
Tạo câu trả lời có trích dẫn từ kết quả truy xuất trong kho quy chế HUMG.

Thiết kế:
- Không sinh quy định mới hoặc suy diễn ngoài nội dung chunk được truy xuất.
- Chỉ trả lời khi điểm tương đồng đạt ngưỡng đã cấu hình.
- Giữ metadata nguồn: văn bản, số hiệu, chương, điều, khoản, phụ lục.
- Hỗ trợ TfidfRetriever và Word2VecRetriever hiện có trong src/.
- Không đọc question bank hoặc Test_30.

Cách dùng từ thư mục gốc humg-qa:
    from src.answer import AnswerEngine

    engine = AnswerEngine(method="tfidf")
    result = engine.answer("Điều kiện để được xét tốt nghiệp là gì?")

    print(result["answer"])
    for source in result["sources"]:
        print(source)

Hoặc:
    engine = AnswerEngine(method="w2v", threshold=0.8029816151)
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Optional
import argparse
import json
import sys

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MODEL_DIR = ROOT / "models"
DEFAULT_METADATA = ROOT / "data" / "metadata" / "documents.csv"

# Các ngưỡng được đóng băng từ Development_70 và dùng thống nhất với đánh giá
# Test30 (xem src/evaluate_test.py và results/test30_frozen_config.json).
DEFAULT_THRESHOLDS = {
    "tfidf": 0.144906,
    "w2v": 0.787768,
}

NO_ANSWER = (
    "Tôi chưa tìm thấy đoạn quy định đủ phù hợp trong kho dữ liệu hiện tại. "
    "Bạn có thể diễn đạt lại câu hỏi hoặc cung cấp thêm thông tin cụ thể."
)


def _is_missing(value: Any) -> bool:
    if value is None:
        return True
    try:
        return bool(pd.isna(value))
    except (TypeError, ValueError):
        return False


def _clean_value(value: Any, default: str = "") -> str:
    if _is_missing(value):
        return default
    text = str(value).strip()
    return text if text else default


def _format_location(row: pd.Series) -> str:
    """Tạo định vị nguồn dựa trên metadata thực có trong chunk."""
    parts: list[str] = []

    phan = _clean_value(row.get("phan"))
    if phan:
        parts.append(f"Phần: {phan.replace('_', ' ')}")

    chuong = _clean_value(row.get("chuong"))
    if chuong:
        parts.append(f"Chương {chuong}")

    muc = _clean_value(row.get("muc"))
    if muc:
        parts.append(f"Mục {muc}")

    dieu = _clean_value(row.get("dieu"))
    if dieu:
        title = _clean_value(row.get("tieu_de_dieu"))
        item = f"Điều {dieu}"
        if title:
            item += f" ({title})"
        parts.append(item)

    khoan = _clean_value(row.get("khoan"))
    if khoan:
        parts.append(f"Khoản {khoan}")

    phu_luc = _clean_value(row.get("phu_luc"))
    if phu_luc:
        parts.append(f"Phụ lục {phu_luc}")

    # Trường trích_dẫn có thể chứa định vị đã được chunking.py chuẩn bị.
    trich_dan = _clean_value(row.get("trich_dan"))
    if trich_dan and not parts:
        parts.append(trich_dan)

    return ", ".join(parts) if parts else "Không có thông tin điều/khoản trong dữ liệu"


class AnswerEngine:
    """Lớp điều phối truy xuất, kiểm tra ngưỡng và trình bày câu trả lời."""

    def __init__(
        self,
        method: str = "tfidf",
        threshold: Optional[float] = None,
        top_k: int = 5,
        model_path: Optional[str | Path] = None,
        metadata_path: str | Path = DEFAULT_METADATA,
        retriever: Any = None,
    ) -> None:
        method = method.lower().strip()
        if method not in {"tfidf", "w2v", "word2vec"}:
            raise ValueError("method chỉ nhận 'tfidf' hoặc 'w2v'.")

        self.method = "w2v" if method == "word2vec" else method
        self.threshold = (
            float(threshold)
            if threshold is not None
            else DEFAULT_THRESHOLDS[self.method]
        )
        if not 0 <= self.threshold <= 1:
            raise ValueError("threshold phải nằm trong khoảng [0, 1].")
        if not isinstance(top_k, int) or isinstance(top_k, bool) or top_k < 1:
            raise ValueError("top_k phải là số nguyên dương.")

        self.top_k = top_k
        self.metadata_path = Path(metadata_path)
        self.metadata = self._load_metadata(self.metadata_path)
        self.retriever = retriever or self._load_retriever(model_path)

    @staticmethod
    def _load_metadata(path: Path) -> pd.DataFrame:
        if not path.is_file():
            return pd.DataFrame()
        metadata = pd.read_csv(path, encoding="utf-8-sig", dtype=str)
        if "doc_id" not in metadata.columns:
            raise ValueError("documents.csv phải có cột doc_id.")
        return metadata.drop_duplicates("doc_id").set_index("doc_id", drop=False)

    def _load_retriever(self, model_path: Optional[str | Path]) -> Any:
        if self.method == "tfidf":
            try:
                from .tfidf_retriever import TfidfRetriever
            except ImportError:
                from tfidf_retriever import TfidfRetriever

            return TfidfRetriever.load(
                model_path or (DEFAULT_MODEL_DIR / "tfidf_model.joblib")
            )

        try:
            from .w2v_retriever import Word2VecRetriever
        except ImportError:
            from w2v_retriever import Word2VecRetriever

        return Word2VecRetriever.load(
            Path(model_path) if model_path else
            (DEFAULT_MODEL_DIR / "word2vec_model.joblib")
        )

    def _document_metadata(self, doc_id: str) -> dict[str, str]:
        if self.metadata.empty or not doc_id or doc_id not in self.metadata.index:
            return {}

        row = self.metadata.loc[doc_id]
        if isinstance(row, pd.DataFrame):
            row = row.iloc[0]

        fields = (
            "ten_van_ban", "so_hieu", "ngay_ban_hanh", "hieu_luc_tu",
            "don_vi_ban_hanh", "doi_tuong_ap_dung", "tinh_trang",
            "thay_the", "sua_doi_boi", "ghi_chu",
        )
        return {
            field: _clean_value(row.get(field))
            for field in fields
            if _clean_value(row.get(field))
        }

    def _build_source(self, row: pd.Series, rank: int) -> dict[str, Any]:
        doc_id = _clean_value(row.get("doc_id"))
        metadata = self._document_metadata(doc_id)

        title = (
            _clean_value(row.get("ten_van_ban"))
            or metadata.get("ten_van_ban")
            or "Không rõ tên văn bản"
        )
        number = (
            _clean_value(row.get("so_hieu"))
            or metadata.get("so_hieu")
            or "Không rõ số hiệu"
        )

        return {
            "rank": rank,
            "chunk_id": _clean_value(row.get("chunk_id")),
            "doc_id": doc_id,
            "ten_van_ban": title,
            "so_hieu": number,
            "vi_tri": _format_location(row),
            "similarity": float(row.get("similarity", 0.0)),
            "noi_dung": _clean_value(row.get("noi_dung")),
            "trich_dan": _clean_value(row.get("trich_dan")),
            "metadata": metadata,
        }

    @staticmethod
    def _compose_answer(sources: list[dict[str, Any]]) -> str:
        """Trình bày nội dung truy xuất, không tự diễn giải thành quy định mới."""
        if not sources:
            return NO_ANSWER

        # Nội dung chính lấy nguyên văn từ chunk đứng đầu.
        primary = sources[0]["noi_dung"]
        if not primary:
            return NO_ANSWER

        answer = primary.strip()

        # Nếu có các đoạn liên quan khác, hiển thị chúng như nội dung tham chiếu
        # bổ sung, không gộp thành một kết luận pháp lý mới.
        additional = []
        seen = {answer}
        for source in sources[1:]:
            content = source["noi_dung"].strip()
            if content and content not in seen:
                seen.add(content)
                additional.append(content)

        if additional:
            answer += "\n\nNội dung liên quan khác trong kho dữ liệu:\n"
            answer += "\n\n".join(f"- {item}" for item in additional)

        return answer

    def answer(
        self,
        question: str,
        top_k: Optional[int] = None,
        threshold: Optional[float] = None,
    ) -> dict[str, Any]:
        """Trả kết quả hỏi đáp ở dạng dict, thuận tiện cho app.py/Streamlit."""
        if not isinstance(question, str) or not question.strip():
            raise ValueError("Câu hỏi không được để trống.")

        k = self.top_k if top_k is None else int(top_k)
        if k < 1:
            raise ValueError("top_k phải lớn hơn hoặc bằng 1.")

        active_threshold = self.threshold if threshold is None else float(threshold)
        if not 0 <= active_threshold <= 1:
            raise ValueError("threshold phải nằm trong khoảng [0, 1].")

        results = self.retriever.search(question.strip(), top_k=k)
        if results is None or results.empty or "similarity" not in results.columns:
            return {
                "question": question,
                "method": self.method,
                "threshold": active_threshold,
                "answered": False,
                "best_similarity": 0.0,
                "answer": NO_ANSWER,
                "sources": [],
                "retrieved": [],
            }

        results = results.copy()
        results["similarity"] = pd.to_numeric(
            results["similarity"], errors="coerce"
        ).fillna(0.0)

        best_score = float(results.iloc[0]["similarity"])
        if best_score < active_threshold:
            return {
                "question": question,
                "method": self.method,
                "threshold": active_threshold,
                "answered": False,
                "best_similarity": best_score,
                "answer": NO_ANSWER,
                "sources": [],
                "retrieved": [
                    self._build_source(row, rank + 1)
                    for rank, (_, row) in enumerate(results.iterrows())
                ],
            }

        # Chỉ đưa vào câu trả lời các chunk đạt ngưỡng.
        accepted = results[results["similarity"] >= active_threshold]
        sources = [
            self._build_source(row, rank + 1)
            for rank, (_, row) in enumerate(accepted.iterrows())
        ]

        return {
            "question": question,
            "method": self.method,
            "threshold": active_threshold,
            "answered": bool(sources),
            "best_similarity": best_score,
            "answer": self._compose_answer(sources),
            "sources": sources,
            "retrieved": [
                self._build_source(row, rank + 1)
                for rank, (_, row) in enumerate(results.iterrows())
            ],
        }

    def answer_text(self, question: str) -> str:
        """API rút gọn nếu chỉ cần chuỗi câu trả lời."""
        return self.answer(question)["answer"]


def format_result(result: dict[str, Any]) -> str:
    """Định dạng kết quả thành văn bản dễ đọc trên terminal."""
    lines = [
        f"Câu hỏi: {result.get('question', '')}",
        f"Phương pháp: {result.get('method', '')}",
        f"Điểm cao nhất: {result.get('best_similarity', 0.0):.4f}",
        "",
        "Câu trả lời:",
        result.get("answer", NO_ANSWER),
    ]

    sources = result.get("sources") or result.get("retrieved") or []
    if sources:
        lines.extend(["", "Nguồn tham chiếu:"])
        for source in sources:
            metadata = source.get("metadata", {})
            lines.append(
                f"- [{source.get('rank')}] {source.get('ten_van_ban')} "
                f"({source.get('so_hieu')})"
            )
            lines.append(f"  Vị trí: {source.get('vi_tri')}")
            lines.append(f"  Similarity: {source.get('similarity', 0.0):.4f}")
            if metadata.get("tinh_trang"):
                lines.append(f"  Tình trạng: {metadata['tinh_trang']}")
            if metadata.get("hieu_luc_tu"):
                lines.append(f"  Hiệu lực từ: {metadata['hieu_luc_tu']}")

    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Hỏi đáp từ kho văn bản quy định, quy chế HUMG."
    )
    parser.add_argument("--question", "-q", required=True, help="Câu hỏi tiếng Việt")
    parser.add_argument(
        "--method", choices=["tfidf", "w2v"], default="tfidf",
        help="Phương pháp truy xuất"
    )
    parser.add_argument("--threshold", type=float, default=None)
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--model", default=None, help="Đường dẫn file model .joblib")
    args = parser.parse_args()

    engine = AnswerEngine(
        method=args.method,
        threshold=args.threshold,
        top_k=args.top_k,
        model_path=args.model,
    )
    result = engine.answer(args.question)
    print(format_result(result))


if __name__ == "__main__":
    main()
