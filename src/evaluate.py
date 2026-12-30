"""Đánh giá truy xuất TF-IDF trên tập Development_70.

Tập Test_30 không được đọc trong mô-đun này. Mô hình truy xuất được huấn luyện
thông qua TfidfRetriever để bảo đảm dùng đúng preprocess.py và cùng quy tắc
lọc truy_xuat=0 như khi chạy ứng dụng.

Chạy từ thư mục gốc dự án:
    python -m src.evaluate
    python -m src.evaluate --top-k 1 3 5
"""

from __future__ import annotations

import argparse
import json
import re
import time
from pathlib import Path
from typing import Any, Iterable, Sequence

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
try:
    from .tfidf_retriever import TfidfRetriever
except ImportError:
    from tfidf_retriever import TfidfRetriever


QUESTIONS_FILE = ROOT / "data" / "questions" / "question_bank_NLP_100_cau.xlsx"
CHUNKS_FILE = ROOT / "data" / "processed" / "chunks.csv"
RESULTS_DIR = ROOT / "results"
DEV_SHEET = "Development_70"


def normalize_text(value: Any) -> str:
    """Chuẩn hóa nhẹ metadata để nhận diện Điều/Khoản; không dùng cho retrieval."""
    if value is None or pd.isna(value):
        return ""
    return re.sub(r"\s+", " ", str(value)).strip().lower()


def _extract_number(pattern: str, text: str) -> str | None:
    match = re.search(pattern, normalize_text(text))
    return match.group(1) if match else None


def find_relevant_chunk_ids(question: pd.Series, chunks: pd.DataFrame) -> list[str]:
    """Ánh xạ Document_ID + Article_Section sang chunk ID.

    Hàm này chỉ xác định gold chunks theo metadata. Khi đánh giá truy xuất,
    cần truyền vào tập chunks thực sự được phép truy xuất (truy_xuat=1).
    """
    doc_id = question.get("Document_ID")
    section = normalize_text(question.get("Article_Section"))
    if doc_id is None or pd.isna(doc_id) or not section:
        return []

    subset = chunks[chunks["doc_id"].astype(str) == str(doc_id)].copy()
    if subset.empty:
        return []

    article = _extract_number(r"điều\s*(\d+)", section)
    clause_match = re.search(r"khoản\s*(\d+[a-z]?)", section)
    clause = clause_match.group(1) if clause_match else None
    appendix_match = re.search(r"phụ lục\s*([\w.-]+)", section)

    if article is not None and "dieu" in subset.columns:
        article_num = pd.to_numeric(subset["dieu"], errors="coerce")
        subset = subset[article_num == float(article)]

    if appendix_match and "phu_luc" in subset.columns:
        appendix = appendix_match.group(1)
        appendix_values = subset["phu_luc"].fillna("").astype(str).str.lower()
        appendix_rows = subset[
            appendix_values.str.contains(re.escape(appendix), regex=True)
        ]
        if not appendix_rows.empty:
            subset = appendix_rows

    if clause is not None:
        clause_norm = clause.lower()
        citations = (
            subset.get("trich_dan", pd.Series("", index=subset.index))
            .fillna("")
            .astype(str)
            .str.lower()
        )
        clause_rows = subset[
            citations.str.contains(
                rf"khoản\s*{re.escape(clause_norm)}(?![a-z0-9])",
                regex=True,
            )
        ]

        if clause_rows.empty and clause.isdigit() and "khoan" in subset.columns:
            clause_num = pd.to_numeric(subset["khoan"], errors="coerce")
            clause_rows = subset[clause_num == float(clause)]

        if not clause_rows.empty:
            subset = clause_rows
        else:
            # Chỉ dùng chunk cấp Điều khi điều đó không có chunk cấp Khoản.
            if "loai_doan" in subset.columns:
                kinds = subset["loai_doan"].fillna("").astype(str).str.lower()
                article_chunks = subset[kinds.eq("dieu")]
                clause_chunks = subset[kinds.eq("khoan")]
            else:
                article_chunks = pd.DataFrame()
                clause_chunks = subset

            if not article_chunks.empty and clause_chunks.empty:
                subset = article_chunks
            else:
                return []

    return subset["chunk_id"].astype(str).drop_duplicates().tolist()


def precision_at_k(relevant: set[str], ranked: Sequence[str], k: int) -> float:
    if k <= 0:
        raise ValueError("k phải lớn hơn 0")
    return len(set(ranked[:k]) & relevant) / k


def recall_at_k(relevant: set[str], ranked: Sequence[str], k: int) -> float:
    if not relevant:
        return float("nan")
    return len(set(ranked[:k]) & relevant) / len(relevant)


def reciprocal_rank(relevant: set[str], ranked: Sequence[str]) -> float:
    for rank, chunk_id in enumerate(ranked, start=1):
        if chunk_id in relevant:
            return 1.0 / rank
    return 0.0


def build_tfidf_rankings(
    questions: pd.DataFrame,
    chunks: pd.DataFrame,
    top_k: int = 5,
    use_word_segmentation: bool = True,
    strict_word_segmentation: bool = False,
) -> tuple[pd.DataFrame, TfidfRetriever, float]:
    """Fit TfidfRetriever và tạo ranking cho từng câu hỏi Development."""
    if top_k < 1:
        raise ValueError("top_k phải lớn hơn hoặc bằng 1")

    retriever = TfidfRetriever(
        use_word_segmentation=use_word_segmentation,
        strict_word_segmentation=strict_word_segmentation,
    )

    start_fit = time.perf_counter()
    retriever.fit(chunks)
    fit_seconds = time.perf_counter() - start_fit

    rows: list[dict] = []
    for _, question in questions.reset_index(drop=True).iterrows():
        query = question.get("Question", "")
        start_search = time.perf_counter()
        results = retriever.search(query, top_k=top_k)
        elapsed = time.perf_counter() - start_search

        ranked_ids = results["chunk_id"].astype(str).tolist() if not results.empty else []
        ranked_scores = (
            results["similarity"].astype(float).tolist()
            if not results.empty else []
        )
        rows.append({
            "ID": question.get("ID", ""),
            "Question": query,
            "retrieval_time_seconds": elapsed,
            "top1_chunk_id": ranked_ids[0] if ranked_ids else "",
            "top1_score": ranked_scores[0] if ranked_scores else 0.0,
            "ranked_chunk_ids": json.dumps(ranked_ids, ensure_ascii=False),
            "ranked_scores": json.dumps(ranked_scores),
        })

    return pd.DataFrame(rows), retriever, fit_seconds


def evaluate(
    questions: pd.DataFrame,
    chunks: pd.DataFrame,
    top_ks: Iterable[int] = (1, 3, 5),
    use_word_segmentation: bool = True,
    strict_word_segmentation: bool = False,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict]:
    """Đánh giá ranking, threshold và độ sẵn sàng dữ liệu trên Development."""
    top_ks = tuple(sorted(set(int(k) for k in top_ks)))
    if not top_ks or any(k < 1 for k in top_ks):
        raise ValueError("top_ks phải chứa ít nhất một số nguyên dương.")
    max_k = max(top_ks)

    ranked_df, retriever, fit_seconds = build_tfidf_rankings(
        questions,
        chunks,
        top_k=max_k,
        use_word_segmentation=use_word_segmentation,
        strict_word_segmentation=strict_word_segmentation,
    )

    # Phân biệt nguồn có trong dữ liệu thô với gold chunk thực sự được phép truy xuất.
    all_chunks = chunks.copy()
    searchable_chunks = (
        retriever.chunks.copy()
        if retriever.chunks is not None
        else chunks.iloc[0:0].copy()
    )

    per_question: list[dict] = []
    for i, (_, question) in enumerate(
        questions.reset_index(drop=True).iterrows()
    ):
        ranked_row = ranked_df.iloc[i]
        ranked_ids = json.loads(ranked_row["ranked_chunk_ids"])

        source_gold_ids = find_relevant_chunk_ids(question, all_chunks)
        searchable_gold_ids = find_relevant_chunk_ids(question, searchable_chunks)

        in_scope = (
            normalize_text(question.get("Question_Type"))
            != normalize_text("Ngoài phạm vi")
        )
        source_available = bool(source_gold_ids)
        searchable_gold_available = bool(searchable_gold_ids)
        is_scored = in_scope and searchable_gold_available

        relevant_set = set(searchable_gold_ids)
        hit1 = bool(set(ranked_ids[:1]) & relevant_set) if is_scored else False

        record = {
            "ID": question.get("ID", ""),
            "Question": question.get("Question", ""),
            "Question_Type": question.get("Question_Type", ""),
            "Document_ID": question.get("Document_ID", ""),
            "Article_Section": question.get("Article_Section", ""),
            "source_available_in_chunks": source_available,
            "searchable_gold_available": searchable_gold_available,
            "is_in_scope": in_scope,
            "is_retrieval_evaluable": is_scored,
            "gold_chunk_count": len(searchable_gold_ids),
            "gold_chunk_ids": json.dumps(searchable_gold_ids, ensure_ascii=False),
            "top1_chunk_id": ranked_row["top1_chunk_id"],
            "top1_score": float(ranked_row["top1_score"]),
            "top1_is_relevant": hit1,
            "retrieval_time_seconds": float(ranked_row["retrieval_time_seconds"]),
            "ranked_chunk_ids": ranked_row["ranked_chunk_ids"],
            "ranked_scores": ranked_row["ranked_scores"],
        }

        for k in top_ks:
            record[f"Precision@{k}"] = (
                precision_at_k(relevant_set, ranked_ids, k) if is_scored else np.nan
            )
            record[f"Recall@{k}"] = (
                recall_at_k(relevant_set, ranked_ids, k) if is_scored else np.nan
            )

        record["Reciprocal_Rank"] = (
            reciprocal_rank(relevant_set, ranked_ids) if is_scored else np.nan
        )
        per_question.append(record)

    details = pd.DataFrame(per_question)
    eligible = details[details["is_retrieval_evaluable"]]

    metric_rows = []
    for k in top_ks:
        metric_rows.extend([
            {
                "metric": f"Precision@{k}",
                "value": eligible[f"Precision@{k}"].mean(),
                "n": len(eligible),
            },
            {
                "metric": f"Recall@{k}",
                "value": eligible[f"Recall@{k}"].mean(),
                "n": len(eligible),
            },
        ])

    metric_rows.extend([
        {
            "metric": "MRR",
            "value": eligible["Reciprocal_Rank"].mean(),
            "n": len(eligible),
        },
        {
            "metric": "Top1 retrieval accuracy (in-scope only)",
            "value": eligible["top1_is_relevant"].mean(),
            "n": len(eligible),
        },
        {
            "metric": "Mean retrieval time (seconds)",
            "value": details["retrieval_time_seconds"].mean(),
            "n": len(details),
        },
        {
            "metric": "TF-IDF fit time (seconds)",
            "value": fit_seconds,
            "n": len(searchable_chunks),
        },
    ])
    metric_df = pd.DataFrame(metric_rows)

    # Chỉ các câu in-scope có gold chunk truy xuất được và toàn bộ câu OOS
    # tham gia khảo sát threshold. Không biến câu thiếu nguồn thành nhãn âm.
    valid_mask = details["is_retrieval_evaluable"] | (~details["is_in_scope"])
    threshold_data = details[valid_mask].copy()
    y_true = threshold_data["is_in_scope"].astype(bool).to_numpy()
    scores = threshold_data["top1_score"].astype(float).to_numpy()

    threshold_rows = []
    if len(scores):
        thresholds = np.unique(np.r_[0.0, scores, 1.0])
        for threshold in thresholds:
            y_pred = scores >= threshold
            tp = int(np.sum(y_pred & y_true))
            tn = int(np.sum((~y_pred) & (~y_true)))
            fp = int(np.sum(y_pred & (~y_true)))
            fn = int(np.sum((~y_pred) & y_true))
            accuracy = float(np.mean(y_pred == y_true))
            precision = tp / (tp + fp) if tp + fp else 0.0
            recall = tp / (tp + fn) if tp + fn else 0.0
            specificity = tn / (tn + fp) if tn + fp else 0.0
            balanced = (recall + specificity) / 2
            threshold_rows.append({
                "threshold": float(threshold),
                "accuracy": accuracy,
                "precision_in_scope": precision,
                "recall_in_scope": recall,
                "specificity_oos": specificity,
                "balanced_accuracy": balanced,
                "TP": tp,
                "TN": tn,
                "FP": fp,
                "FN": fn,
            })

    threshold_df = pd.DataFrame(threshold_rows)
    if not threshold_df.empty:
        threshold_df = threshold_df.sort_values(
            ["balanced_accuracy", "accuracy", "threshold"],
            ascending=[False, False, True],
        ).reset_index(drop=True)

    missing_doc_ids = sorted({
        str(doc_id)
        for doc_id in questions["Document_ID"].dropna().tolist()
        if str(doc_id) not in set(all_chunks["doc_id"].astype(str))
    })

    readiness = {
        "development_questions": int(len(questions)),
        "chunks_in_source_file": int(len(all_chunks)),
        "chunks_indexed_for_retrieval": int(len(searchable_chunks)),
        "chunks_excluded_from_retrieval": int(len(all_chunks) - len(searchable_chunks)),
        "in_scope_questions": int(details["is_in_scope"].sum()),
        "out_of_scope_questions": int((~details["is_in_scope"]).sum()),
        "in_scope_with_source_chunks": int(
            (details["is_in_scope"] & details["source_available_in_chunks"]).sum()
        ),
        "in_scope_with_searchable_gold_chunks": int(
            details["is_retrieval_evaluable"].sum()
        ),
        "in_scope_missing_source_chunks": int(
            (details["is_in_scope"] & ~details["source_available_in_chunks"]).sum()
        ),
        "in_scope_source_not_searchable": int(
            (
                details["is_in_scope"]
                & details["source_available_in_chunks"]
                & ~details["searchable_gold_available"]
            ).sum()
        ),
        "missing_document_ids": missing_doc_ids,
        "word_segmentation_enabled": bool(use_word_segmentation),
        "strict_word_segmentation": bool(strict_word_segmentation),
        "note": (
            "Retrieval metrics use only in-scope questions whose gold section maps "
            "to chunks with truy_xuat=1. In-scope questions without source chunks "
            "or without searchable gold chunks are excluded from retrieval metrics, "
            "not treated as retrieval failures. OOS questions are used only in "
            "threshold analysis. Test_30 is not loaded."
        ),
    }

    return details, metric_df, threshold_df, readiness


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Evaluate TF-IDF retrieval on Development_70 only."
    )
    parser.add_argument("--questions", type=Path, default=QUESTIONS_FILE)
    parser.add_argument("--chunks", type=Path, default=CHUNKS_FILE)
    parser.add_argument("--output", type=Path, default=RESULTS_DIR)
    parser.add_argument("--top-k", type=int, nargs="+", default=[1, 3, 5])
    parser.add_argument(
        "--no-word-segmentation",
        action="store_true",
        help="Tắt Underthesea; dùng chuẩn hóa văn bản và token theo khoảng trắng.",
    )
    parser.add_argument(
        "--strict-word-segmentation",
        action="store_true",
        help="Dừng nếu Underthesea không có hoặc gặp lỗi khi tách từ.",
    )
    args = parser.parse_args()

    if not args.questions.is_file():
        raise FileNotFoundError(f"Không tìm thấy question bank: {args.questions}")
    if not args.chunks.is_file():
        raise FileNotFoundError(f"Không tìm thấy chunks.csv: {args.chunks}")

    # Chỉ đọc Development_70; tuyệt đối không mở Test_30 trong bước này.
    questions = pd.read_excel(args.questions, sheet_name=DEV_SHEET)
    chunks = pd.read_csv(args.chunks, encoding="utf-8-sig")

    required_questions = {
        "ID", "Question", "Question_Type", "Document_ID", "Article_Section"
    }
    required_chunks = {
        "chunk_id", "doc_id", "text_for_index", "dieu", "khoan", "truy_xuat"
    }
    missing_questions = required_questions - set(questions.columns)
    missing_chunks = required_chunks - set(chunks.columns)

    if missing_questions:
        raise ValueError(
            f"Question bank thiếu cột: {sorted(missing_questions)}"
        )
    if missing_chunks:
        raise ValueError(f"chunks.csv thiếu cột: {sorted(missing_chunks)}")
    if questions.empty:
        raise ValueError("Development_70 không có câu hỏi.")
    if questions["ID"].duplicated().any():
        duplicated = questions.loc[questions["ID"].duplicated(), "ID"].tolist()
        raise ValueError(f"ID câu hỏi bị trùng: {duplicated}")

    details, metrics, thresholds, readiness = evaluate(
        questions,
        chunks,
        top_ks=args.top_k,
        use_word_segmentation=not args.no_word_segmentation,
        strict_word_segmentation=args.strict_word_segmentation,
    )

    args.output.mkdir(parents=True, exist_ok=True)
    details.to_csv(
        args.output / "development_retrieval_details.csv",
        index=False,
        encoding="utf-8-sig",
    )
    metrics.to_csv(
        args.output / "development_metrics.csv",
        index=False,
        encoding="utf-8-sig",
    )
    thresholds.to_csv(
        args.output / "development_threshold_sweep.csv",
        index=False,
        encoding="utf-8-sig",
    )
    (args.output / "development_data_readiness.json").write_text(
        json.dumps(readiness, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    print("\n=== DEVELOPMENT_70 – TF-IDF ===")
    print(metrics.to_string(index=False))
    print("\n=== DATA READINESS ===")
    print(json.dumps(readiness, ensure_ascii=False, indent=2))
    if not thresholds.empty:
        print("\n=== NGƯỠNG TỐT NHẤT TRÊN DEVELOPMENT (THAM KHẢO) ===")
        print(thresholds.head(1).to_string(index=False))
    print(f"\nĐã lưu kết quả tại: {args.output}")


if __name__ == "__main__":
    main()
