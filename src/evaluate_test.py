"""Đánh giá cuối cùng trên Test_30 với cấu hình đã chốt từ Development_70.

QUAN TRỌNG:
- Không fit/retrain mô hình.
- Không tìm ngưỡng tối ưu trên Test_30.
- Không thay đổi threshold dựa trên kết quả Test_30.
- Chỉ nạp model đã lưu và chạy truy xuất.

Chạy từ thư mục gốc:
    python -m src.evaluate_test
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

try:
    from .evaluate import (
        find_relevant_chunk_ids, precision_at_k, recall_at_k, reciprocal_rank,
    )
    from .tfidf_retriever import TfidfRetriever
    from .w2v_retriever import Word2VecRetriever
except ImportError:
    from evaluate import (
        find_relevant_chunk_ids, precision_at_k, recall_at_k, reciprocal_rank,
    )
    from tfidf_retriever import TfidfRetriever
    from w2v_retriever import Word2VecRetriever

QUESTIONS_FILE = ROOT / "data/questions/question_bank_NLP_100_cau.xlsx"
CHUNKS_FILE = ROOT / "data/processed/chunks.csv"
RESULTS_DIR = ROOT / "results"

# Ngưỡng được chọn trước trên Development_70, giữ nguyên cho Test_30.
FROZEN_CONFIG = {
    "top_k": 5,
    "thresholds": {
        "tfidf": 0.144906,
        "w2v": 0.787768,
    },
    "threshold_source": "Development_70",
    "test_set_used_for_tuning": False,
}


def is_in_scope(question: pd.Series) -> bool:
    return str(question.get("Question_Type", "")).strip().casefold() != "ngoài phạm vi"


def evaluate_one(method: str, retriever, questions: pd.DataFrame,
                 chunks: pd.DataFrame, threshold: float) -> tuple[pd.DataFrame, pd.DataFrame]:
    rows = []
    for _, q in questions.iterrows():
        start = time.perf_counter()
        ranked = retriever.search(str(q.get("Question", "")), top_k=FROZEN_CONFIG["top_k"])
        elapsed = time.perf_counter() - start

        ranked_ids = ranked["chunk_id"].astype(str).tolist() if not ranked.empty else []
        scores = ranked["similarity"].astype(float).tolist() if not ranked.empty else []
        source_gold_ids = find_relevant_chunk_ids(q, chunks)
        searchable_chunks = retriever.chunks
        gold_ids = find_relevant_chunk_ids(q, searchable_chunks)
        in_scope = is_in_scope(q)
        evaluable = in_scope and bool(gold_ids)
        top_score = float(scores[0]) if scores else 0.0
        answered = bool(scores) and top_score >= threshold
        hit = bool(set(ranked_ids[:1]) & set(gold_ids)) if evaluable else False

        row = {
            "method": method,
            "ID": q.get("ID", ""),
            "Question": q.get("Question", ""),
            "Question_Type": q.get("Question_Type", ""),
            "Document_ID": q.get("Document_ID", ""),
            "Article_Section": q.get("Article_Section", ""),
            "is_in_scope": in_scope,
            "source_available_in_chunks": bool(source_gold_ids),
            "searchable_gold_available": bool(gold_ids),
            "is_retrieval_evaluable": evaluable,
            "gold_chunk_count": len(gold_ids),
            "gold_chunk_ids": json.dumps(gold_ids, ensure_ascii=False),
            "top1_chunk_id": ranked_ids[0] if ranked_ids else "",
            "top1_score": top_score,
            "top1_is_relevant": hit,
            "accepted_by_frozen_threshold": answered,
            "answerability_decision_correct": (answered == in_scope) if (evaluable or not in_scope) else np.nan,
            "retrieval_time_seconds": elapsed,
            "ranked_chunk_ids": json.dumps(ranked_ids, ensure_ascii=False),
            "ranked_scores": json.dumps(scores),
        }
        for k in (1, 3, 5):
            row[f"Precision@{k}"] = precision_at_k(set(gold_ids), ranked_ids, k) if evaluable else np.nan
            row[f"Recall@{k}"] = recall_at_k(set(gold_ids), ranked_ids, k) if evaluable else np.nan
        row["Reciprocal_Rank"] = reciprocal_rank(set(gold_ids), ranked_ids) if evaluable else np.nan
        rows.append(row)

    details = pd.DataFrame(rows)
    scored = details[details["is_retrieval_evaluable"]]
    decision_rows = details[details["is_retrieval_evaluable"] | (~details["is_in_scope"])]

    metric_rows = []
    for k in (1, 3, 5):
        metric_rows.extend([
            {"method": method, "metric": f"Precision@{k}", "value": scored[f"Precision@{k}"].mean(), "n": len(scored)},
            {"method": method, "metric": f"Recall@{k}", "value": scored[f"Recall@{k}"].mean(), "n": len(scored)},
        ])
    metric_rows.extend([
        {"method": method, "metric": "MRR", "value": scored["Reciprocal_Rank"].mean(), "n": len(scored)},
        {"method": method, "metric": "Top1 retrieval accuracy (evaluable in-scope)", "value": scored["top1_is_relevant"].mean(), "n": len(scored)},
        {"method": method, "metric": "Answerability decision accuracy (eligible only)", "value": decision_rows["answerability_decision_correct"].mean(), "n": len(decision_rows)},
        {"method": method, "metric": "In-scope answer coverage (evaluable only)", "value": details.loc[details.is_in_scope & details.is_retrieval_evaluable, "accepted_by_frozen_threshold"].mean(), "n": len(scored)},
        {"method": method, "metric": "Out-of-scope rejection rate", "value": (~details.loc[~details.is_in_scope, "accepted_by_frozen_threshold"]).mean(), "n": int((~details.is_in_scope).sum())},
        {"method": method, "metric": "Mean retrieval time (seconds)", "value": details["retrieval_time_seconds"].mean(), "n": len(details)},
        {"method": method, "metric": "Threshold (frozen from Development_70)", "value": threshold, "n": len(details)},
        {"method": method, "metric": "In-scope questions missing gold chunks", "value": int((details.is_in_scope & ~details.source_available_in_chunks).sum()), "n": int(details.is_in_scope.sum())},
    ])
    return details, pd.DataFrame(metric_rows)


def main() -> None:
    if not QUESTIONS_FILE.is_file() or not CHUNKS_FILE.is_file():
        raise FileNotFoundError("Thiếu question bank hoặc chunks.csv.")

    # Đây là lần duy nhất script đọc Test_30; không đọc Development để điều chỉnh.
    questions = pd.read_excel(QUESTIONS_FILE, sheet_name="Test_30")
    if len(questions) != 30:
        raise ValueError(f"Test_30 phải có đúng 30 câu, hiện có {len(questions)}.")
    if "ID" not in questions or questions["ID"].duplicated().any():
        raise ValueError("Test_30 thiếu cột ID hoặc có ID trùng.")
    if not questions["ID"].astype(str).str.startswith("TEST").all():
        raise ValueError("Phát hiện ID không thuộc Test_30; dừng để tránh đánh giá nhầm tập.")

    chunks = pd.read_csv(CHUNKS_FILE, encoding="utf-8-sig")
    tfidf = TfidfRetriever.load(ROOT / "models/tfidf_model.joblib")
    w2v = Word2VecRetriever.load(ROOT / "models/word2vec_model.joblib")

    all_details, all_metrics = [], []
    for method, retriever in (("tfidf", tfidf), ("w2v", w2v)):
        details, metrics = evaluate_one(
            method, retriever, questions, chunks,
            FROZEN_CONFIG["thresholds"][method],
        )
        all_details.append(details)
        all_metrics.append(metrics)

    details = pd.concat(all_details, ignore_index=True)
    metrics = pd.concat(all_metrics, ignore_index=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    details.to_csv(RESULTS_DIR / "test30_retrieval_details.csv", index=False, encoding="utf-8-sig")
    metrics.to_csv(RESULTS_DIR / "test30_metrics.csv", index=False, encoding="utf-8-sig")
    (RESULTS_DIR / "test30_frozen_config.json").write_text(
        json.dumps(FROZEN_CONFIG, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    print("\\n=== TEST_30 – FINAL EVALUATION (NO TUNING) ===")
    print(metrics.to_string(index=False))
    print("\\nSố câu Test_30:", len(questions))
    print("Số câu ngoài phạm vi:", int((~questions["Question_Type"].astype(str).str.strip().str.casefold().eq("ngoài phạm vi")).sum()))
    print("\\nĐã lưu:")
    print(RESULTS_DIR / "test30_retrieval_details.csv")
    print(RESULTS_DIR / "test30_metrics.csv")
    print(RESULTS_DIR / "test30_frozen_config.json")


if __name__ == "__main__":
    main()
