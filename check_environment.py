"""Kiểm tra phiên bản thư viện và khả năng nạp hai mô hình HUMG-QA.

Chạy tại thư mục gốc:
    python check_environment.py
"""
from __future__ import annotations

import importlib.metadata as metadata
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

EXPECTED = {
    "numpy": "2.5.5",
    "pandas": "3.1.1",
    "scipy": "1.18.1",
    "scikit-learn": "1.9.1",
    "joblib": "1.6.0",
    "gensim": "4.4.0",
    "underthesea": "9.5.0",
    "streamlit": "1.67.0",
    "openpyxl": "3.1.5",
}


def _configure_output_encoding() -> None:
    """Keep Vietnamese diagnostics printable on Windows consoles."""
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if reconfigure is not None:
            reconfigure(encoding="utf-8", errors="replace")


def main() -> int:
    print(f"Python: {sys.version.split()[0]}")
    if sys.version_info[:2] != (3, 12):
        print("ERROR: Dự án được chuẩn hóa cho Python 3.12.x.")
        return 1

    mismatches = []
    for package, expected in EXPECTED.items():
        try:
            actual = metadata.version(package)
        except metadata.PackageNotFoundError:
            actual = "NOT INSTALLED"
        status = "OK" if actual == expected else "MISMATCH"
        print(f"[{status}] {package}: {actual} (expected {expected})")
        if actual != expected:
            mismatches.append(package)

    if mismatches:
        print("\nCó thư viện sai phiên bản/thiếu. Chạy:")
        print("python -m pip install -r requirements.txt")
        return 1

    try:
        from src.tfidf_retriever import TfidfRetriever
        from src.w2v_retriever import Word2VecRetriever

        tfidf_path = ROOT / "models" / "tfidf_model.joblib"
        w2v_path = ROOT / "models" / "word2vec_model.joblib"
        tfidf = TfidfRetriever.load(tfidf_path)
        w2v = Word2VecRetriever.load(w2v_path)

        if tfidf.chunks is None or w2v.chunks is None:
            raise RuntimeError(
                "Model không chứa dữ liệu chunks hợp lệ; "
                "hãy tạo lại các model từ data/processed/chunks.csv."
            )

        query = "Điều kiện để đăng ký học phần là gì?"
        tfidf_results = tfidf.search(query, top_k=5)
        w2v_results = w2v.search(query, top_k=5)

        if tfidf_results.empty or w2v_results.empty:
            raise RuntimeError("Một trong hai mô hình không trả về kết quả.")

        print("\n[OK] Nạp TF-IDF và tìm kiếm thành công.")
        print(f"     Số chunk trong chỉ mục: {len(tfidf.chunks)}")
        print("[OK] Nạp Word2Vec và tìm kiếm thành công.")
        print(f"     Số chunk trong chỉ mục: {len(w2v.chunks)}")
        print("\nMôi trường và hai mô hình tương thích.")
        return 0
    except Exception as exc:
        print(f"\nERROR khi nạp/chạy mô hình: {type(exc).__name__}: {exc}")
        print("Kiểm tra lại requirements.txt và cài đặt trong đúng .venv.")
        return 2

if __name__ == "__main__":
    _configure_output_encoding()
    raise SystemExit(main())
