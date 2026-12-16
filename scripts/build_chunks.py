"""Build ``data/processed/chunks.csv`` from the raw document corpus."""

from _bootstrap import ROOT  # noqa: F401
from src.chunking import main


if __name__ == "__main__":
    main()
