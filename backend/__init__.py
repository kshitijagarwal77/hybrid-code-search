"""Hybrid Code & Docs Semantic Search and Reranking Engine."""

import os

# Prevent macOS libomp/tokenizers fork-thread collisions between PyTorch and FAISS
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

