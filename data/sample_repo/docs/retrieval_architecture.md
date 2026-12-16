# Hybrid Retrieval Architecture

## Two-Stage Retrieval Pipeline
Modern developer search requires combining sparse lexical precision with dense semantic recall. Exact symbol names, HTTP headers, and error codes match strongly via BM25, while natural-language questions require neural bi-encoder embeddings indexed in FAISS.

## Reciprocal Rank Fusion
Reciprocal Rank Fusion (RRF) merges ranked candidate lists from sparse and dense retrievers using `1 / (k + rank)` with `k = 60`. Because RRF relies purely on rank positions rather than uncalibrated raw logits, BM25 and cosine similarities blend cleanly without score normalization drift.

## Cross-Encoder Reranking
Bi-encoders embed queries and code independently, trading cross-token attention for sub-10ms vector lookup. A second-stage Cross-Encoder processes `(query, candidate)` pairs jointly with full self-attention over the top 12 fused candidates to resolve subtle disambiguations like token bucket vs sliding window rate limiters.
