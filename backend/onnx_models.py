"""Lightweight INT8 ONNX Runtime wrappers for low-memory (<250MB RSS) cloud & local inference."""

from __future__ import annotations

from huggingface_hub import hf_hub_download
import numpy as np
import onnxruntime as ort
from tokenizers import Tokenizer


def _load_tokenizer(tok_path: str, max_length: int) -> Tokenizer:
    tok = Tokenizer.from_file(tok_path)
    if hasattr(tok, "enable_truncation"):
        tok.enable_truncation(max_length=max_length)
        tok.enable_padding(pad_id=0, pad_token="[PAD]")
        return tok
    # Support tokenizers >= 1.0 API if installed outside constraints
    from tokenizers import Padding, Truncation

    tok.truncation = Truncation(max_length=max_length, strategy="longest_first")
    tok.padding = Padding(pad_id=0, pad_token="[PAD]")
    return tok.compile() if hasattr(tok, "compile") else tok


def _build_session(model_path: str) -> ort.InferenceSession:
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 2
    opts.inter_op_num_threads = 1
    opts.enable_cpu_mem_arena = False
    opts.enable_mem_pattern = False
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    return ort.InferenceSession(model_path, sess_options=opts, providers=["CPUExecutionProvider"])


class OnnxBiEncoder:
    """INT8 quantized ONNX bi-encoder producing L2-normalized CLS embeddings."""

    def __init__(
        self,
        model_repo: str = "Xenova/bge-small-en-v1.5",
        max_length: int = 384,
    ) -> None:
        self.model_repo = model_repo
        self.max_length = max_length
        model_path = hf_hub_download(model_repo, "onnx/model_quantized.onnx")
        tok_path = hf_hub_download(model_repo, "tokenizer.json")
        self._session = _build_session(model_path)
        self._input_names = {inp.name for inp in self._session.get_inputs()}
        self._tokenizer = _load_tokenizer(tok_path, max_length)

    def encode(
        self,
        texts: list[str],
        batch_size: int = 1,
        normalize_embeddings: bool = True,
        **_kwargs,
    ) -> np.ndarray:
        """Encode texts with batch_size=1 by default to avoid padding spikes in 512MB RAM."""
        if not texts:
            return np.zeros((0, 384), dtype=np.float32)

        outputs: list[np.ndarray] = []
        for start in range(0, len(texts), batch_size):
            batch = texts[start : start + batch_size]
            encodings = self._tokenizer.encode_batch(batch)
            feeds: dict[str, np.ndarray] = {
                "input_ids": np.asarray([e.ids for e in encodings], dtype=np.int64),
                "attention_mask": np.asarray([e.attention_mask for e in encodings], dtype=np.int64),
            }
            if "token_type_ids" in self._input_names:
                feeds["token_type_ids"] = np.asarray(
                    [e.type_ids for e in encodings], dtype=np.int64
                )

            token_embeddings = self._session.run(None, feeds)[0]
            # BGE uses CLS token pooling (index 0)
            cls_vecs = np.asarray(token_embeddings[:, 0, :], dtype=np.float32)
            if normalize_embeddings:
                norms = np.maximum(np.linalg.norm(cls_vecs, axis=1, keepdims=True), 1e-12)
                cls_vecs = cls_vecs / norms
            outputs.append(cls_vecs)

        return np.vstack(outputs)


class OnnxCrossEncoder:
    """INT8 quantized ONNX cross-encoder scoring (query, document) pairs jointly."""

    def __init__(
        self,
        model_repo: str = "Xenova/ms-marco-MiniLM-L-6-v2",
        max_length: int = 384,
    ) -> None:
        self.model_repo = model_repo
        self.max_length = max_length
        model_path = hf_hub_download(model_repo, "onnx/model_quantized.onnx")
        tok_path = hf_hub_download(model_repo, "tokenizer.json")
        self._session = _build_session(model_path)
        self._input_names = {inp.name for inp in self._session.get_inputs()}
        self._tokenizer = _load_tokenizer(tok_path, max_length)

    def predict(
        self,
        pairs: list[tuple[str, str]],
        batch_size: int = 1,
        **_kwargs,
    ) -> np.ndarray:
        """Compute raw relevance logits for candidate pairs."""
        if not pairs:
            return np.zeros((0,), dtype=np.float32)

        scores: list[np.ndarray] = []
        for start in range(0, len(pairs), batch_size):
            batch = pairs[start : start + batch_size]
            encodings = self._tokenizer.encode_batch(batch)
            feeds: dict[str, np.ndarray] = {
                "input_ids": np.asarray([e.ids for e in encodings], dtype=np.int64),
                "attention_mask": np.asarray([e.attention_mask for e in encodings], dtype=np.int64),
            }
            if "token_type_ids" in self._input_names:
                feeds["token_type_ids"] = np.asarray(
                    [e.type_ids for e in encodings], dtype=np.int64
                )

            logits = self._session.run(None, feeds)[0]
            scores.append(np.asarray(logits[:, 0], dtype=np.float32))

        return np.concatenate(scores)
