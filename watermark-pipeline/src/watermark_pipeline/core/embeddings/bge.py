"""Lazy loader for the BGE sentence embedding model."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import numpy as np

from ..runtime_config import resolve_repo_path


DEFAULT_MODEL_NAME = "BAAI/bge-small-en-v1.5"
EMBEDDING_DIMENSION = 384
MAX_SEQUENCE_LENGTH = 512


class BGEEncoder:
    """Encode text as normalized float32 vectors with one cached model."""

    def __init__(
        self,
        model_name: str = DEFAULT_MODEL_NAME,
        *,
        device: str = "cpu",
        backend: str = "auto",
        threads: int | None = None,
        batch_size: int | None = None,
    ) -> None:
        if not isinstance(model_name, str) or not model_name.strip():
            raise ValueError("model_name must be non-empty text")
        if not isinstance(device, str) or not device.strip():
            raise ValueError("device must be non-empty text")
        if backend not in {"auto", "sentence-transformers", "fastembed"}:
            raise ValueError(
                "backend must be one of: auto, sentence-transformers, fastembed"
            )
        if threads is not None and (
            isinstance(threads, bool) or not isinstance(threads, int) or threads < 1
        ):
            raise ValueError("threads must be a positive integer or None")
        if batch_size is not None and (
            isinstance(batch_size, bool)
            or not isinstance(batch_size, int)
            or batch_size < 1
        ):
            raise ValueError("batch_size must be a positive integer or None")
        self.model_name = model_name.strip()
        self.device = device.strip()
        self.backend = backend
        self.threads = threads or int(os.environ.get("WATERMARK_BGE_THREADS", "0") or 0) or None
        self.batch_size = batch_size or int(os.environ.get("WATERMARK_BGE_BATCH_SIZE", "64"))
        self._model: Any | None = None
        self._tokenizer: Any | None = None
        self._backend = "fastembed" if backend == "fastembed" else "sentence-transformers"

    def encode(self, text: str) -> np.ndarray:
        return self.encode_many([text])[0]

    def token_counts(self, texts: list[str]) -> list[int]:
        if not texts:
            return []
        model = self._load_model()
        if self._backend == "fastembed":
            return [len(model.model.tokenizer.encode(text.strip()).ids) for text in texts]
        tokenizer = self._tokenizer if self._backend == "transformers-cls" else model.tokenizer
        encoded = tokenizer(
            [text.strip() for text in texts],
            truncation=False,
            padding=False,
            add_special_tokens=True,
            verbose=False,
        )
        return [len(ids) for ids in encoded["input_ids"]]

    def encode_many(self, texts: list[str]) -> np.ndarray:
        if not isinstance(texts, list) or any(
            not isinstance(text, str) or not text.strip() for text in texts
        ):
            raise ValueError("texts to embed must be a list of non-empty strings")
        if not texts:
            return np.empty((0, EMBEDDING_DIMENSION), dtype=np.float32)
        model = self._load_model()
        if self._backend == "fastembed":
            vector = list(model.embed(texts, batch_size=self.batch_size))
        elif self._backend == "transformers-cls":
            vector = self._encode_with_transformers(texts, model)
        else:
            vector = model.encode(
                texts,
                normalize_embeddings=True,
                convert_to_numpy=True,
                show_progress_bar=False,
            )
        result = np.asarray(vector, dtype=np.float32)
        if result.shape != (len(texts), EMBEDDING_DIMENSION):
            raise ValueError(
                f"embedding model returned shape {result.shape}, "
                f"expected ({len(texts)}, {EMBEDDING_DIMENSION})"
            )
        if not np.isfinite(result).all():
            raise ValueError("embedding model returned non-finite values")
        norms = np.linalg.norm(result.astype(np.float64), axis=1, keepdims=True)
        if np.any(norms == 0):
            raise ValueError("embedding model returned a zero vector")
        return np.asarray(result / norms, dtype=np.float32)

    def _load_model(self) -> Any:
        if self._model is None:
            if self.backend == "fastembed" or (
                self.backend == "auto" and (self.device == "cpu" or not self.device.startswith("cuda"))
            ):
                try:
                    from fastembed import TextEmbedding
                except ImportError:
                    if self.backend == "fastembed":
                        raise RuntimeError(
                            "fastembed backend requested but fastembed is not installed"
                        ) from None
                else:
                    cache_value = os.environ.get("WATERMARK_FASTEMBED_CACHE")
                    cache_dir = (
                        str(resolve_repo_path(cache_value))
                        if cache_value
                        else str(Path.home() / ".cache" / "fastembed")
                    )
                    fastembed_options = {
                        "model_name": self.model_name,
                        "cache_dir": cache_dir,
                        "providers": ["CPUExecutionProvider"],
                    }
                    if self.threads is not None:
                        fastembed_options["threads"] = self.threads
                    model = TextEmbedding(**fastembed_options)
                    self._backend = "fastembed"
                    self._model = model
                    self._tokenizer = model.model.tokenizer
                    return self._model
            try:
                from sentence_transformers import SentenceTransformer
            except ImportError as error:
                if self.model_name != DEFAULT_MODEL_NAME:
                    raise RuntimeError(
                        "semantic watermarking requires sentence-transformers "
                        "for models other than the configured BGE default"
                    ) from error
                try:
                    from transformers import AutoModel, AutoTokenizer
                except ImportError as fallback_error:
                    raise RuntimeError(
                        "semantic watermarking requires sentence-transformers or "
                        "transformers with PyTorch"
                    ) from fallback_error
                self._tokenizer = AutoTokenizer.from_pretrained(self.model_name)
                model = AutoModel.from_pretrained(self.model_name)
                model.to(self.device)
                model.eval()
                self._backend = "transformers-cls"
                self._model = model
            else:
                model = SentenceTransformer(
                    self.model_name,
                    device=self.device,
                )
                model.max_seq_length = MAX_SEQUENCE_LENGTH
                self._backend = "sentence-transformers"
                self._model = model
        return self._model

    def _encode_with_transformers(self, texts: list[str], model: Any) -> np.ndarray:
        if self._tokenizer is None:
            raise RuntimeError("BGE tokenizer was not initialized")
        try:
            import torch
        except ImportError as error:
            raise RuntimeError("the BGE fallback requires PyTorch") from error

        vectors: list[np.ndarray] = []
        for start in range(0, len(texts), 32):
            batch = self._tokenizer(
                texts[start : start + 32],
                padding=True,
                truncation=True,
                max_length=MAX_SEQUENCE_LENGTH,
                return_tensors="pt",
            )
            batch = {name: values.to(self.device) for name, values in batch.items()}
            with torch.inference_mode():
                output = model(**batch)
                # BAAI/bge-small-en-v1.5 uses CLS-token pooling followed by L2
                # normalization in its Sentence Transformers module config.
                vectors.append(output.last_hidden_state[:, 0, :].cpu().numpy())
        return np.concatenate(vectors, axis=0)
