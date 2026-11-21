"""Frozen learned static embeddings for CPU semantic retrieval; no local fitting."""

import json
import os

import numpy as np

from semantic_core import CONFIG, MODEL, sha


class Encoder:
    def __init__(self, device="cpu"):
        os.environ["TOKENIZERS_PARALLELISM"] = "false"
        os.environ["HF_HUB_OFFLINE"] = "1"
        import torch
        from sentence_transformers import SentenceTransformer
        torch.set_num_threads(4)
        torch.manual_seed(42)
        self.torch, self.device = torch, "cpu"
        manifest = json.loads((MODEL/"manifest.json").read_text())
        for name, expected in manifest["files_sha256"].items():
            if sha(MODEL/name) != expected:
                raise ValueError("Frozen model snapshot changed")
        self.model = SentenceTransformer(str(MODEL), device="cpu", local_files_only=True,
                                         trust_remote_code=False)
        self.model.eval()
        self.tokenizer = self.model[0].tokenizer
        if self.model.get_sentence_embedding_dimension() != CONFIG["dimension"]:
            raise ValueError("Embedding dimension differs from frozen configuration")

    def encode(self, texts, query=False):
        if not texts:
            return np.empty((0,CONFIG["dimension"]),dtype=np.float32), []
        lengths = [len(e.ids) for e in self.tokenizer.encode_batch(texts, add_special_tokens=False)]
        result = self.model.encode(texts, batch_size=256, normalize_embeddings=True,
                                   convert_to_numpy=True, show_progress_bar=False, prompt="").astype(np.float32)
        if result.shape != (len(texts), CONFIG["dimension"]) or not np.all(np.isfinite(result)):
            raise ValueError("Invalid encoder output")
        return result, lengths
