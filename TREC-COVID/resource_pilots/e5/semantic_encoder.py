"""Official E5 pooling/prefix recipe using a frozen local model snapshot."""

import json
import os

import numpy as np

from semantic_core import CONFIG, MODEL, sha


class Encoder:
    def __init__(self, device="auto"):
        os.environ["TOKENIZERS_PARALLELISM"] = "false"
        os.environ["HF_HUB_OFFLINE"] = "1"
        import torch
        from transformers import AutoModel, AutoTokenizer
        torch.set_num_threads(4)
        torch.manual_seed(42)
        self.torch = torch
        manifest = json.loads((MODEL/"manifest.json").read_text())
        for name, expected in manifest["files_sha256"].items():
            if sha(MODEL/name) != expected:
                raise ValueError("Frozen model snapshot changed")
        self.device = ("mps" if torch.backends.mps.is_available() else "cpu") if device == "auto" else device
        self.tokenizer = AutoTokenizer.from_pretrained(MODEL, local_files_only=True, trust_remote_code=False)
        self.model = AutoModel.from_pretrained(MODEL, local_files_only=True, trust_remote_code=False,
                                                use_safetensors=True, attn_implementation="sdpa")
        self.model.eval().to(self.device, dtype=torch.float16 if self.device == "mps" else torch.float32)

    def encode(self, texts, query=False):
        torch = self.torch
        prefix = CONFIG["query_prefix"] if query else CONFIG["document_prefix"]
        prepared = [prefix+t for t in texts]
        raw = self.tokenizer(prepared, truncation=False, return_length=True, verbose=False)
        lengths = raw["length"]
        inputs = self.tokenizer(prepared, max_length=CONFIG["max_length"], padding=True,
                                truncation=True, return_tensors="pt").to(self.device)
        with torch.inference_mode():
            outputs = self.model(**inputs)
            hidden = outputs.last_hidden_state.float().masked_fill(~inputs["attention_mask"][..., None].bool(), 0.0)
            pooled = hidden.sum(dim=1)/inputs["attention_mask"].sum(dim=1)[..., None]
            vectors = torch.nn.functional.normalize(pooled, p=2, dim=1)
            result = vectors.cpu().numpy().astype(np.float32)
        if result.shape != (len(texts), CONFIG["dimension"]) or not np.all(np.isfinite(result)):
            raise ValueError("Invalid encoder output")
        return result, lengths
