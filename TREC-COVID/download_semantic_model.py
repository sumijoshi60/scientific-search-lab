"""Pin a model revision and fetch only inference/tokenizer files into this project."""

import os
from datetime import datetime, timezone
from importlib.metadata import version

from semantic_core import CONFIG, MODEL, sha, write_json


def main():
    if MODEL.exists():
        raise FileExistsError("Refusing to overwrite model snapshot")
    os.environ["HF_HUB_DISABLE_XET"] = "1"
    os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
    from huggingface_hub import HfApi, snapshot_download
    info = HfApi().model_info(CONFIG["model_id"])
    allowed = ["config.json", "model.safetensors", "tokenizer.json", "tokenizer_config.json",
               "special_tokens_map.json", "vocab.txt", "README.md", "modules.json", "config_sentence_transformers.json",
               "*/config.json", "*/model.safetensors", "*/tokenizer.json", "*/tokenizer_config.json"]
    assert any(s.rfilename.endswith("model.safetensors") for s in info.siblings)
    snapshot_download(CONFIG["model_id"], revision=info.sha, allow_patterns=allowed,
                       local_dir=MODEL, cache_dir=MODEL.parent/"semantic_download_cache")
    files = {str(p.relative_to(MODEL)):sha(p) for p in sorted(MODEL.rglob('*'))
             if p.is_file() and '.cache' not in p.relative_to(MODEL).parts}
    write_json(MODEL/"manifest.json", dict(model_id=CONFIG["model_id"], revision=info.sha,
               downloaded_at_utc=datetime.now(timezone.utc).isoformat(), files_sha256=files,
               versions={n:version(n) for n in ["torch","transformers","sentence-transformers","numpy","tokenizers","huggingface-hub","safetensors"]}))
    print((MODEL/"manifest.json").read_text(), flush=True)


if __name__ == "__main__":
    main()
