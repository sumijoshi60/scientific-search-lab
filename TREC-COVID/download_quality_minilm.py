"""Download a pinned small cross-encoder into a separate experiment directory."""
import hashlib
import json
import os
from pathlib import Path
import shutil

ROOT=Path(__file__).resolve().parent
HERE=ROOT/'resource_pilots/cross_encoder_minilm'
REVISION='233902d25c440f23af6f7d6e94d2946bac0bee0a'


if __name__=='__main__':
    if (HERE/'model_manifest.json').exists():raise FileExistsError('MiniLM snapshot is already present')
    if shutil.disk_usage(ROOT).free<2*2**30:raise ValueError('Insufficient disk headroom')
    os.environ['HF_HUB_DISABLE_XET']='1';os.environ['HF_HUB_DISABLE_TELEMETRY']='1'
    from huggingface_hub import snapshot_download
    HERE.mkdir(exist_ok=True)
    path=Path(snapshot_download('cross-encoder/ms-marco-MiniLM-L6-v2',revision=REVISION,local_dir=HERE/'model',
        cache_dir=HERE/'download_cache',allow_patterns=['model.safetensors','config.json','tokenizer.json',
        'tokenizer_config.json','special_tokens_map.json','vocab.txt','README.md']))
    hashes={p.name:hashlib.file_digest(p.open('rb'),'sha256').hexdigest() for p in path.iterdir() if p.is_file()}
    manifest=dict(model_id='cross-encoder/ms-marco-MiniLM-L6-v2',revision=REVISION,files_sha256=hashes,
        bytes=sum((path/n).stat().st_size for n in hashes))
    (HERE/'model_manifest.json').write_text(json.dumps(manifest,indent=2)+'\n');print(json.dumps(manifest),flush=True)
