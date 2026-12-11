"""Fetch only the pinned Ettin model components; omit alternative exports."""
import hashlib
import json
import os
from pathlib import Path
import shutil

HERE = Path(__file__).resolve().parent
PROTOCOL = json.loads((HERE/'protocol.json').read_text())

if __name__ == '__main__':
    if (HERE/'model_manifest.json').exists():
        raise FileExistsError('Pinned model already downloaded')
    if shutil.disk_usage(HERE).free < 2*2**30:
        raise ValueError('Insufficient disk headroom')
    os.environ['HF_HUB_DISABLE_XET'] = '1'
    os.environ['HF_HUB_DISABLE_TELEMETRY'] = '1'
    from huggingface_hub import snapshot_download
    path = Path(snapshot_download(PROTOCOL['model_id'], revision=PROTOCOL['revision'],
        local_dir=HERE/'model', cache_dir=HERE/'download_cache',
        allow_patterns=['README.md','config.json','config_sentence_transformers.json',
                        'sentence_bert_config.json','modules.json','tokenizer.json',
                        'tokenizer_config.json','model.safetensors','1_Pooling/*',
                        '2_Dense/*','3_LayerNorm/*','4_Dense/*']))
    files = [f for f in path.rglob('*') if f.is_file() and '.cache' not in f.parts]
    hashes = {str(f.relative_to(path)):hashlib.sha256(f.read_bytes()).hexdigest() for f in files}
    expected = '1fb540f3ad6cd4d4e4c5cfe3be48586f1fd50ae80578f2d430d1b74f5d52d95e'
    if hashes['model.safetensors'] != expected:
        raise ValueError('Backbone checksum differs from pinned metadata')
    manifest = dict(model_id=PROTOCOL['model_id'],revision=PROTOCOL['revision'],
                    bytes=sum(f.stat().st_size for f in files),files_sha256=hashes)
    (HERE/'model_manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    print('Pinned files:',len(files),'bytes:',manifest['bytes'],flush=True)
