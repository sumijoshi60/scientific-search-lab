"""Download only pinned modular weights and tokenizer, checking manifest hashes."""
import hashlib
import json
import os
from pathlib import Path
import shutil

HERE = Path(__file__).resolve().parent


if __name__=='__main__':
    if (HERE/'model_manifest.json').exists():raise FileExistsError('Model already downloaded')
    if shutil.disk_usage(HERE).free<2*2**30:raise ValueError('Insufficient disk headroom')
    os.environ['HF_HUB_DISABLE_XET']='1'
    os.environ['HF_HUB_DISABLE_TELEMETRY']='1'
    from huggingface_hub import snapshot_download
    manifest = json.loads((HERE/'remote_manifest.json').read_text())
    names = ['README.md','config.json','config_sentence_transformers.json',
             'sentence_bert_config.json','modules.json','model.safetensors',
             'tokenizer.json','tokenizer_config.json','1_Pooling/config.json',
             '2_Dense/config.json','2_Dense/model.safetensors','3_LayerNorm/config.json',
             '3_LayerNorm/model.safetensors','4_Dense/config.json','4_Dense/model.safetensors']
    path = Path(snapshot_download(manifest['model_id'],revision=manifest['revision'],
        local_dir=HERE/'model',cache_dir=HERE/'download_cache',allow_patterns=names))
    files = {f['rfilename']:f for f in manifest['files']}
    hashes = {}
    for name in names:
        content = (path/name).read_bytes()
        checksum = hashlib.sha256(content).hexdigest()
        if len(content)!=files[name]['size']:raise ValueError('Size mismatch: '+name)
        expected = files[name].get('lfs',{}).get('sha256')
        if expected is not None and checksum!=expected:raise ValueError('Weight hash mismatch: '+name)
        hashes[name] = checksum
    report = dict(model_id=manifest['model_id'],revision=manifest['revision'],
                  bytes=sum((path/n).stat().st_size for n in names),files_sha256=hashes)
    (HERE/'model_manifest.json').write_text(json.dumps(report,indent=2)+'\n')
    print('Verified',len(names),'files;',report['bytes'],'bytes',flush=True)
