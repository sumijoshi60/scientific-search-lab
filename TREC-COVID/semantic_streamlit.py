"""Isolated semantic worker for the existing Streamlit Python environment."""

import json
import math
import subprocess
import tempfile

from semantic_core import ROOT, OUT, INDEX, MODEL, sha


def semantic_signature():
    protocol_path = OUT / "protocol.json"
    protocol = json.loads(protocol_path.read_text())
    for name, expected in protocol["source_sha256"].items():
        if sha(ROOT.parent/name) != expected:
            raise ValueError("Evaluated semantic/hybrid source changed")
    paths = [INDEX/"embeddings.npy", ROOT/"data/raw/corpus.jsonl"]
    manifest = json.loads((MODEL/"manifest.json").read_text())
    paths.extend(MODEL/name for name in manifest["files_sha256"])
    return (sha(protocol_path), sha(INDEX/"index_config.json"), sha(MODEL/"manifest.json"),
            tuple((str(p),p.stat().st_size,p.stat().st_mtime_ns) for p in paths))


def semantic_candidates(query):
    with tempfile.TemporaryDirectory(prefix="streamlit-semantic-") as folder:
        output = folder + "/results.json"
        try:
            subprocess.run([str(ROOT/".venv-semantic/bin/python"), str(ROOT/"build_semantic_index.py"),
                            "--query", query, "--output", output], check=True,
                           capture_output=True, text=True, timeout=180)
        except subprocess.CalledProcessError as error:
            raise ValueError("Semantic search could not run: " + error.stderr[-1200:]) from error
        except subprocess.TimeoutExpired as error:
            raise ValueError("Semantic search timed out while loading or retrieving.") from error
        with open(output) as stream:
            data = json.load(stream)
    rows = data["rankings"]
    if (data["query"] != query or len(rows)>1000 or len({d for d,_ in rows}) != len(rows)
            or any(not math.isfinite(s) for _,s in rows)):
        raise ValueError("Invalid semantic worker response")
    return data
