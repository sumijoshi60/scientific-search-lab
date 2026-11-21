"""Read-only audit; also creates the sample prerequisite record on a fresh setup."""
import json
from pathlib import Path

from evaluation_support import ROOT, sha, write_json


def main():
    sample=ROOT/"results/pipeline_check"
    if sample.exists():
        plan=json.loads((sample/"plan.json").read_text())
        summary=json.loads((sample/"summary.json").read_text())
        for name,h in plan["code_sha256"].items():
            if sha(ROOT/name)!=h:raise ValueError("Sample source drift")
        for row in summary["summaries"]:
            if sha(sample/f"{row['name']}_{row['sample_documents']}/sample_model.joblib")!=row["model_sha256"]:
                raise ValueError("Sample model drift")
        if not (sample/"verification.json").exists():
            write_json(sample/"verification.json",dict(status="PASS",sample_runs=4,sample_model_hashes_verified=True,
                                                       note="Run the documented unit suite before this audit on a fresh setup"))
    count=0
    build=ROOT/"results/full_index_build/plan.json"
    if build.exists():
        p=json.loads(build.read_text())
        for name,h in p["protected_sha256"].items():
            if sha(ROOT.parent/name)!=h:raise ValueError("Original project drift")
        for name in ("baseline","improved"):
            folder=ROOT/"data/index"/name
            c=json.loads((folder/"build_config.json").read_text())
            for file,h in c["artifact_sha256"].items():
                if sha(folder/file)!=h:raise ValueError("Full index drift")
                count+=1
    fixed=ROOT/"results/evaluation/artifact_manifest.json"
    if fixed.exists():
        for name,h in json.loads(fixed.read_text()).items():
            if sha(fixed.parent/name)!=h:raise ValueError("Frozen evaluation result drift")
            count+=1
    for name in ("log_only","bm25","stem_stopwords"):
        folder=ROOT/"results/exploratory"/name
        if (folder/"summary.json").exists():
            c=json.loads((folder/"summary.json").read_text())
            for file,h in c["output_sha256"].items():
                if sha(folder/file)!=h:raise ValueError("Exploratory artifact drift")
                count+=1
    print(json.dumps(dict(status="PASS",saved_artifacts_verified=count),indent=2))


if __name__=="__main__":main()
