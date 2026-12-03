"""Download pinned Week-1 models into the workspace, never execute remote code."""
import argparse
from pathlib import Path
from huggingface_hub import HfApi, snapshot_download
from common.manifest import write_json

REVISIONS = {"bmd1905/vietnamese-correction-v2": "a3d342348d39d87622aa58aabd07de38ade8c17b",
             "keepitreal/vietnamese-sbert": "a9467ef2ef47caa6448edeabfd8e5e5ce0fa2a23"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", default="artifacts/models")
    args = parser.parse_args()
    root = Path(args.output)
    models = {}
    for model_id, revision in REVISIONS.items():
        info = HfApi().model_info(model_id, revision=revision)
        names = {f.rfilename for f in info.siblings}
        weights = "*.safetensors" if any(n.endswith(".safetensors") for n in names) else "pytorch_model.bin"
        local = root / model_id.replace("/", "--")
        print(f"Downloading {model_id}@{info.sha}", flush=True)
        snapshot_download(model_id, revision=info.sha, local_dir=local,
                          allow_patterns=[weights, "*.json", "*.txt", "*.model", "*.bpe", "*.codes"])
        models[model_id] = {"revision": info.sha, "path": str(local)}
        write_json(root / "revisions.json", models)


if __name__ == "__main__":
    main()
