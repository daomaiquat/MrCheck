"""Fetch official benchmark and reference corpora with pinned source revisions."""
from pathlib import Path
import argparse
import json
import requests
from huggingface_hub import HfApi, hf_hub_download
from common.manifest import file_sha256, write_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lock", default="data/vi/snapshots/week1_sources.json")
    args = parser.parse_args()
    lock_path = Path(args.lock)
    locked = json.loads(lock_path.read_text(encoding="utf-8")) if lock_path.exists() else {}
    root = Path("data/vi/raw")
    root.mkdir(parents=True, exist_ok=True)
    provenance = {}
    sources = [("VSEC2021/VSEC", "Dataset/VSEC.jsonl", "VSEC.jsonl"),
               ("ngxtnhi/ViLexNorm", "data/dev.csv", "ViLexNorm/dev.csv"),
               ("ngxtnhi/ViLexNorm", "data/test.csv", "ViLexNorm/test.csv")]
    for repo, source, target in sources:
        if target in locked:
            revision = locked[target]["revision"]
        else:
            response = requests.get(f"https://api.github.com/repos/{repo}/commits/main", timeout=30)
            response.raise_for_status()
            revision = response.json()["sha"]
        url = f"https://raw.githubusercontent.com/{repo}/{revision}/{source}"
        response = requests.get(url, timeout=60)
        response.raise_for_status()
        target_path = Path(target)
        if target.startswith("ViLexNorm/"):
            target_path = Path("vilexnorm", target_path.name)
        path = root / target_path
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(response.content)
        provenance[target] = {"url": url, "revision": revision, "sha256": file_sha256(path)}
        if target in locked and provenance[target]["sha256"] != locked[target]["sha256"]:
            raise ValueError(f"Source hash mismatch: {target}")
        print(f"Downloaded {target}", flush=True)
        write_json(root / "provenance.json", provenance)
    api = HfApi()
    for repo, names in [("bmd1905/error-correction-vi", ["vi_processed.csv"]),
                        ("nrl-ai/vn-spell-correction-train", ["train.jsonl", "val.jsonl"])]:
        revision = (locked[f"{repo}/{names[0]}"]["revision"]
                    if f"{repo}/{names[0]}" in locked else api.dataset_info(repo).sha)
        local = root / repo.replace("/", "--")
        for name in names:
            path = Path(hf_hub_download(repo, name, repo_type="dataset", revision=revision, local_dir=local))
            provenance[f"{repo}/{name}"] = {"revision": revision, "sha256": file_sha256(path)}
            if f"{repo}/{name}" in locked and provenance[f"{repo}/{name}"]["sha256"] != locked[f"{repo}/{name}"]["sha256"]:
                raise ValueError(f"Source hash mismatch: {repo}/{name}")
            print(f"Downloaded {repo}/{name}", flush=True)
            write_json(root / "provenance.json", provenance)


if __name__ == "__main__":
    main()
