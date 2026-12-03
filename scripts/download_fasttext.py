"""Download the official cc.vi.300 binary and verify the gzip stream."""
import argparse
import gzip
from pathlib import Path
import shutil
import requests
from common.manifest import file_sha256, write_json

URL = "https://dl.fbaipublicfiles.com/fasttext/vectors-crawl/cc.vi.300.bin.gz"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", default="artifacts/models/fasttext")
    args = parser.parse_args()
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    archive = out / "cc.vi.300.bin.gz"
    binary = out / "cc.vi.300.bin"
    if not archive.exists():
        partial = archive.with_suffix(".gz.partial")
        with requests.get(URL, stream=True, timeout=(20, 120)) as response:
            response.raise_for_status()
            expected = int(response.headers.get("Content-Length", 0))
            size = last = 0
            with partial.open("wb") as stream:
                for chunk in response.iter_content(4 * 1024 * 1024):
                    stream.write(chunk)
                    size += len(chunk)
                    if size - last >= 256 * 1024 * 1024:
                        print(f"FastText: {size / 1e9:.2f}/{expected / 1e9:.2f} GB", flush=True)
                        last = size
            if expected and size != expected:
                raise ValueError("Incomplete FastText download")
        partial.rename(archive)
    if not binary.exists():
        partial = binary.with_suffix(".bin.partial")
        with gzip.open(archive, "rb") as source, partial.open("wb") as target:
            shutil.copyfileobj(source, target, length=4 * 1024 * 1024)
        partial.rename(binary)
    write_json(out / "provenance.json", {"url": URL, "license": "CC-BY-SA-3.0",
               "archive_sha256": file_sha256(archive), "binary_sha256": file_sha256(binary)})
    print(str(binary), flush=True)


if __name__ == "__main__":
    main()
