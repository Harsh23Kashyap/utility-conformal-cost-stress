"""Download the nine released input files (about 25 MB) into the shared cache folder and check their sha256.

Usage, from the package folder: python3 scripts/fetch_inputs.py
Files already present are only checked. Exits 1 if any hash differs. Standard library only.
"""
import hashlib
import sys
import urllib.request
from pathlib import Path

PKG = Path(__file__).resolve().parents[1]
DEST = PKG.parents[1] / "cache" / "datasets" / "hf-cmpatino-utility_driven_prediction-fe7136c"
REVISION = "fe7136c53f44af43b0dc598b809fee35622b9ac0"
URL = "https://huggingface.co/datasets/cmpatino/utility_driven_prediction/resolve/{rev}/utility_input_artifacts/{rel}"

SHA256 = {
    "init_scores_fitzpatrick_clean/model_predictions.npy": "76afbe76d8b8fa093ce48a4814645865e5ea4f81d4a4a6ebd6506179579091b4",
    "init_scores_fitzpatrick_clean/labels.npy": "70b7ca0b65d38250180f0ce8a71315ceaf84bc367a45ebca25c76ce5bce88763",
    "init_scores_fitzpatrick_clean/metadata.json": "714d1f63b85449e03e1de640f7af63a405913509a50c6df8300b87f1866008aa",
    "init_scores_fitzpatrick/model_predictions.npy": "e89620feee7e1d4c08a5b3dcae869bc62e2ee657cdb0eb5ba95b3e5f870282d4",
    "init_scores_fitzpatrick/labels.npy": "89baefb5bdb76f06e97af74564d29d5711d19ebc2eaf8b54d91891a30f2c0789",
    "init_scores_fitzpatrick/metadata.json": "cd340ad5346ce8efab238d7005490e0d133f73464074b1637d90ab317c104518",
    "init_scores_cifar/model_predictions.npy": "ce6ef9d8f890552b9e5b4604bd34af51abb61238d7c8e23af26e727dd88ec443",
    "init_scores_cifar/labels.npy": "233cdd4afc94cd00f3ddec6f8640168bf76a6872168cf6c5a9990ac9f144be3b",
    "init_scores_cifar/metadata.json": "19c626ea1499657bdfec820bc20522ccb6b2f84aef42e643451cfc48d1a75183",
}


def main():
    bad = []
    for rel, want in SHA256.items():
        path = DEST / rel
        if not path.exists():
            path.parent.mkdir(parents=True, exist_ok=True)
            tmp = path.with_suffix(path.suffix + ".part")
            urllib.request.urlretrieve(URL.format(rev=REVISION, rel=rel), tmp)
            tmp.rename(path)
        got = hashlib.sha256(path.read_bytes()).hexdigest()
        if got != want:
            bad.append(rel)
            print(f"MISMATCH {rel} {got}")
    if bad:
        sys.exit(1)
    print(f"PASS inputs: {len(SHA256)} of {len(SHA256)} sha256 match")


if __name__ == "__main__":
    main()
