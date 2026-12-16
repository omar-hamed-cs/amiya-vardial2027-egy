"""
Download FLORES dev split cleanly for AL-QASIDA (AMIYA Shared Task compliant).

AMIYA Data Compliance:
  - Strictly uses the `dev` split (NEVER `devtest`).
  - Compatible with both `datasets>=4.0` (parquet-backed `openlanguagedata/flores_plus`
    or `facebook/flores` tarball) and legacy `datasets 3.x`.
"""

import argparse
import os
import tarfile
from pathlib import Path
from typing import List, Optional

from datasets import load_dataset
from huggingface_hub import hf_hub_download

SPLIT = "dev"  # Strictly dev for AMIYA shared task (NEVER devtest)

DA_ISO_CODES = [
    "ary",  # Moroccan Arabic
    "arz",  # Egyptian Arabic
    "ajp",  # South Levantine (Palestinian) Arabic
    "apc",  # North Levantine (Syrian) Arabic
    "ars",  # Najdi (Saudi) Arabic
]


def _resolve_token() -> Optional[str]:
    for key in ("HF_TOKEN", "HUGGINGFACE_HUB_TOKEN"):
        tok = os.environ.get(key)
        if tok and tok.strip():
            return tok.strip()
    return None


def _get_lines_from_flores_plus(iso: str, script: str, split: str = SPLIT) -> List[str]:
    """Load from parquet-native openlanguagedata/flores_plus (works on datasets 4.x)."""
    flores_code = f"{iso}_{script}"
    data = load_dataset(
        "openlanguagedata/flores_plus",
        flores_code,
        split=split,
        token=_resolve_token(),
    )
    text_col = "text" if "text" in data.column_names else "sentence"
    return [str(datum[text_col]).strip() + "\n" for datum in data]


def _get_lines_from_facebook_tarball(iso: str, script: str, split: str = SPLIT) -> List[str]:
    """Download facebook/flores tarball directly (bypasses datasets 4.x script restriction)."""
    flores_code = f"{iso}_{script}"
    tar_path = hf_hub_download(
        repo_id="facebook/flores",
        filename="flores200_dataset.tar.gz",
        repo_type="dataset",
        token=_resolve_token(),
    )
    member_suffix = f"{split}/{flores_code}.{split}"
    with tarfile.open(tar_path, "r:gz") as tf:
        matches = [m for m in tf.getmembers() if m.name.endswith(member_suffix)]
        if not matches:
            raise FileNotFoundError(f"Could not locate {member_suffix} inside {tar_path}")
        f = tf.extractfile(matches[0])
        assert f is not None
        return [line.decode("utf-8").strip() + "\n" for line in f.readlines()]


def _get_lines_legacy(iso: str, script: str, split: str = SPLIT) -> List[str]:
    flores_code = f"{iso}_{script}"
    data = load_dataset(
        "facebook/flores",
        flores_code,
        split=split,
        token=_resolve_token(),
        trust_remote_code=True,
    )
    return [str(datum["sentence"]).strip() + "\n" for datum in data]


def get_lines(iso: str, script: str, split: str = SPLIT) -> List[str]:
    assert split == "dev", "AMIYA compliance: only FLORES `dev` split is permitted!"
    errors = []
    for loader_name, loader in (
        ("openlanguagedata/flores_plus", _get_lines_from_flores_plus),
        ("facebook/flores tarball", _get_lines_from_facebook_tarball),
        ("facebook/flores legacy", _get_lines_legacy),
    ):
        try:
            return loader(iso, script, split=split)
        except Exception as exc:
            errors.append(f"{loader_name}: {exc}")
    raise RuntimeError(
        f"Failed to download FLORES {iso}_{script} ({split}). Errors:\n  - "
        + "\n  - ".join(errors)
    )


def main(iso_codes: Optional[List[str]] = None, verbose: bool = True, split: str = SPLIT):
    assert split == "dev", "AMIYA compliance: do NOT use devtest!"
    codes = iso_codes or (DA_ISO_CODES + ["arb", "eng"])
    out_dir = Path(f"bitexts/flores200_dataset/{split}")
    out_dir.mkdir(parents=True, exist_ok=True)

    for iso in codes:
        script = "Latn" if iso == "eng" else "Arab"
        flores_code = f"{iso}_{script}"
        out_file = out_dir / f"{flores_code}.{split}"
        try:
            lines = get_lines(iso, script, split=split)
        except Exception as exc:
            if iso == "ajp":
                print(f"[WARN] Skipping optional dialect {flores_code}: {exc}")
                continue
            raise
        out_file.write_text("".join(lines), encoding="utf-8")
        if verbose:
            print(f"Written {out_file} ({len(lines)} lines)")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Download FLORES dev split for AL-QASIDA")
    parser.add_argument(
        "--egy-only",
        action="store_true",
        help="Download only Egyptian Arabic (arz), MSA (arb), and English (eng)",
    )
    args = parser.parse_args()
    selected = ["arz", "arb", "eng"] if args.egy_only else None
    main(iso_codes=selected, split=SPLIT)
