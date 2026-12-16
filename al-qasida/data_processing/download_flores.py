"""
Download FLORES dev split cleanly for AL-QASIDA (AMIYA Shared Task compliant).

AMIYA Data Compliance:
  - Strictly uses the `dev` split (NEVER `devtest`).
  - Uses native Parquet loading on both `facebook/flores` and `openlanguagedata/flores_plus`
    so it works seamlessly on `datasets>=4.0` (no legacy loading scripts or tarballs)
    regardless of which gated FLORES repository license the user accepted on Hugging Face.
"""

import argparse
import os
from pathlib import Path
from typing import List, Optional

from datasets import load_dataset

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


def _get_lines_from_hf_parquet(repo_id: str, iso: str, script: str, split: str = SPLIT) -> List[str]:
    """Load native Parquet FLORES dev split (compatible with datasets 3.x & 4.x)."""
    flores_code = f"{iso}_{script}"
    data = load_dataset(
        repo_id,
        flores_code,
        split=split,
        token=_resolve_token(),
    )
    text_col = "text" if "text" in data.column_names else "sentence"
    return [str(datum[text_col]).strip() + "\n" for datum in data]


def get_lines(iso: str, script: str, split: str = SPLIT) -> List[str]:
    assert split == "dev", "AMIYA compliance: only FLORES `dev` split is permitted!"
    errors = []
    for repo_id in ("openlanguagedata/flores_plus", "facebook/flores"):
        try:
            return _get_lines_from_hf_parquet(repo_id, iso, script, split=split)
        except Exception as exc:
            errors.append(f"{repo_id}: {exc}")
    raise RuntimeError(
        f"Failed to download FLORES {iso}_{script} ({split}). "
        "Accept the gated dataset license on Hugging Face for either "
        "https://huggingface.co/datasets/openlanguagedata/flores_plus or "
        "https://huggingface.co/datasets/facebook/flores and ensure HF_TOKEN is set.\nErrors:\n  - "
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
