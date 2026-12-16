"""
Script to re-score AL-QASIDA evaluation outputs with echoed prompts stripped.
Cleanly fixed so:
  - `prep_feature_data` imports reliably from `../analysis` without ModuleNotFoundError
  - ALDi, NADI, and fastText models are loaded lazily ONCE (shared across dialects)
  - Works directly on `../llm_outputs/*/*_samples.csv` (and supports --outputs-dir, --cpu, --run-filter)
  - Preserves and re-computes MT chrF / chrF++ / spBLEU alongside ADI2 / ALDi / NADI / LID
"""

import argparse
import glob
import os
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
from tqdm import tqdm

# Ensure both `al-qasida/` and `al-qasida/analysis/` are on sys.path
current_dir = os.path.dirname(os.path.abspath(__file__))
parent_dir = os.path.abspath(os.path.join(current_dir, ".."))
analysis_dir = os.path.join(parent_dir, "analysis")
for _p in (current_dir, parent_dir, analysis_dir):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from evaluator import (
    BaseEvaluator,
    _sentence_chrf_scores,
    chrf_corpus_score,
    chrfpp_corpus_score,
    spbleu_corpus_score,
)
from prep_feature_data import df2prompts, df2responses

DIALECTS = ["dza", "egy", "syr", "sau", "mar", "sdn", "pse", "kwt"]

GENRE_MAP = {
    "btec/madar26": "BTEC",
    "wiki/flores": "FLORES",
    "music/habibi": "HABIBI",
    "tweets/nadi2023": "TWEET",
    "hehe": "Cohere",
    "okapi": "Okapi",
    "sharegpt": "ShareGPT",
}

_SHARED_MODELS: Dict[str, object] = {}


class ScoreCorrector(BaseEvaluator):
    """Re-scores completions after stripping echoed prompts, sharing scoring models in memory."""

    def __init__(self, dialect: str, target_lang: str = "ara", use_cpu: bool = False):
        self.use_cpu = use_cpu or (not torch.cuda.is_available())
        self.device = "cpu" if self.use_cpu else "cuda:0"
        self.dialect = dialect
        self.target_lang = target_lang

        cache_key = self.device
        if cache_key not in _SHARED_MODELS:
            aldi_model, aldi_tok = self.load_aldi()
            nadi_model, nadi_tok = self.load_nadi()
            lid_model = self.load_lid()
            _SHARED_MODELS[cache_key] = (aldi_model, aldi_tok, nadi_model, nadi_tok, lid_model)

        (
            self.aldi_model,
            self.aldi_tokenizer,
            self.nadi_model,
            self.nadi_tokenizer,
            self.lid_model,
        ) = _SHARED_MODELS[cache_key]

    def redo_eval(self, prompts: List[str], completions: List[str]):
        all_scores = {
            "acc": [],
            "prob": [],
            "macro_prob": [],
            "dialectness": [],
            "score": [],
            "macro_score": [],
        }
        clean_prompts = [self.extract_prompt_str(p) for p in prompts]
        clean_completions = [self._clean_str(c) for c in completions]

        for idx in tqdm(range(len(clean_completions))):
            prompt = clean_prompts[idx] if idx < len(clean_prompts) else ""
            completion = clean_completions[idx]
            if prompt and completion.startswith(prompt):
                completion = completion[len(prompt) :].strip()
            elif prompt and prompt in completion:
                completion = completion.replace(prompt, "").replace("  ", " ").strip()

            lang_id = self.run_lid(completion) if completion else 0
            if not lang_id or self.target_lang != "ara" or self.dialect == "msa":
                prob, macro_prob, dialectness, score, macro_score = 0.0, 0.0, 0.0, 0.0, 0.0
            else:
                prob, macro_prob = self.run_nadi(completion, self.dialect)
                dialectness = self.run_aldi(completion)
                score = prob * dialectness
                macro_score = macro_prob * dialectness

            all_scores["acc"].append(float(lang_id))
            all_scores["prob"].append(prob)
            all_scores["macro_prob"].append(macro_prob)
            all_scores["dialectness"].append(dialectness)
            all_scores["score"].append(score)
            all_scores["macro_score"].append(macro_score)

        mean_score_dict = {
            key: [float(np.mean(all_scores[key])) if all_scores[key] else 0.0]
            for key in all_scores
        }
        return mean_score_dict, all_scores

    def __call__(self, prompts: List[str], completions: List[str]):
        return self.redo_eval(prompts, completions)


def parse_sample_csv_meta(fn: str) -> Tuple[str, str, str, str, int]:
    """Parse `<outputs>/<run>_<task>/Dialect{ID|MT}_<GENRE>_<dialect>_samples.csv`."""
    csv_name = os.path.basename(fn)
    parts = csv_name.split("_")
    if len(parts) < 4 or parts[-1] != "samples.csv":
        raise ValueError(f"Unexpected samples CSV filename format: {csv_name}")
    genre = parts[1]
    dialect = "_".join(parts[2:-1])

    dir_name = os.path.basename(os.path.dirname(fn))
    nshot = 5 if dir_name.endswith("5-shot") else 0
    dir_tokens = dir_name.split("_")
    task = dir_tokens[-1].split("-")[0]
    model = "_".join(dir_tokens[:-1])
    return model, task, genre, dialect, nshot


def get_csv_prompts_completions(df: pd.DataFrame, nshot: int, task: str = "monolingual"):
    if "prompts" in df.columns:
        prompts = ["" if pd.isna(p) else str(p) for p in df["prompts"].tolist()]
    elif "_raw_turns" in df.columns:
        if task == "monolingual":
            prompts = list(df2prompts(df, nshot))
        elif task == "crosslingual":
            delim = "1" * 100 if nshot else "0" * 100
            prompts = list(df2prompts(df, nshot, shot_delim=delim))
        else:
            prompts = list(df2prompts(df, nshot, shot_delim="0" * 100))
    else:
        prompts = [""] * len(df)

    completions = list(df2responses(df))
    return prompts, completions


def rescore_outputs_dir(
    outputs_dir: str = "../llm_outputs",
    run_filter: Optional[str] = None,
    dialects: Optional[List[str]] = None,
    use_cpu: bool = False,
) -> int:
    """Re-score every `*_samples.csv` under `outputs_dir` and update sibling `*_metrics.csv`."""
    pattern = os.path.join(outputs_dir, "*", "*_samples.csv")
    filenames = sorted(glob.glob(pattern))
    if run_filter:
        matched = []
        for f in filenames:
            folder_name = os.path.basename(os.path.dirname(f))
            try:
                parsed_model = parse_sample_csv_meta(f)[0]
            except Exception:
                parsed_model = folder_name
            if parsed_model == run_filter or folder_name == run_filter:
                matched.append(f)
        filenames = matched

    if not filenames:
        print(
            f"[INFO] No '*_samples.csv' files found under '{outputs_dir}'"
            + (f" matching '{run_filter}'" if run_filter else "")
            + ". Nothing to re-score.",
            flush=True,
        )
        return 0

    rescored = 0
    for fn in filenames:
        model, task, genre, dialect_tag, nshot = parse_sample_csv_meta(fn)
        target_dialect = dialect_tag.split("-")[-1] if "-" in dialect_tag else dialect_tag
        target_lang = "eng" if target_dialect == "eng" else "ara"

        if dialects and dialect_tag not in dialects and target_dialect not in dialects:
            continue

        print(
            f"[RESCORE] {os.path.basename(os.path.dirname(fn))} / {os.path.basename(fn)} "
            f"(target={target_dialect}, lang={target_lang})",
            flush=True,
        )
        df = pd.read_csv(fn)
        prompts, completions = get_csv_prompts_completions(df, nshot=nshot, task=task)

        scorer = ScoreCorrector(
            dialect=target_dialect, target_lang=target_lang, use_cpu=use_cpu
        )
        mean_score_dict, all_scores = scorer(prompts, completions)

        for col in ("acc", "prob", "macro_prob", "dialectness", "score", "macro_score"):
            df[col] = all_scores[col]

        # Re-compute MT metrics when reference translations exist
        if task.lower() == "mt" and "refs" in df.columns:
            refs = ["" if pd.isna(r) else str(r) for r in df["refs"].tolist()]
            spb = spbleu_corpus_score(labels=refs, generations=completions)
            chrf = chrf_corpus_score(labels=refs, generations=completions)
            chrfpp = chrfpp_corpus_score(labels=refs, generations=completions)
            for k, v in {**spb, **chrf, **chrfpp}.items():
                mean_score_dict[k] = [float(v) if v is not None else float("nan")]
            s_chrf, s_chrfpp = _sentence_chrf_scores(labels=refs, generations=completions)
            df["chrf"] = s_chrf
            df["chrf++"] = s_chrfpp

        metric_df = pd.DataFrame(mean_score_dict)
        out_metric_fn = fn.replace("_samples.csv", "_metrics.csv")

        df.to_csv(fn, index=False)
        metric_df.to_csv(out_metric_fn, index=False)
        print(f"  -> updated {fn}", flush=True)
        print(f"  -> updated {out_metric_fn}", flush=True)
        rescored += 1

    print(f"[DONE] Re-scored {rescored} sample file(s).", flush=True)
    return rescored


def main():
    parser = argparse.ArgumentParser(
        description="Re-score AL-QASIDA evaluation samples with prompt stripping."
    )
    parser.add_argument(
        "--outputs-dir",
        type=str,
        default=os.path.join(parent_dir, "llm_outputs"),
        help="Directory containing `<run>_<task>/*_samples.csv` folders",
    )
    parser.add_argument(
        "--run-filter",
        type=str,
        default=None,
        help="Optional substring filter on output folder names (e.g. 'nilechat' or 'tiny-test')",
    )
    parser.add_argument(
        "--dialects",
        nargs="+",
        default=None,
        help="Optional dialect filter (e.g. egy egy-eng)",
    )
    parser.add_argument(
        "--cpu",
        action="store_true",
        help="Force CPU execution for ALDi and NADI scorers",
    )
    args = parser.parse_args()

    rescore_outputs_dir(
        outputs_dir=args.outputs_dir,
        run_filter=args.run_filter,
        dialects=args.dialects,
        use_cpu=args.cpu,
    )


if __name__ == "__main__":
    main()
