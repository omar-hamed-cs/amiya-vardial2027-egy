#!/usr/bin/env python3
"""
Reproducible A100 LoRA / QLoRA fine-tuning script for UBC-NLP/NileChat-3B
(or UBC-NLP/NileChat-3B-Base) on approved AMIYA Open Track Egyptian Arabic data
(default HF dataset: `ptrdvn/kakugo-arz`, Apache-2.0).

Features:
  - Fixed seed (default: 42) for reproducible splits, weight init, and training order
  - Native bfloat16 LoRA on A100 (or optional --use-4bit NF4 QLoRA via bitsandbytes)
  - Strict AMIYA data-compliance guard blocking off-limits evaluation datasets
    (FLORES devtest, MADAR-26 test, Palm/PalmX, Alexandria, AL-QASIDA)
  - Flexible data loader (.jsonl / .json / .csv / .tsv / .txt / HF dataset, with
    optional `--streaming` so local dry-runs never download full datasets)
  - Clean preprocessing for chat datasets (`ptrdvn/kakugo-arz`): strips `<think>...</think>`
    reasoning traces by default, filters out non-Arabic/code-only assistant replies,
    and applies exact multi-turn assistant-only loss masking (`-100` on non-assistant tokens)
  - Saves PEFT LoRA adapter (directly compatible with al-qasida/eval/evaluator.py --lora-adapter),
    training/validation loss CSV, loss curve PNG, and full hyperparameter manifest
  - Local CPU `--dry-run` mode using `trl-internal-testing/tiny-Qwen2ForCausalLM-2.5`
"""

import argparse
import inspect
import json
import math
import os
import random
import re
import shutil
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import transformers
from datasets import Dataset, load_dataset
from peft import LoraConfig, TaskType, get_peft_model, prepare_model_for_kbit_training
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    Trainer,
    TrainerCallback,
    TrainingArguments,
)

DEFAULT_MODEL_ID = "UBC-NLP/NileChat-3B"
DEFAULT_DATASET_ID = "ptrdvn/kakugo-arz"
DRY_RUN_MODEL_ID = "trl-internal-testing/tiny-Qwen2ForCausalLM-2.5"

DEFAULT_QWEN2_CHAT_TEMPLATE = (
    "{%- for message in messages -%}"
    "<|im_start|>{{ message['role'] }}\n{{ message['content'] }}<|im_end|>\n"
    "{%- endfor -%}"
    "{%- if add_generation_prompt -%}<|im_start|>assistant\n{%- endif -%}"
)

# AMIYA Shared Task off-limits benchmark datasets (NEVER use for training!)
FORBIDDEN_DATASET_PATTERNS = [
    r"flores.*devtest",
    r"madar[-_ ]?26.*test",
    r"(?:^|[\W_])palmx?(?:[\W_]|$)",
    r"(?:^|[\W_])alexandria(?:[\W_]|$)",
    r"al[-_]?qasida",
]

ARABIC_CHAR_RE = re.compile(r"[\u0600-\u06FF\u0750-\u077F\u08A0-\u08FF]")
THINK_BLOCK_RE = re.compile(r"<think>.*?</think>\s*", flags=re.DOTALL | re.IGNORECASE)

# Original synthetic Egyptian Arabic pairs used ONLY if --dry-run is invoked without --dataset-path
DRY_RUN_SAMPLES = [
    {
        "messages": [
            {"role": "user", "content": "إزيك النهارده؟ الجو عامل إيه عندك؟"},
            {"role": "assistant", "content": "الحمد لله كويس جداً! الجو النهارده لطيف وفيه هوا حلو بالليل."},
        ]
    },
    {
        "messages": [
            {"role": "user", "content": "ممكن تقولي أروح محطة المترو إزاي من هنا؟"},
            {"role": "assistant", "content": "امشي على طول في الشارع ده لحد الإشارة، وبعدين ادخل يمين هتلاقي المحطة قدامك."},
        ]
    },
    {
        "messages": [
            {"role": "user", "content": "تنصحني بفيلم كوميدي مصري خفيف أتفرج عليه؟"},
            {"role": "assistant", "content": "ممكن تتفرج على فيلم إكس لارج أو عسل إسود، الاتنين دمهم خفيف وممتعين قوي."},
        ]
    },
    {
        "messages": [
            {"role": "user", "content": "إيه أحسن وقت أزور فيه الإسكندرية؟"},
            {"role": "assistant", "content": "أحسن وقت هو الربيع أو أول الخريف، الجو بيكون معتدل والبحر تحفة والزحمة أقل بكتير."},
        ]
    },
]


def set_seed(seed: int) -> None:
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True


def check_amiya_data_compliance(dataset_spec: Optional[str]) -> None:
    """Block accidental training on off-limits AMIYA evaluation datasets."""
    if not dataset_spec:
        return
    lower = dataset_spec.lower()
    for pat in FORBIDDEN_DATASET_PATTERNS:
        if re.search(pat, lower):
            raise ValueError(
                f"AMIYA DATA COMPLIANCE VIOLATION: Refusing to train on '{dataset_spec}' "
                f"(matched forbidden benchmark pattern '{pat}'). "
                "FLORES devtest, MADAR-26 test, Palm/PalmX, Alexandria, and AL-QASIDA prompts "
                "are strictly prohibited for training."
            )


def resolve_hf_token() -> Optional[str]:
    for key in ("HF_TOKEN", "HUGGINGFACE_HUB_TOKEN"):
        val = os.environ.get(key)
        if val and val.strip():
            return val.strip()
    return None


def _dtype_load_kwargs(dtype: torch.dtype) -> Dict[str, Any]:
    parts = [int(p) for p in transformers.__version__.split(".")[:2] if p.isdigit()]
    major_minor = tuple(parts) if len(parts) == 2 else (4, 0)
    if major_minor >= (4, 56):
        return {"dtype": dtype}
    return {"torch_dtype": dtype}


def arabic_char_ratio(text: str) -> float:
    """Return fraction of non-whitespace characters that fall in Arabic Unicode blocks."""
    non_ws = [ch for ch in text if not ch.isspace()]
    if not non_ws:
        return 0.0
    ar_count = sum(1 for ch in non_ws if ARABIC_CHAR_RE.match(ch))
    return ar_count / len(non_ws)


def clean_message_content(content: Any, strip_think_tags: bool = True) -> str:
    """Clean message text and strip optional `<think>...</think>` CoT blocks."""
    text = "" if content is None else str(content)
    if strip_think_tags:
        text = THINK_BLOCK_RE.sub("", text)
        # Guard against unclosed <think> tags if a sample was truncated upstream
        if "<think>" in text.lower() and "</think>" not in text.lower():
            return ""
    return text.strip()


def normalize_record(
    rec: Dict[str, Any],
    system_prompt: str = "",
    strip_think_tags: bool = True,
    min_arabic_ratio: float = 0.0,
) -> Tuple[Optional[List[Dict[str, str]]], Optional[str]]:
    """
    Convert a raw dataset row into either:
      - (messages, None) for instruction/chat SFT (with assistant-only loss masking), OR
      - (None, plain_text) for causal LM continued pretraining on dialectal text, OR
      - (None, None) if the row is filtered out (e.g., empty or non-Arabic code-only reply).
    """
    msgs: Optional[List[Dict[str, str]]] = None

    if "messages" in rec and isinstance(rec["messages"], list) and rec["messages"]:
        parsed = []
        for m in rec["messages"]:
            if not (isinstance(m, dict) and "role" in m and "content" in m):
                continue
            role = str(m["role"]).strip().lower()
            if role not in ("system", "user", "assistant"):
                continue
            content = clean_message_content(
                m["content"], strip_think_tags=(strip_think_tags and role == "assistant")
            )
            if not content:
                continue
            parsed.append({"role": role, "content": content})

        # Ensure conversation has at least one user turn followed by an assistant turn
        if parsed:
            # Drop any leading system turn if we supply our own Egyptian system prompt
            if system_prompt and parsed[0]["role"] == "system":
                parsed = parsed[1:]
            # Trim trailing user turns so the sequence ends cleanly on an assistant reply
            while parsed and parsed[-1]["role"] != "assistant":
                parsed.pop()
            has_user = any(m["role"] == "user" for m in parsed)
            asst_texts = [m["content"] for m in parsed if m["role"] == "assistant"]
            if has_user and asst_texts:
                if min_arabic_ratio > 0.0:
                    joined_asst = " ".join(asst_texts)
                    if arabic_char_ratio(joined_asst) < min_arabic_ratio:
                        return None, None
                if system_prompt:
                    parsed = [{"role": "system", "content": system_prompt}] + parsed
                msgs = parsed
            else:
                return None, None
        else:
            return None, None

    elif "conversations" in rec and isinstance(rec["conversations"], list) and rec["conversations"]:
        role_map = {
            "human": "user",
            "user": "user",
            "gpt": "assistant",
            "assistant": "assistant",
            "system": "system",
        }
        parsed = []
        for turn in rec["conversations"]:
            r = role_map.get(str(turn.get("from", turn.get("role", ""))).lower())
            c = clean_message_content(
                turn.get("value", turn.get("content", "")),
                strip_think_tags=(strip_think_tags and r == "assistant"),
            )
            if r and c:
                parsed.append({"role": r, "content": c})
        while parsed and parsed[-1]["role"] != "assistant":
            parsed.pop()
        if any(m["role"] == "user" for m in parsed) and any(m["role"] == "assistant" for m in parsed):
            if min_arabic_ratio > 0.0:
                joined_asst = " ".join(m["content"] for m in parsed if m["role"] == "assistant")
                if arabic_char_ratio(joined_asst) < min_arabic_ratio:
                    return None, None
            if system_prompt and parsed[0]["role"] != "system":
                parsed = [{"role": "system", "content": system_prompt}] + parsed
            msgs = parsed
        else:
            return None, None

    if msgs is not None:
        return msgs, None

    pair_keys = [
        ("prompt", "completion"),
        ("prompt", "response"),
        ("instruction", "output"),
        ("inputs", "targets"),
        ("question", "answer"),
        ("input", "output"),
        ("source", "target"),
    ]
    for user_k, asst_k in pair_keys:
        if user_k in rec and asst_k in rec and rec[user_k] is not None and rec[asst_k] is not None:
            user_text = clean_message_content(rec[user_k], strip_think_tags=False)
            extra_input = (
                clean_message_content(rec.get("input", ""), strip_think_tags=False)
                if user_k == "instruction" and rec.get("input")
                else ""
            )
            if extra_input:
                user_text = f"{user_text}\n{extra_input}"
            asst_text = clean_message_content(rec[asst_k], strip_think_tags=strip_think_tags)
            if user_text and asst_text:
                if min_arabic_ratio > 0.0 and arabic_char_ratio(asst_text) < min_arabic_ratio:
                    return None, None
                out_msgs = []
                if system_prompt:
                    out_msgs.append({"role": "system", "content": system_prompt})
                out_msgs.append({"role": "user", "content": user_text})
                out_msgs.append({"role": "assistant", "content": asst_text})
                return out_msgs, None
            return None, None

    for text_k in ("text", "sentence", "content", "utterance", "egy"):
        if text_k in rec and rec[text_k] is not None:
            txt = clean_message_content(rec[text_k], strip_think_tags=strip_think_tags)
            if txt and (min_arabic_ratio <= 0.0 or arabic_char_ratio(txt) >= min_arabic_ratio):
                return None, txt
            return None, None

    raise ValueError(
        f"Could not infer schema for record with keys {list(rec.keys())}. "
        "Expected 'messages', 'conversations', ('prompt','completion'), ('instruction','output'), "
        "('inputs','targets'), ('question','answer'), or 'text'."
    )


def load_raw_records(
    dataset_path: str,
    dataset_config: Optional[str] = None,
    dataset_split: str = "train",
    max_samples: Optional[int] = None,
    seed: int = 42,
    streaming: bool = False,
    system_prompt: str = "",
    strip_think_tags: bool = True,
    min_arabic_ratio: float = 0.0,
) -> List[Dict[str, Any]]:
    """
    Load training examples from a local file (.jsonl/.json/.csv/.tsv/.txt) or HF Hub.
    When `streaming=True` on an HF dataset, fetches only the required clean examples
    without downloading the entire dataset locally.
    """
    check_amiya_data_compliance(dataset_path)
    path = Path(dataset_path)

    if path.exists():
        records: List[Dict[str, Any]] = []
        suffix = path.suffix.lower()
        if suffix == ".jsonl":
            with path.open("r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if line:
                        records.append(json.loads(line))
        elif suffix == ".json":
            obj = json.loads(path.read_text(encoding="utf-8"))
            if isinstance(obj, list):
                records = obj
            elif isinstance(obj, dict) and "data" in obj and isinstance(obj["data"], list):
                records = obj["data"]
            else:
                raise ValueError(f"Unsupported JSON top-level structure in {path}")
        elif suffix in (".csv", ".tsv"):
            sep = "\t" if suffix == ".tsv" else ","
            df = pd.read_csv(path, sep=sep)
            records = df.to_dict(orient="records")
        elif suffix == ".txt":
            lines = [ln.strip() for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]
            records = [{"text": ln} for ln in lines]
        else:
            raise ValueError(f"Unsupported local dataset file format: {path}")

        rng = random.Random(seed)
        rng.shuffle(records)
        filtered = []
        for rec in records:
            msgs, txt = normalize_record(
                rec,
                system_prompt=system_prompt,
                strip_think_tags=strip_think_tags,
                min_arabic_ratio=min_arabic_ratio,
            )
            if msgs is not None or txt is not None:
                filtered.append(rec)
                if max_samples is not None and len(filtered) >= max_samples:
                    break
        if not filtered:
            raise ValueError(f"Loaded 0 valid records from '{dataset_path}' after filtering.")
        return filtered

    # Hugging Face Hub dataset
    if streaming:
        ds = load_dataset(
            dataset_path,
            name=dataset_config,
            split=dataset_split,
            streaming=True,
            token=resolve_hf_token(),
        )
        target_n = max_samples if (max_samples is not None and max_samples > 0) else 1000
        kept: List[Dict[str, Any]] = []
        scanned = 0
        max_scan = max(target_n * 20, 200)
        for row in ds:
            scanned += 1
            rec = dict(row)
            msgs, txt = normalize_record(
                rec,
                system_prompt=system_prompt,
                strip_think_tags=strip_think_tags,
                min_arabic_ratio=min_arabic_ratio,
            )
            if msgs is not None or txt is not None:
                kept.append(rec)
                if len(kept) >= target_n:
                    break
            if scanned >= max_scan:
                break
        del ds
        if not kept:
            raise ValueError(
                f"Streamed {scanned} rows from '{dataset_path}' but 0 passed filtering "
                f"(min_arabic_ratio={min_arabic_ratio})."
            )
        print(
            f"[STREAM] Collected {len(kept)} clean Egyptian record(s) from '{dataset_path}' "
            f"(scanned {scanned} streamed rows, zero full download).",
            flush=True,
        )
        return kept

    ds = load_dataset(
        dataset_path,
        name=dataset_config,
        split=dataset_split,
        token=resolve_hf_token(),
    )
    ds = ds.shuffle(seed=seed)
    filtered = []
    for row in ds:
        rec = dict(row)
        msgs, txt = normalize_record(
            rec,
            system_prompt=system_prompt,
            strip_think_tags=strip_think_tags,
            min_arabic_ratio=min_arabic_ratio,
        )
        if msgs is not None or txt is not None:
            filtered.append(rec)
            if max_samples is not None and max_samples > 0 and len(filtered) >= max_samples:
                break
    if not filtered:
        raise ValueError(
            f"Loaded 0 valid records from HF dataset '{dataset_path}' after filtering."
        )
    return filtered


def tokenize_record(
    rec: Dict[str, Any],
    tokenizer,
    max_seq_length: int,
    system_prompt: str = "",
    strip_think_tags: bool = True,
    min_arabic_ratio: float = 0.0,
) -> Optional[Dict[str, List[int]]]:
    """
    Tokenize a single example with exact multi-turn assistant-only label masking:
    all system & user tokens receive label -100, while every assistant turn's tokens
    contribute to the causal LM cross-entropy loss.
    """
    msgs, plain_text = normalize_record(
        rec,
        system_prompt=system_prompt,
        strip_think_tags=strip_think_tags,
        min_arabic_ratio=min_arabic_ratio,
    )
    if msgs is None and plain_text is None:
        return None

    if msgs is not None:
        input_ids: List[int] = []
        labels: List[int] = []
        prev_text = ""

        for idx, msg in enumerate(msgs):
            cur_msgs = msgs[: idx + 1]
            cur_text = tokenizer.apply_chat_template(
                cur_msgs, tokenize=False, add_generation_prompt=False
            )
            delta_text = cur_text[len(prev_text) :]
            prev_text = cur_text

            if msg["role"] == "assistant":
                # Mask the assistant turn header (`<|im_start|>assistant\n`) and supervise content + `<|im_end|>`
                prefix_with_gen = tokenizer.apply_chat_template(
                    msgs[:idx], tokenize=False, add_generation_prompt=True
                )
                header_text = prefix_with_gen[len(cur_text) - len(delta_text) :]
                if header_text and delta_text.startswith(header_text):
                    header_ids = tokenizer(header_text, add_special_tokens=False)["input_ids"]
                    body_ids = tokenizer(
                        delta_text[len(header_text) :], add_special_tokens=False
                    )["input_ids"]
                    input_ids.extend(header_ids + body_ids)
                    labels.extend([-100] * len(header_ids) + body_ids)
                else:
                    turn_ids = tokenizer(delta_text, add_special_tokens=False)["input_ids"]
                    input_ids.extend(turn_ids)
                    labels.extend(turn_ids)
            else:
                turn_ids = tokenizer(delta_text, add_special_tokens=False)["input_ids"]
                input_ids.extend(turn_ids)
                labels.extend([-100] * len(turn_ids))

            if len(input_ids) >= max_seq_length:
                break

        input_ids = input_ids[:max_seq_length]
        labels = labels[:max_seq_length]
        attention_mask = [1] * len(input_ids)

        # Skip degenerate examples where truncation leaves zero supervised assistant tokens
        if not any(lbl != -100 for lbl in labels):
            return None

        return {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "labels": labels,
        }

    assert plain_text is not None
    eos = tokenizer.eos_token or ""
    enc = tokenizer(
        plain_text + eos,
        truncation=True,
        max_length=max_seq_length,
        add_special_tokens=True,
    )
    if not enc["input_ids"]:
        return None
    return {
        "input_ids": enc["input_ids"],
        "attention_mask": enc["attention_mask"],
        "labels": list(enc["input_ids"]),
    }


class CausalLMDataCollator:
    """Pads variable-length sequences dynamically with -100 label padding."""

    def __init__(self, pad_token_id: int):
        self.pad_token_id = pad_token_id

    def __call__(self, features: List[Dict[str, List[int]]]) -> Dict[str, torch.Tensor]:
        max_len = max(len(f["input_ids"]) for f in features)
        batch_input_ids, batch_attention_mask, batch_labels = [], [], []
        for f in features:
            pad_n = max_len - len(f["input_ids"])
            batch_input_ids.append(f["input_ids"] + [self.pad_token_id] * pad_n)
            batch_attention_mask.append(f["attention_mask"] + [0] * pad_n)
            batch_labels.append(f["labels"] + [-100] * pad_n)
        return {
            "input_ids": torch.tensor(batch_input_ids, dtype=torch.long),
            "attention_mask": torch.tensor(batch_attention_mask, dtype=torch.long),
            "labels": torch.tensor(batch_labels, dtype=torch.long),
        }


def save_training_artifacts(
    log_history: List[Dict[str, Any]],
    output_dir: Path,
    run_config: Dict[str, Any],
    final_eval_metrics: Dict[str, Any],
) -> None:
    """Save training/eval loss logs (CSV + JSON) and plot publication-ready loss curve."""
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "train_config.json").write_text(
        json.dumps(run_config, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    log_df = pd.DataFrame(log_history) if log_history else pd.DataFrame()
    log_df.to_csv(output_dir / "training_log.csv", index=False)

    summary = {
        "config": run_config,
        "final_eval_metrics": final_eval_metrics,
        "num_log_entries": len(log_history),
    }
    (output_dir / "training_metrics.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    train_pts = [(e["step"], e["loss"]) for e in log_history if "loss" in e and "step" in e]
    eval_pts = [(e["step"], e["eval_loss"]) for e in log_history if "eval_loss" in e and "step" in e]

    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    if train_pts:
        xs, ys = zip(*train_pts)
        ax.plot(xs, ys, marker="o", linewidth=2, label="Train Loss")
    if eval_pts:
        xs, ys = zip(*eval_pts)
        ax.plot(xs, ys, marker="s", linewidth=2, linestyle="--", label="Validation Loss")
    ax.set_title(f"LoRA Fine-Tuning Loss — {run_config['model_id']}", fontsize=11, fontweight="bold")
    ax.set_xlabel("Optimization Step")
    ax.set_ylabel("Cross-Entropy Loss")
    ax.grid(True, linestyle="--", alpha=0.4)
    if train_pts or eval_pts:
        ax.legend()
    plt.tight_layout()
    fig.savefig(output_dir / "loss_curve.png", dpi=180)
    plt.close(fig)


def find_latest_valid_checkpoint(search_dirs: List[Path]) -> Optional[Path]:
    """
    Scan `<dir>/checkpoints/checkpoint-*` and `<dir>/checkpoint-*` across `search_dirs`
    and return the highest-step completed checkpoint (must contain `trainer_state.json`
    so a partial checkpoint from a sudden Colab disconnect is skipped safely).
    """
    candidates: List[Tuple[int, Path]] = []
    seen = set()
    for base in search_dirs:
        if not base or not base.exists():
            continue
        for parent in (base / "checkpoints", base):
            if not parent.is_dir():
                continue
            for entry in parent.iterdir():
                if not entry.is_dir():
                    continue
                m = re.fullmatch(r"checkpoint-(\d+)", entry.name)
                if not m:
                    continue
                resolved = entry.resolve()
                if resolved in seen:
                    continue
                if (entry / "trainer_state.json").is_file():
                    seen.add(resolved)
                    candidates.append((int(m.group(1)), entry))
    if not candidates:
        return None
    candidates.sort(key=lambda pair: pair[0], reverse=True)
    return candidates[0][1]


def resolve_resume_checkpoint(
    resume_arg: Optional[str], output_dir: Path, drive_sync_dir: Optional[Path] = None
) -> Optional[str]:
    """Resolve `--resume-from-checkpoint` (`auto`, explicit path, or None/false)."""
    if not resume_arg:
        return None
    norm = resume_arg.strip().lower()
    if norm in ("none", "false", "no", "0"):
        return None
    if norm in ("auto", "true", "yes", "1"):
        search_dirs = [output_dir]
        if drive_sync_dir and drive_sync_dir.resolve() != output_dir.resolve():
            search_dirs.append(drive_sync_dir)
        latest = find_latest_valid_checkpoint(search_dirs)
        if latest is not None:
            print(f"[RESUME] Found latest valid checkpoint: {latest}", flush=True)
            return str(latest)
        print(
            f"[RESUME] No existing checkpoint-* found in {[str(d) for d in search_dirs]}; starting from step 0.",
            flush=True,
        )
        return None

    explicit = Path(resume_arg)
    if not explicit.is_dir():
        raise FileNotFoundError(f"Requested --resume-from-checkpoint directory does not exist: {explicit}")
    return str(explicit)


class CheckpointPersistenceCallback(TrainerCallback):
    """
    Persists live `training_log.csv` on every checkpoint save and optionally mirrors
    completed `checkpoint-*` folders to a separate `--drive-sync-dir` (pruning old ones).
    """

    def __init__(
        self,
        output_dir: Path,
        drive_sync_dir: Optional[Path] = None,
        save_total_limit: int = 2,
    ):
        self.output_dir = output_dir
        self.drive_sync_dir = (
            drive_sync_dir
            if (drive_sync_dir and drive_sync_dir.resolve() != output_dir.resolve())
            else None
        )
        self.save_total_limit = max(1, save_total_limit)

    def on_save(self, args, state, control, **kwargs):
        # Always flush live training log alongside checkpoints
        if state.log_history:
            log_df = pd.DataFrame(state.log_history)
            log_df.to_csv(self.output_dir / "training_log.csv", index=False)
            if self.drive_sync_dir is not None:
                self.drive_sync_dir.mkdir(parents=True, exist_ok=True)
                log_df.to_csv(self.drive_sync_dir / "training_log.csv", index=False)

        ckpt_dir = Path(args.output_dir) / f"checkpoint-{state.global_step}"
        if self.drive_sync_dir is not None and ckpt_dir.is_dir():
            dst_ckpts = self.drive_sync_dir / "checkpoints"
            dst_ckpts.mkdir(parents=True, exist_ok=True)
            dst_ckpt = dst_ckpts / ckpt_dir.name
            shutil.copytree(ckpt_dir, dst_ckpt, dirs_exist_ok=True)
            # Prune oldest checkpoints on Drive to respect save_total_limit
            synced = []
            for p in dst_ckpts.iterdir():
                m = re.fullmatch(r"checkpoint-(\d+)", p.name)
                if m and p.is_dir():
                    synced.append((int(m.group(1)), p))
            synced.sort(key=lambda x: x[0], reverse=True)
            for _, old_p in synced[self.save_total_limit :]:
                shutil.rmtree(old_p, ignore_errors=True)
            print(f"[SYNC] Mirrored {ckpt_dir.name} -> {dst_ckpt}", flush=True)
        elif ckpt_dir.is_dir():
            print(f"[CHECKPOINT] Saved {ckpt_dir}", flush=True)
        return control


def build_training_arguments(args, output_dir: Path, use_cpu: bool, use_bf16: bool) -> TrainingArguments:
    """Build TrainingArguments safely across transformers 4.51.x and 4.56+/5.x."""
    ta_params = inspect.signature(TrainingArguments.__init__).parameters
    eval_key = "eval_strategy" if "eval_strategy" in ta_params else "evaluation_strategy"

    if args.save_steps and args.save_steps > 0:
        save_strategy = "steps"
    else:
        save_strategy = "no" if args.dry_run else "epoch"

    kwargs: Dict[str, Any] = {
        "output_dir": str(output_dir / "checkpoints"),
        "num_train_epochs": args.epochs,
        "per_device_train_batch_size": args.batch_size,
        "per_device_eval_batch_size": args.batch_size,
        "gradient_accumulation_steps": args.grad_accum,
        "learning_rate": args.learning_rate,
        "weight_decay": args.weight_decay,
        "lr_scheduler_type": "cosine",
        "logging_steps": args.logging_steps,
        eval_key: "steps" if args.eval_steps else "epoch",
        "save_strategy": save_strategy,
        "save_total_limit": args.save_total_limit,
        "seed": args.seed,
        "data_seed": args.seed,
        "bf16": use_bf16,
        "fp16": (not use_cpu) and (not use_bf16),
        "report_to": "none",
        "remove_unused_columns": False,
        "label_names": ["labels"],
        "dataloader_num_workers": 0 if use_cpu else 2,
        "gradient_checkpointing": (not use_cpu) and args.gradient_checkpointing,
        "optim": "paged_adamw_8bit" if (args.use_4bit and not use_cpu) else "adamw_torch",
    }
    if save_strategy == "steps":
        kwargs["save_steps"] = args.save_steps
    # transformers v5.0 removed `warmup_ratio` and accepts float ratios (<1.0) in `warmup_steps`
    if "warmup_ratio" in ta_params:
        kwargs["warmup_ratio"] = args.warmup_ratio
    elif "warmup_steps" in ta_params:
        kwargs["warmup_steps"] = args.warmup_ratio
    if (not use_cpu) and args.gradient_checkpointing and "gradient_checkpointing_kwargs" in ta_params:
        kwargs["gradient_checkpointing_kwargs"] = {"use_reentrant": False}
    if args.eval_steps:
        kwargs["eval_steps"] = args.eval_steps
    if "use_cpu" in ta_params:
        kwargs["use_cpu"] = use_cpu
    elif "no_cuda" in ta_params:
        kwargs["no_cuda"] = use_cpu

    return TrainingArguments(**kwargs)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Reproducible LoRA/QLoRA fine-tuning for NileChat-3B (AMIYA Open Track Egyptian Arabic)."
    )
    parser.add_argument(
        "--model-id",
        type=str,
        default=None,
        help=f"Base HF model ID (default: {DEFAULT_MODEL_ID}, or {DRY_RUN_MODEL_ID} in --dry-run)",
    )
    parser.add_argument(
        "--dataset-path",
        type=str,
        default=None,
        help=f"Approved HF dataset ID (e.g. {DEFAULT_DATASET_ID}) or local file (.jsonl/.json/.csv/.tsv/.txt)",
    )
    parser.add_argument("--dataset-config", type=str, default=None)
    parser.add_argument("--dataset-split", type=str, default="train")
    parser.add_argument("--val-dataset-path", type=str, default=None)
    parser.add_argument("--val-ratio", type=float, default=0.05)
    parser.add_argument("--max-samples", type=int, default=None)
    parser.add_argument(
        "--streaming",
        action="store_true",
        help="Stream Hugging Face datasets without downloading full shards (enabled automatically in --dry-run with --dataset-path)",
    )
    parser.add_argument(
        "--keep-think-tags",
        action="store_true",
        help="Keep <think>...</think> blocks in assistant messages (default strips them for clean direct Egyptian responses)",
    )
    parser.add_argument(
        "--min-arabic-ratio",
        type=float,
        default=0.30,
        help="Minimum fraction of Arabic characters in assistant replies to filter out pure code/English rows (default: 0.30)",
    )
    parser.add_argument(
        "--system-prompt-file",
        type=str,
        default=None,
        help="Optional .txt or .json prompt file whose system_prompt is prepended during SFT",
    )
    parser.add_argument("--output-dir", type=str, default="outputs/nilechat_lora_egy")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--epochs", type=float, default=3.0)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--grad-accum", type=int, default=4)
    parser.add_argument("--learning-rate", type=float, default=2e-4)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--warmup-ratio", type=float, default=0.05)
    parser.add_argument("--max-seq-length", type=int, default=1024)
    parser.add_argument("--logging-steps", type=int, default=10)
    parser.add_argument("--eval-steps", type=int, default=None)
    parser.add_argument(
        "--save-steps",
        type=int,
        default=200,
        help="Save a resumable checkpoint every N optimizer steps (default: 200; set 0 for epoch-only)",
    )
    parser.add_argument(
        "--save-total-limit",
        type=int,
        default=2,
        help="Maximum number of step checkpoints to retain (default: 2)",
    )
    parser.add_argument(
        "--resume-from-checkpoint",
        type=str,
        default=None,
        help="Set to 'auto' to resume from latest checkpoint-* in --output-dir/--drive-sync-dir, or pass an explicit path",
    )
    parser.add_argument(
        "--drive-sync-dir",
        type=str,
        default=None,
        help="Optional persistent Drive directory to mirror checkpoints & logs on every save",
    )
    parser.add_argument("--lora-r", type=int, default=16)
    parser.add_argument("--lora-alpha", type=int, default=32)
    parser.add_argument("--lora-dropout", type=float, default=0.05)
    parser.add_argument(
        "--lora-target-modules",
        nargs="+",
        default=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    )
    parser.add_argument(
        "--use-4bit",
        action="store_true",
        help="Enable 4-bit NF4 QLoRA via bitsandbytes (CUDA only; default on A100 is full bf16 LoRA)",
    )
    parser.add_argument(
        "--gradient-checkpointing",
        dest="gradient_checkpointing",
        action="store_true",
        default=True,
        help="Enable gradient checkpointing on CUDA (default: True)",
    )
    parser.add_argument(
        "--no-gradient-checkpointing",
        dest="gradient_checkpointing",
        action="store_false",
        help="Disable gradient checkpointing for faster training on high-VRAM GPUs (e.g. A100-80GB)",
    )
    parser.add_argument("--cpu", action="store_true", help="Force CPU execution")
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Run a fast 2-sample CPU smoke test with tiny-Qwen2ForCausalLM-2.5 (streams 4 rows if --dataset-path is set)",
    )
    return parser.parse_args()


def load_optional_system_prompt(path_str: Optional[str]) -> str:
    if not path_str:
        return ""
    p = Path(path_str)
    if not p.exists():
        raise FileNotFoundError(f"System prompt file not found: {p}")
    if p.suffix.lower() == ".json":
        return str(json.loads(p.read_text(encoding="utf-8")).get("system_prompt", "")).strip()
    return p.read_text(encoding="utf-8").strip()


def main() -> None:
    args = parse_args()
    set_seed(args.seed)
    strip_think_tags = not args.keep_think_tags

    if args.dry_run:
        args.cpu = True
        args.use_4bit = False
        if args.epochs == 3.0:
            args.epochs = 1.0
        args.batch_size = 2
        args.grad_accum = 1
        args.max_seq_length = min(args.max_seq_length, 512)
        args.logging_steps = 1
        if args.save_steps == 200:
            args.save_steps = 0
        args.lora_r = 4
        args.lora_alpha = 8
        model_id = args.model_id or DRY_RUN_MODEL_ID
    else:
        model_id = args.model_id or DEFAULT_MODEL_ID
        if not args.dataset_path:
            args.dataset_path = DEFAULT_DATASET_ID

    use_cpu = args.cpu or (not torch.cuda.is_available())
    use_bf16 = (not use_cpu) and torch.cuda.is_bf16_supported()
    model_dtype = torch.float32 if use_cpu else (torch.bfloat16 if use_bf16 else torch.float16)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    drive_sync_dir = Path(args.drive_sync_dir) if args.drive_sync_dir else None
    adapter_dir = output_dir / "adapter"

    resume_ckpt = resolve_resume_checkpoint(
        args.resume_from_checkpoint, output_dir=output_dir, drive_sync_dir=drive_sync_dir
    )

    system_prompt = load_optional_system_prompt(args.system_prompt_file)

    print("=" * 72)
    print(f"AMIYA LoRA/QLoRA Training | model={model_id}")
    print(
        f"Device: {'cpu' if use_cpu else 'cuda:0'} | dtype={model_dtype} | "
        f"4-bit={args.use_4bit} | grad_ckpt={(not use_cpu) and args.gradient_checkpointing} | "
        f"batch={args.batch_size}x{args.grad_accum} | save_steps={args.save_steps} | seed={args.seed}"
    )
    print(f"Output Dir: {output_dir.resolve()}")
    if resume_ckpt:
        print(f"Resume    : {resume_ckpt}")
    print("=" * 72, flush=True)

    # 1. Load tokenizer & ensure Qwen2 chat template first (so we tokenize & filter before splitting)
    token = None if args.dry_run else resolve_hf_token()
    tokenizer = AutoTokenizer.from_pretrained(model_id, token=token, trust_remote_code=True)
    if tokenizer.pad_token is None and tokenizer.eos_token is not None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"
    if not getattr(tokenizer, "chat_template", None):
        tokenizer.chat_template = DEFAULT_QWEN2_CHAT_TEMPLATE
        print("[INFO] Applied default Qwen2 chat template to tokenizer.", flush=True)

    def _tokenize_list(raw_list: List[Dict[str, Any]]) -> List[Dict[str, List[int]]]:
        out = []
        for r in raw_list:
            t = tokenize_record(
                r,
                tokenizer,
                max_seq_length=args.max_seq_length,
                system_prompt=system_prompt,
                strip_think_tags=strip_think_tags,
                min_arabic_ratio=args.min_arabic_ratio,
            )
            if t is not None:
                out.append(t)
        return out

    # 2. Load, clean, tokenize, then split (strictly streaming in --dry-run + --dataset-path)
    if args.dry_run and not args.dataset_path:
        train_tok = _tokenize_list(DRY_RUN_SAMPLES[:2])
        val_tok = _tokenize_list(DRY_RUN_SAMPLES[2:4])
        dataset_label = "DRY_RUN_SYNTHETIC_EGY"
        print(f"[DRY-RUN] Using {len(train_tok)} synthetic train + {len(val_tok)} synthetic val Egyptian samples.")
    elif args.dry_run and args.dataset_path:
        streamed = load_raw_records(
            dataset_path=args.dataset_path,
            dataset_config=args.dataset_config,
            dataset_split=args.dataset_split,
            max_samples=8,
            seed=args.seed,
            streaming=True,
            system_prompt=system_prompt,
            strip_think_tags=strip_think_tags,
            min_arabic_ratio=args.min_arabic_ratio,
        )
        all_tok = _tokenize_list(streamed)[:4]
        if len(all_tok) < 2:
            raise ValueError(f"Expected >= 2 tokenizable streamed records for --dry-run, got {len(all_tok)}")
        split_idx = max(1, len(all_tok) // 2)
        train_tok = all_tok[:split_idx]
        val_tok = all_tok[split_idx:]
        dataset_label = f"{args.dataset_path} (dry-run streamed {len(all_tok)} rows)"
        print(
            f"[DRY-RUN] Ready from '{args.dataset_path}': {len(train_tok)} train + {len(val_tok)} val sequences.",
            flush=True,
        )
    else:
        all_raw = load_raw_records(
            dataset_path=args.dataset_path,
            dataset_config=args.dataset_config,
            dataset_split=args.dataset_split,
            max_samples=args.max_samples,
            seed=args.seed,
            streaming=args.streaming,
            system_prompt=system_prompt,
            strip_think_tags=strip_think_tags,
            min_arabic_ratio=args.min_arabic_ratio,
        )
        if args.val_dataset_path:
            train_tok = _tokenize_list(all_raw)
            val_raw = load_raw_records(
                dataset_path=args.val_dataset_path,
                dataset_split="validation",
                seed=args.seed,
                streaming=args.streaming,
                system_prompt=system_prompt,
                strip_think_tags=strip_think_tags,
                min_arabic_ratio=args.min_arabic_ratio,
            )
            val_tok = _tokenize_list(val_raw)
        else:
            all_tok = _tokenize_list(all_raw)
            if len(all_tok) < 2:
                raise ValueError("Need at least 2 valid tokenized records to create train and validation splits.")
            n_val = max(1, int(round(len(all_tok) * args.val_ratio)))
            n_val = min(n_val, len(all_tok) - 1)
            val_tok = all_tok[:n_val]
            train_tok = all_tok[n_val:]
        dataset_label = args.dataset_path
        print(f"[DATA] Loaded {len(train_tok)} train and {len(val_tok)} validation tokenized examples.", flush=True)

    if not train_tok or not val_tok:
        raise ValueError(
            f"Empty tokenized split after preprocessing (train={len(train_tok)}, val={len(val_tok)}). "
            "Try increasing --max-seq-length or lowering --min-arabic-ratio."
        )
    train_ds = Dataset.from_list(train_tok)
    val_ds = Dataset.from_list(val_tok)
    print(f"[TOKENIZE] Ready: {len(train_ds)} train, {len(val_ds)} val tokenized sequences.", flush=True)

    # 4. Load base model (+ optional 4-bit QLoRA quantization)
    load_kwargs: Dict[str, Any] = {
        "trust_remote_code": True,
        **_dtype_load_kwargs(model_dtype),
    }
    if token is not None:
        load_kwargs["token"] = token
    if not use_cpu:
        load_kwargs["device_map"] = "cuda:0"

    if args.use_4bit and not use_cpu:
        from transformers import BitsAndBytesConfig

        load_kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=model_dtype,
        )

    model = AutoModelForCausalLM.from_pretrained(model_id, **load_kwargs)
    model.config.use_cache = False
    if use_cpu:
        model = model.to("cpu")
    elif args.use_4bit:
        model = prepare_model_for_kbit_training(model)
    elif args.gradient_checkpointing:
        # Required for native bf16 LoRA + gradient checkpointing when base embeddings are frozen
        model.enable_input_require_grads()

    # 5. Attach LoRA adapters
    lora_config = LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        target_modules=args.lora_target_modules,
        bias="none",
    )
    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()

    # 6. Train & evaluate
    training_args = build_training_arguments(
        args=args, output_dir=output_dir, use_cpu=use_cpu, use_bf16=use_bf16
    )
    collator = CausalLMDataCollator(pad_token_id=tokenizer.pad_token_id)

    callbacks = [
        CheckpointPersistenceCallback(
            output_dir=output_dir,
            drive_sync_dir=drive_sync_dir,
            save_total_limit=args.save_total_limit,
        )
    ]

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        data_collator=collator,
        callbacks=callbacks,
    )

    train_result = trainer.train(resume_from_checkpoint=resume_ckpt)
    eval_metrics = trainer.evaluate()
    if "eval_loss" in eval_metrics and eval_metrics["eval_loss"] < 20:
        eval_metrics["eval_perplexity"] = math.exp(eval_metrics["eval_loss"])

    print(f"[TRAIN] Final train loss : {train_result.training_loss:.4f}")
    print(f"[EVAL]  Validation metrics: {eval_metrics}", flush=True)

    # 7. Save adapter & training logs/plots
    adapter_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(adapter_dir))
    tokenizer.save_pretrained(str(adapter_dir))

    run_config = {
        "model_id": model_id,
        "dataset_path": dataset_label,
        "dataset_config": args.dataset_config,
        "dataset_split": args.dataset_split,
        "train_samples": len(train_ds),
        "val_samples": len(val_ds),
        "seed": args.seed,
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "grad_accum": args.grad_accum,
        "effective_batch_size": args.batch_size * args.grad_accum,
        "learning_rate": args.learning_rate,
        "max_seq_length": args.max_seq_length,
        "dtype": str(model_dtype),
        "use_4bit": args.use_4bit,
        "gradient_checkpointing": (not use_cpu) and args.gradient_checkpointing,
        "save_steps": args.save_steps,
        "save_total_limit": args.save_total_limit,
        "resumed_from_checkpoint": resume_ckpt,
        "strip_think_tags": strip_think_tags,
        "min_arabic_ratio": args.min_arabic_ratio,
        "lora_r": args.lora_r,
        "lora_alpha": args.lora_alpha,
        "lora_dropout": args.lora_dropout,
        "lora_target_modules": args.lora_target_modules,
        "system_prompt_file": args.system_prompt_file,
        "dry_run": args.dry_run,
    }
    save_training_artifacts(
        log_history=trainer.state.log_history,
        output_dir=output_dir,
        run_config=run_config,
        final_eval_metrics=eval_metrics,
    )
    print(f"[OK] Saved LoRA adapter -> {adapter_dir}")
    print(f"[OK] Saved training logs & loss curve -> {output_dir}")


if __name__ == "__main__":
    main()
