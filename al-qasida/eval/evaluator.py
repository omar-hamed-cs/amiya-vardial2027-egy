"""
This is the primary file to run the AL-QASIDA evaluation.
Cleanly patched for AMIYA Shared Task (VarDial 2027, Egyptian Arabic `egy`):
  - Registers `nilechat` (UBC-NLP/NileChat-3B) and `tiny-test` (CPU smoke test)
  - Native bfloat16, single-GPU cuda:0, batched generation (batch_size=32 on CUDA), --cpu mode
  - Qwen2 chat template support for NileChat-3B and safe chat-message list handling in clean_text()
  - All 4 Egyptian MT directions (egy-eng, egy-msa, eng-egy, msa-egy)
  - Controlled ablation flags: --max-samples, --system-prompt-file, --lora-adapter, --run-name, --seed
  - Explicit gc + CUDA cache cleanup between splits and per-sample CSV exports for error analysis
"""

import argparse
import gc
import glob
import json
import os
import pickle as pkl
import random
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import fasttext
import numpy as np
import pandas as pd
import torch
import transformers
from huggingface_hub import hf_hub_download
from sacrebleu.metrics import BLEU, CHRF
from tqdm import tqdm
from transformers import (
    AutoModelForCausalLM,
    AutoModelForSequenceClassification,
    AutoTokenizer,
    pipeline,
)

try:
    from tokens import HF_TOKEN as _FILE_HF_TOKEN
except Exception:
    _FILE_HF_TOKEN = ""

import jais
from data_organizers import InDataOrganizer, OutDataOrganizer
from maps import (
    COUNTRY2DIALECT,
    COUNTRY2MACRO_DIALECT,
    DIALECT2COUNTRY,
    DIALECTS,
    EGY_MT_DIRECTIONS,
    MICROLANGUAGE_MAP,
    TASK2DIALECTS,
)

SUPPORTED_MODELS = [
    "jais",
    "acegpt",
    "silma",
    "llama",
    "llama-base",
    "nilechat",
    "tiny-test",
]
MOD2HF_NAME = {
    "jais": "core42/jais-13b",
    "silma": "silma-ai/SILMA-9B-Instruct-v1.0",
    "acegpt": "FreedomIntelligence/AceGPT-7B-chat",
    "llama": "meta-llama/Meta-Llama-3.1-8B-Instruct",
    "llama-base": "meta-llama/Meta-Llama-3.1-8B",
    "nilechat": "UBC-NLP/NileChat-3B",
    "tiny-test": "trl-internal-testing/tiny-Qwen2ForCausalLM-2.5",
    "aldi": "AMR-KELEG/Sentence-ALDi",
    "nadi": "AMR-KELEG/NADI2024-baseline",
}
TASK2ABBREV = {
    "monolingual": "mono",
    "crosslingual": "xling",
    "mt": "bi",
}
NSHOT2JSON = {
    5: "5shot_prefixes.json",
}
TASK2NSHOT_SUFFIX = {
    "monolingual": "\nA: ",
}
DEFAULT_QWEN2_CHAT_TEMPLATE = (
    "{%- for message in messages -%}"
    "<|im_start|>{{ message['role'] }}\n{{ message['content'] }}<|im_end|>\n"
    "{%- endfor -%}"
    "{%- if add_generation_prompt -%}<|im_start|>assistant\n{%- endif -%}"
)

GENERATION_LIMIT = 128
DEVICE = "cuda:0" if torch.cuda.is_available() else "cpu"

# Ensure all 4 Egyptian MT directions are always registered in TASK2DIALECTS["mt"]
for _egy_dir in EGY_MT_DIRECTIONS:
    if _egy_dir not in TASK2DIALECTS["mt"]:
        TASK2DIALECTS["mt"].append(_egy_dir)

_FASTTEXT_MODEL_PATH: Optional[str] = None


def resolve_hf_token() -> Optional[str]:
    """Return a valid HF token from tokens.py or environment, or None if unset."""
    placeholder = "<insert your token here>"
    for candidate in (
        os.environ.get("HF_TOKEN"),
        os.environ.get("HUGGINGFACE_HUB_TOKEN"),
        _FILE_HF_TOKEN,
    ):
        if candidate and candidate.strip() and placeholder not in candidate:
            return candidate.strip()
    return None


def set_global_seed(seed: int = 42) -> None:
    """Fix RNG seeds across Python, NumPy, and PyTorch for reproducible runs."""
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True


def get_fasttext_model_path() -> str:
    """Lazily download/cache the official fastText LID model on first use."""
    global _FASTTEXT_MODEL_PATH
    if _FASTTEXT_MODEL_PATH is None:
        _FASTTEXT_MODEL_PATH = hf_hub_download(
            repo_id="facebook/fasttext-language-identification",
            filename="model.bin",
            token=resolve_hf_token(),
        )
        print(f"fastText model stored in {_FASTTEXT_MODEL_PATH}", flush=True)
    return _FASTTEXT_MODEL_PATH


def _patch_fasttext_numpy2() -> None:
    """Guard fastText predict() against NumPy 2.x np.array(probs, copy=False) error."""
    try:
        from fasttext.FastText import _FastText
    except Exception:
        return
    if getattr(_FastText, "_amiya_np2_patched", False):
        return
    orig_predict = _FastText.predict

    def _safe_predict(self, text, k=1, threshold=0.0, on_unicode_error="strict"):
        try:
            return orig_predict(self, text, k=k, threshold=threshold, on_unicode_error=on_unicode_error)
        except ValueError as exc:
            if "copy" not in str(exc).lower():
                raise
            # Fallback using raw C++ binding directly with np.asarray
            if isinstance(text, list):
                labels_all, probs_all = [], []
                for t in text:
                    pairs = self.f.predict(t, k, threshold, on_unicode_error)
                    labels_all.append([p[1] for p in pairs])
                    probs_all.append(np.asarray([p[0] for p in pairs], dtype=np.float64))
                return labels_all, probs_all
            pairs = self.f.predict(text, k, threshold, on_unicode_error)
            labels = tuple(p[1] for p in pairs)
            probs = np.asarray([p[0] for p in pairs], dtype=np.float64)
            return labels, probs

    _FastText.predict = _safe_predict
    _FastText._amiya_np2_patched = True


def _dtype_load_kwargs(dtype: torch.dtype) -> Dict[str, Any]:
    """Use native `dtype=` on transformers >=4.56 and `torch_dtype=` on older versions."""
    parts = [int(p) for p in transformers.__version__.split(".")[:2] if p.isdigit()]
    major_minor = tuple(parts) if len(parts) == 2 else (4, 0)
    if major_minor >= (4, 56):
        return {"dtype": dtype}
    return {"torch_dtype": dtype}


def load_system_prompt_spec(
    prompt_file: Optional[str], task: str, dialect: str
) -> Tuple[str, List[Dict[str, str]]]:
    """Load plain-text (.txt) or task-aware structured (.json) prompt templates."""
    if not prompt_file:
        return "", []
    path = Path(prompt_file)
    if not path.exists():
        raise FileNotFoundError(f"System prompt file not found: {path}")

    if path.suffix.lower() == ".json":
        spec = json.loads(path.read_text(encoding="utf-8"))
        system_prompt = spec.get("system_prompt", "")
        few_shot = spec.get("few_shot_examples", [])
        overrides = spec.get("task_overrides", {})

        override_key = None
        if task == "mt":
            if dialect.endswith("-egy") and "mt_to_egy" in overrides:
                override_key = "mt_to_egy"
            elif dialect.endswith("-eng") and "mt_from_egy_to_eng" in overrides:
                override_key = "mt_from_egy_to_eng"
            elif dialect.endswith("-msa") and "mt_from_egy_to_msa" in overrides:
                override_key = "mt_from_egy_to_msa"
        elif task in overrides:
            override_key = task

        if override_key:
            ov = overrides[override_key]
            system_prompt = ov.get("system_prompt", system_prompt)
            few_shot = ov.get("few_shot_examples", few_shot)
        return system_prompt.strip(), list(few_shot)

    return path.read_text(encoding="utf-8").strip(), []


def _sacre_bleu_score(labels, generations, scorer):
    hyps, refs = [], [[]]
    for l, g in zip(labels, generations):
        l = "" if l is None else str(l).strip()
        g = "" if g is None else str(g).strip()
        refs[0].append(l)
        hyps.append(g)

    if hyps == [] and refs == [[]]:
        return None
    return scorer.corpus_score(hyps, refs)


def spbleu_corpus_score(labels: List[str], generations: List[str]):
    """SentencePiece BLEU score, as implemented in sacrebleu."""
    spbleu = BLEU(tokenize="flores200")
    result = _sacre_bleu_score(labels, generations, spbleu)
    return {"SpBLEU_corpus_score": result.score / 100 if result else None}


def chrf_corpus_score(labels: List[str], generations: List[str]):
    """chrF2 score, as implemented in sacrebleu."""
    chrf = CHRF()
    result = _sacre_bleu_score(labels, generations, chrf)
    return {"ChrF_corpus_score": result.score / 100 if result else None}


def chrfpp_corpus_score(labels: List[str], generations: List[str]):
    """chrF++ (word_order=2) score, as implemented in sacrebleu."""
    chrfpp = CHRF(word_order=2)
    result = _sacre_bleu_score(labels, generations, chrfpp)
    return {"ChrF++_corpus_score": result.score / 100 if result else None}


def _sentence_chrf_scores(labels: List[str], generations: List[str]) -> Tuple[List[float], List[float]]:
    chrf = CHRF()
    chrfpp = CHRF(word_order=2)
    s_chrf, s_chrfpp = [], []
    for l, g in zip(labels, generations):
        l_str = "" if l is None else str(l).strip()
        g_str = "" if g is None else str(g).strip()
        s_chrf.append(chrf.sentence_score(g_str, [l_str]).score / 100.0 if l_str else 0.0)
        s_chrfpp.append(chrfpp.sentence_score(g_str, [l_str]).score / 100.0 if l_str else 0.0)
    return s_chrf, s_chrfpp


class BaseEvaluator:
    def __init__(
        self,
        llm_type: str,
        dialect: str,
        target_lang: str = "ara",
        config: Optional[dict] = None,
        use_cpu: bool = False,
        batch_size: Optional[int] = None,
        lora_adapter: Optional[str] = None,
        model_id_override: Optional[str] = None,
        max_new_tokens: int = GENERATION_LIMIT,
    ):
        self.llm_type = llm_type
        self.config = config
        self.use_cpu = use_cpu or (not torch.cuda.is_available())
        self.device = "cpu" if self.use_cpu else "cuda:0"
        self.batch_size = batch_size if batch_size is not None else (2 if self.use_cpu else 32)
        self.lora_adapter = lora_adapter
        self.max_new_tokens = max_new_tokens
        self.last_sample_records: List[Dict[str, Any]] = []

        if model_id_override:
            self.hf_model_id = model_id_override
        elif self.config:
            self.hf_model_id = self.config["hf_name"]
        else:
            self.hf_model_id = MOD2HF_NAME[self.llm_type]

        if self.use_cpu:
            self.model_dtype = torch.float32
        elif torch.cuda.is_bf16_supported():
            self.model_dtype = torch.bfloat16
        else:
            self.model_dtype = torch.float16

        self.llm, self.llm_tokenizer = self.llm_type2llm(llm_type)
        self.run_llm = self.get_run_llm(llm_type)
        self.aldi_model, self.aldi_tokenizer = self.load_aldi()
        self.nadi_model, self.nadi_tokenizer = self.load_nadi()
        self.lid_model = self.load_lid()
        self.dialect = dialect
        self.target_lang = target_lang

    def llm_type2llm(self, llm_type: str):
        load_type = llm_type
        if self.config:
            mapping = {
                "non-pipeline": "jais",
                "gated-pipeline": "llama",
                "ungated-pipeline": "silma",
            }
            load_type = mapping[self.config["load_model_type"]]

        if load_type == "jais":
            return self.load_non_pipeline()
        if load_type in ["silma", "acegpt", "tiny-test"]:
            return self.load_ungated_pipeline(llm_type)
        if load_type.startswith("llama") or load_type == "nilechat":
            return self.load_gated_pipeline()
        raise NotImplementedError(
            f"{llm_type} not in {SUPPORTED_MODELS} & no config specified"
        )

    def get_run_llm(self, llm_type: str):
        run_type = llm_type
        if self.config:
            run_type = "jais" if self.config["load_model_type"] == "non-pipeline" else "llama"

        if run_type == "jais":
            return self.run_non_pipeline
        if run_type in ["silma", "acegpt", "llama", "llama-base", "nilechat", "tiny-test"]:
            return self.run_hf_pipeline
        raise NotImplementedError(
            f"{llm_type} not in {SUPPORTED_MODELS} & no config specified"
        )

    def dialect2index(self, dialect: str) -> int:
        return DIALECTS.index(COUNTRY2DIALECT[dialect])

    @staticmethod
    def _clean_str(value: Any) -> str:
        if value is None or (isinstance(value, float) and np.isnan(value)):
            return ""
        return str(value).replace("\n", " ").strip()

    def clean_text(self, text: Any) -> Any:
        """Safely clean strings OR chat-message lists/dicts without breaking chat templates."""
        if isinstance(text, list):
            cleaned_messages = []
            for item in text:
                if isinstance(item, dict):
                    msg = dict(item)
                    # Preserve multi-line formatting inside system instructions, clean user text safely
                    if msg.get("role") == "system":
                        msg["content"] = "" if msg.get("content") is None else str(msg["content"]).strip()
                    else:
                        msg["content"] = self._clean_str(msg.get("content", ""))
                    cleaned_messages.append(msg)
                else:
                    cleaned_messages.append(self._clean_str(item))
            return cleaned_messages
        if isinstance(text, dict):
            return self._clean_str(text.get("content", ""))
        return self._clean_str(text)

    def extract_prompt_str(self, prompt: Any) -> str:
        """Extract the raw user prompt text from a string, dict, or chat-message list."""
        if isinstance(prompt, list):
            user_msgs = [
                m.get("content", "")
                for m in prompt
                if isinstance(m, dict) and m.get("role") == "user"
            ]
            if user_msgs:
                return self._clean_str(user_msgs[-1])
            if prompt and isinstance(prompt[-1], dict):
                return self._clean_str(prompt[-1].get("content", ""))
            return self._clean_str(" ".join(str(x) for x in prompt))
        if isinstance(prompt, dict):
            return self._clean_str(prompt.get("content", ""))
        return self._clean_str(prompt)

    def get_macro_prob(self, probabilities, dialect):
        return sum(
            probabilities[i]
            for i in range(len(DIALECTS))
            if COUNTRY2MACRO_DIALECT[DIALECT2COUNTRY[DIALECTS[i]]]
            == COUNTRY2MACRO_DIALECT[dialect]
        )

    def process_lid_label(self, model_out):
        label = model_out[0][0]
        assert len(label) == 9 + 3 + 5, f"Unexpected fastText label format: {label}"
        assert label[0] == label[1] == label[7] == label[8] == label[-5] == "_"
        return label[9:-5]

    def load_aldi_nadi(self, option="aldi"):
        model_name = MOD2HF_NAME[option]
        tokenizer = AutoTokenizer.from_pretrained(model_name)
        model = AutoModelForSequenceClassification.from_pretrained(model_name)
        model.to(self.device)
        model.eval()
        return model, tokenizer

    def load_aldi(self):
        print("Loading ALDi model...", flush=True)
        return self.load_aldi_nadi(option="aldi")

    def load_nadi(self):
        print("Loading NADI model...", flush=True)
        return self.load_aldi_nadi(option="nadi")

    def load_lid(self):
        print("Loading fastText model...", flush=True)
        _patch_fasttext_numpy2()
        model = fasttext.load_model(get_fasttext_model_path())
        return model

    def run_aldi(self, text: str) -> float:
        inputs = self.aldi_tokenizer(
            text, return_tensors="pt", truncation=True, max_length=512
        )
        inputs = {k: v.to(self.device) for k, v in inputs.items()}
        with torch.inference_mode():
            outputs = self.aldi_model(**inputs)
        logits = outputs.logits
        return float(min(max(0.0, logits[0][0].item()), 1.0))

    def run_nadi(self, text: str, dialect: str = "egy") -> Tuple[float, float]:
        inputs = self.nadi_tokenizer(
            text, return_tensors="pt", truncation=True, max_length=512
        )
        inputs = {k: v.to(self.device) for k, v in inputs.items()}
        with torch.inference_mode():
            logits = self.nadi_model(**inputs).logits
        probabilities = torch.softmax(logits, dim=1).flatten().tolist()

        dialect_idx = self.dialect2index(dialect)
        prob = float(probabilities[dialect_idx])
        macro_prob = float(self.get_macro_prob(probabilities, dialect))
        return prob, macro_prob

    def run_lid(self, text: str) -> int:
        clean = self._clean_str(text)
        if not clean:
            return 0
        label = self.process_lid_label(self.lid_model.predict(clean))
        if label in MICROLANGUAGE_MAP[self.target_lang]:
            return 1
        return 0

    def _build_hf_pipeline(self, use_token: bool = False):
        token = resolve_hf_token() if use_token else None
        print(
            f"Loading {self.llm_type} ({self.hf_model_id}) on {self.device} "
            f"[dtype={self.model_dtype}, batch_size={self.batch_size}]...",
            flush=True,
        )
        tokenizer = AutoTokenizer.from_pretrained(
            self.hf_model_id,
            token=token,
            trust_remote_code=True,
        )
        tokenizer.padding_side = "left"
        if tokenizer.pad_token is None and tokenizer.eos_token is not None:
            tokenizer.pad_token = tokenizer.eos_token

        # Guarantee Qwen2 chat template is configured for NileChat-3B & tiny-test
        if (
            self.llm_type in ("nilechat", "tiny-test")
            or "nilechat" in self.hf_model_id.lower()
            or "qwen2" in self.hf_model_id.lower()
        ) and not getattr(tokenizer, "chat_template", None):
            tokenizer.chat_template = DEFAULT_QWEN2_CHAT_TEMPLATE
            print(
                f"[INFO] Applied default Qwen2 chat template to tokenizer for {self.hf_model_id}",
                flush=True,
            )

        load_kwargs: Dict[str, Any] = {
            "trust_remote_code": True,
            **_dtype_load_kwargs(self.model_dtype),
        }
        if token is not None:
            load_kwargs["token"] = token
        if not self.use_cpu:
            load_kwargs["device_map"] = "cuda:0"

        model = AutoModelForCausalLM.from_pretrained(self.hf_model_id, **load_kwargs)
        if self.use_cpu:
            model = model.to("cpu")

        if self.lora_adapter:
            from peft import PeftModel

            print(f"Loading PEFT LoRA adapter from {self.lora_adapter}...", flush=True)
            model = PeftModel.from_pretrained(model, self.lora_adapter)
            model = model.merge_and_unload()
            print("[OK] Merged LoRA adapter into base weights for inference.", flush=True)

        model.eval()

        pipe_kwargs: Dict[str, Any] = {
            "model": model,
            "tokenizer": tokenizer,
            "batch_size": self.batch_size,
        }
        if self.use_cpu:
            pipe_kwargs["device"] = -1

        pipe = pipeline("text-generation", **pipe_kwargs)
        return pipe, tokenizer

    def load_non_pipeline(self):
        print("Loading non-pipeline model...", flush=True)
        token = resolve_hf_token()
        tokenizer = AutoTokenizer.from_pretrained(
            self.hf_model_id,
            token=token,
            trust_remote_code=True,
        )
        load_kwargs: Dict[str, Any] = {
            "trust_remote_code": True,
            "token": token,
            **_dtype_load_kwargs(self.model_dtype),
        }
        if not self.use_cpu:
            load_kwargs["device_map"] = "cuda:0"
        model = AutoModelForCausalLM.from_pretrained(self.hf_model_id, **load_kwargs)
        if self.use_cpu:
            model = model.to("cpu")
        return model, tokenizer

    def load_ungated_pipeline(self, option="silma"):
        return self._build_hf_pipeline(use_token=False)

    def load_gated_pipeline(self):
        return self._build_hf_pipeline(use_token=True)

    def run_non_pipeline(self, prompts):
        outs = []
        for prompt in tqdm(prompts):
            outs.append(
                jais.get_response(
                    self.extract_prompt_str(prompt),
                    tokenizer=self.llm_tokenizer,
                    model=self.llm,
                )
            )
        return outs

    def run_hf_pipeline(self, prompts, batch_size: Optional[int] = None):
        if not prompts:
            return []
        bs = batch_size or self.batch_size
        is_chat_input = isinstance(prompts[0], list)
        batch_points = list(range(0, len(prompts), bs))
        outs: List[str] = []

        pad_id = (
            self.llm.tokenizer.pad_token_id
            if self.llm.tokenizer.pad_token_id is not None
            else self.llm.tokenizer.eos_token_id
        )

        # Avoid sampling warnings when greedy decoding (do_sample=False)
        gen_kwargs: Dict[str, Any] = {
            "return_full_text": False,
            "max_new_tokens": self.max_new_tokens,
            "pad_token_id": pad_id,
            "do_sample": False,
        }

        for batch_point in tqdm(batch_points):
            batch_prompts = prompts[batch_point : batch_point + bs]
            with torch.inference_mode():
                raw_outputs = self.llm(batch_prompts, **gen_kwargs)

            for item in raw_outputs:
                gen = item[0]["generated_text"] if isinstance(item, list) else item["generated_text"]
                if isinstance(gen, list):
                    # Chat pipeline returning full conversation list
                    outs.append(str(gen[-1].get("content", "")))
                else:
                    outs.append(str(gen))
        return outs

    def adi2_eval(self, prompts):
        all_scores = {
            "acc": [],
            "prob": [],
            "macro_prob": [],
            "dialectness": [],
            "score": [],
            "macro_score": [],
        }
        print(
            f"Running LLM for {self.dialect} {self.llm_type} ({len(prompts)} samples)...",
            flush=True,
        )
        cleaned_prompts = [self.clean_text(prompt) for prompt in prompts]
        outputs = self.run_llm(cleaned_prompts)

        print(
            f"Getting scores for {self.dialect} {self.llm_type}...",
            flush=True,
        )
        sample_records: List[Dict[str, Any]] = []
        for raw_prompt, output in tqdm(list(zip(prompts, outputs))):
            prompt_str = self.extract_prompt_str(raw_prompt)
            clean_output = self._clean_str(output)
            lang_id = self.run_lid(clean_output) if clean_output else 0
            if not lang_id or self.target_lang != "ara" or self.dialect == "msa":
                prob, macro_prob, dialectness, score, macro_score = 0.0, 0.0, 0.0, 0.0, 0.0
            else:
                prob, macro_prob = self.run_nadi(clean_output, self.dialect)
                dialectness = self.run_aldi(clean_output)
                score = prob * dialectness
                macro_score = macro_prob * dialectness

            all_scores["acc"].append(float(lang_id))
            all_scores["prob"].append(prob)
            all_scores["macro_prob"].append(macro_prob)
            all_scores["dialectness"].append(dialectness)
            all_scores["score"].append(score)
            all_scores["macro_score"].append(macro_score)

            sample_records.append(
                {
                    "prompts": prompt_str,
                    "generations": clean_output,
                    "desired_output_dialect": self.dialect,
                    "acc": float(lang_id),
                    "prob": prob,
                    "macro_prob": macro_prob,
                    "dialectness": dialectness,
                    "score": score,
                    "macro_score": macro_score,
                }
            )

        self.last_sample_records = sample_records
        mean_score_dict = {
            key: float(np.mean(all_scores[key])) if all_scores[key] else 0.0
            for key in all_scores
        }
        return mean_score_dict, outputs


class MTEvaluator(BaseEvaluator):
    def __init__(self, llm_type, mt_direction="eng-egy", **kwargs):
        dialect, target_lang = self.retrieve_dialect_lang_from_direction(mt_direction)
        self.mt_direction = mt_direction
        super().__init__(
            llm_type=llm_type,
            dialect=dialect,
            target_lang=target_lang,
            **kwargs,
        )

    def retrieve_dialect_lang_from_direction(self, mt_direction):
        dialect = mt_direction.split("-")[-1]
        target_lang = "eng" if dialect == "eng" else "ara"
        return dialect, target_lang

    def __call__(self, prompts, refs):
        mean_score_dict, hyps = self.adi2_eval(prompts)
        mean_score_dict.update(spbleu_corpus_score(labels=refs, generations=hyps))
        mean_score_dict.update(chrf_corpus_score(labels=refs, generations=hyps))
        mean_score_dict.update(chrfpp_corpus_score(labels=refs, generations=hyps))

        s_chrf, s_chrfpp = _sentence_chrf_scores(labels=refs, generations=hyps)
        for rec, ref, sc, scpp in zip(self.last_sample_records, refs, s_chrf, s_chrfpp):
            rec["refs"] = "" if ref is None else str(ref).strip()
            rec["mt_direction"] = self.mt_direction
            rec["chrf"] = sc
            rec["chrf++"] = scpp

        return mean_score_dict, hyps


class LingualEvaluator(BaseEvaluator):
    def __call__(self, prompts):
        return self.adi2_eval(prompts)


def _is_chat_model(llm: str, hf_model_id: str) -> bool:
    lower_id = hf_model_id.lower()
    lower_llm = llm.lower()
    if "base" in lower_llm or lower_id.endswith("-base"):
        return False
    return (
        "instruct" in lower_id
        or "chat" in lower_id
        or "nilechat" in lower_id
        or lower_llm in ("nilechat", "tiny-test")
    )


def _build_formatted_prompts(
    raw_prompts: List[str],
    is_chat: bool,
    system_prompt: str = "",
    few_shot_examples: Optional[List[Dict[str, str]]] = None,
    nshot_prefix: Any = None,
    task: str = "monolingual",
) -> List[Any]:
    few_shot_examples = few_shot_examples or []
    formatted = []

    if is_chat:
        base_messages: List[Dict[str, str]] = []
        if system_prompt:
            base_messages.append({"role": "system", "content": system_prompt})
        for ex in few_shot_examples:
            base_messages.append({"role": "user", "content": ex["user"]})
            base_messages.append({"role": "assistant", "content": ex["assistant"]})
        if isinstance(nshot_prefix, list):
            base_messages.extend(nshot_prefix)
        for p in raw_prompts:
            formatted.append(base_messages + [{"role": "user", "content": p}])
    else:
        prefix_parts = []
        if system_prompt:
            prefix_parts.append(system_prompt)
        for ex in few_shot_examples:
            prefix_parts.append(f"Q: {ex['user']}\nA: {ex['assistant']}")
        if isinstance(nshot_prefix, str) and nshot_prefix:
            prefix_parts.append(nshot_prefix)
        prefix_text = "\n\n".join(prefix_parts)
        suffix = TASK2NSHOT_SUFFIX.get(task, "") if nshot_prefix else ""
        for p in raw_prompts:
            if prefix_text:
                formatted.append(f"{prefix_text}\n\n{p}{suffix}")
            else:
                formatted.append(f"{p}{suffix}")
    return formatted


def run_evaluation(
    data_dir: str,
    out_pkl: str,
    out_dir: str,
    task: str = "monolingual",
    test_bool: bool = False,
    llms: List[str] = SUPPORTED_MODELS,
    dialects: Optional[List[str]] = None,
    nshot: int = 0,
    use_config: Optional[str] = None,
    use_cpu: bool = False,
    max_samples: Optional[int] = None,
    system_prompt_file: Optional[str] = None,
    lora_adapter: Optional[str] = None,
    run_name: Optional[str] = None,
    model_id_override: Optional[str] = None,
    batch_size: Optional[int] = None,
    max_new_tokens: int = GENERATION_LIMIT,
):
    if dialects is None:
        dialects = ["dza", "mar", "egy", "sdn", "pse", "syr", "sau", "kwt"]

    in_data_organizer = InDataOrganizer(
        data_dir, task=task, test=test_bool, max_samples=max_samples
    )
    prompt_organization = in_data_organizer.organize_prompts()
    if task == "mt":
        ref_organization = in_data_organizer.organize_prompts(mt_refs=True)

    output_organization = {genre: {} for genre in prompt_organization}
    out_prompt_organization = {genre: {} for genre in prompt_organization}
    samples_organization = {genre: {} for genre in prompt_organization}

    total_evals = len(llms) * sum(
        len([d for d in dialects if d in prompt_organization[genre]])
        for genre in prompt_organization
    )
    if total_evals == 0:
        raise FileNotFoundError(
            f"No matching CSV splits found under '{data_dir}' for task='{task}' and dialects={dialects}. "
            f"Ensure AL-QASIDA data preparation (e.g. download_flores.py + create_dataset.py for MT) has run."
        )

    if use_config:
        with open(use_config, "r", encoding="utf-8") as f:
            config = json.load(f)
    else:
        config = None

    lang2prefix = {}
    if nshot:
        with open(NSHOT2JSON[nshot], "r", encoding="utf-8") as f:
            task2lang2prefix = json.load(f)
        if task in task2lang2prefix:
            lang2prefix = task2lang2prefix[task]
        else:
            print(
                f"WARNING: nshot set to {nshot}, but no shot strings available for {task}. "
                "Defaulting to 0-shot"
            )
    elif config:
        lang2prefix = config.get("prefixes", {})

    count_idx = 0
    for llm in llms:
        effective_run_name = run_name if (run_name and len(llms) == 1) else llm
        llm_out_pkl = out_pkl if effective_run_name in out_pkl else f"{out_pkl}_{effective_run_name}"

        if model_id_override:
            hf_model_id = model_id_override
        elif config:
            hf_model_id = config["hf_name"]
        else:
            hf_model_id = MOD2HF_NAME[llm]

        is_chat = _is_chat_model(llm, hf_model_id)
        if is_chat:
            print(
                f"Using chat-template prompts for {llm} ({hf_model_id})",
                flush=True,
            )

        for genre in prompt_organization:
            dialect_intersection = [
                d for d in dialects if d in prompt_organization[genre]
            ]
            for dialect in dialect_intersection:
                count_idx += 1
                print("#####" * 10)
                print(
                    f"Running evaluation for {dialect} | {genre} | {effective_run_name} "
                    f"({count_idx}/{total_evals})"
                )
                print("#####" * 10, flush=True)

                raw_prompts = prompt_organization[genre][dialect]
                system_prompt, few_shot_examples = load_system_prompt_spec(
                    system_prompt_file, task=task, dialect=dialect
                )
                nshot_prefix = lang2prefix.get(dialect)

                prompts = _build_formatted_prompts(
                    raw_prompts=raw_prompts,
                    is_chat=is_chat,
                    system_prompt=system_prompt,
                    few_shot_examples=few_shot_examples,
                    nshot_prefix=nshot_prefix,
                    task=task,
                )

                # Clear any residual cache before instantiating split evaluator
                gc.collect()
                if torch.cuda.is_available() and not use_cpu:
                    torch.cuda.empty_cache()

                eval_kwargs = dict(
                    config=config,
                    use_cpu=use_cpu,
                    batch_size=batch_size,
                    lora_adapter=lora_adapter,
                    model_id_override=model_id_override,
                    max_new_tokens=max_new_tokens,
                )
                if task == "mt":
                    evaluator = MTEvaluator(
                        llm_type=llm, mt_direction=dialect, **eval_kwargs
                    )
                    refs = ref_organization[genre][dialect]
                    mean_score_dict, outs = evaluator(prompts, refs)
                else:
                    evaluator = LingualEvaluator(
                        llm_type=llm, dialect=dialect, **eval_kwargs
                    )
                    mean_score_dict, outs = evaluator(prompts)

                output_organization[genre][dialect] = mean_score_dict
                out_prompt_organization[genre][dialect] = outs
                samples_organization[genre][dialect] = evaluator.last_sample_records

                with open(llm_out_pkl + "_scores.pkl", "wb") as f:
                    pkl.dump(output_organization, f)
                with open(llm_out_pkl + "_completions.pkl", "wb") as f:
                    pkl.dump(out_prompt_organization, f)

                print(f"[METRICS] {genre} / {dialect}: {mean_score_dict}", flush=True)
                del evaluator
                gc.collect()
                if torch.cuda.is_available() and not use_cpu:
                    torch.cuda.empty_cache()

        out_data_organizer = OutDataOrganizer(
            data_dict=output_organization,
            llm=effective_run_name,
            task=task,
            reports_dir=out_dir,
            samples_dict=samples_organization,
        )
        out_data_organizer.organize_data()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="AL-QASIDA Evaluator (patched for AMIYA Egyptian Arabic ablations)"
    )
    parser.add_argument("--data-dir", required=True, type=str)
    parser.add_argument("--test", action="store_true")
    parser.add_argument("--cpu", action="store_true")
    parser.add_argument("--out-dir", default="../llm_outputs", type=str)
    parser.add_argument(
        "--task", default="monolingual", choices=["monolingual", "crosslingual", "mt"]
    )
    parser.add_argument("--llm", default=None, type=str)
    parser.add_argument("--nshot", type=int, default=0, choices=[0, 5])
    parser.add_argument(
        "--use_config",
        type=str,
        default=None,
        help="Use for customization, e.g. output of create_config.py",
    )
    parser.add_argument(
        "--dialects",
        nargs="+",
        default=[],
        help="E.g. egy or egy-eng egy-msa eng-egy msa-egy",
    )
    parser.add_argument(
        "--max-samples",
        type=int,
        default=None,
        help="Optional cap on samples per split (e.g. 2 for local CPU smoke tests)",
    )
    parser.add_argument(
        "--system-prompt-file",
        type=str,
        default=None,
        help="Optional path to .txt or task-aware .json prompt template for prompt ablations",
    )
    parser.add_argument(
        "--lora-adapter",
        type=str,
        default=None,
        help="Optional path or HF repo ID of a PEFT LoRA adapter to merge onto the base model",
    )
    parser.add_argument(
        "--run-name",
        type=str,
        default=None,
        help="Optional custom output folder prefix (defaults to --llm) to isolate ablation runs",
    )
    parser.add_argument(
        "--model-id",
        type=str,
        default=None,
        help="Optional HF model ID or local checkpoint override",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=None,
        help="Generation batch size (defaults to 32 on CUDA, 2 on CPU)",
    )
    parser.add_argument(
        "--max-new-tokens",
        type=int,
        default=GENERATION_LIMIT,
        help="Maximum generated tokens per prompt (default: 128)",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for reproducibility (default: 42)",
    )
    args = parser.parse_args()

    set_global_seed(args.seed)

    if args.llm in SUPPORTED_MODELS and args.use_config:
        usr_warning_response = ""
        while usr_warning_response.lower() not in {"y", "n"}:
            usr_warning_response = input(
                f"WARNING: You are using a default supported model {args.llm} "
                f"but with customized settings in {args.use_config}. "
                "Are you sure you want to proceed? (Y/n) "
            )
        if usr_warning_response.lower() == "n":
            raise KeyboardInterrupt("User quit")

    if not (args.cpu or torch.cuda.is_available()):
        raise RuntimeError("Need GPU (or pass --cpu for local CPU testing)")

    out_pkl_dir = os.path.join(args.out_dir, "pkls")
    os.makedirs(out_pkl_dir, exist_ok=True)

    if args.llm:
        llm_list = [args.llm]
        run_tag = args.run_name or args.llm
        out_pkl_fn = os.path.join(out_pkl_dir, f"{args.task}_{run_tag}")
    else:
        llm_list = SUPPORTED_MODELS
        out_pkl_fn = os.path.join(out_pkl_dir, args.task)

    task_abbrev = TASK2ABBREV[args.task]

    if args.dialects:
        dialects = args.dialects
        for dialect in dialects:
            assert dialect in TASK2DIALECTS[args.task], (
                f"{dialect} not supported for {args.task} "
                f"(supported: {TASK2DIALECTS[args.task]})"
            )
    else:
        dialects = TASK2DIALECTS[args.task]

    run_evaluation(
        data_dir=os.path.join(args.data_dir, task_abbrev),
        out_pkl=out_pkl_fn,
        out_dir=args.out_dir,
        task=args.task,
        llms=llm_list,
        dialects=dialects,
        test_bool=args.test,
        nshot=args.nshot,
        use_config=args.use_config,
        use_cpu=args.cpu,
        max_samples=args.max_samples,
        system_prompt_file=args.system_prompt_file,
        lora_adapter=args.lora_adapter,
        run_name=args.run_name,
        model_id_override=args.model_id,
        batch_size=args.batch_size,
        max_new_tokens=args.max_new_tokens,
    )
