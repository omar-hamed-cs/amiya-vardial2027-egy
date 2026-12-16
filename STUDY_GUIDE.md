# AMIYA Shared Task (VarDial 2027) — Team Study Guide & Oral Defense Prep

This guide walks every team member through **every file**, **every engineering decision**, **every evaluation metric**, and the **most likely TA oral Q&A questions** so the whole team can confidently explain and defend the entire system.

---

## 1. File-by-File Architecture Walkthrough

| Path | What It Does | Why It Exists / Key Design Choice |
| :--- | :--- | :--- |
| `al-qasida/eval/evaluator.py` | Core AL-QASIDA benchmark runner (Monolingual, Cross-lingual, MT) | Cleanly patched directly in code (zero notebook regex hacks!). Registers `nilechat` and `tiny-test`, enforces Qwen2 chat templates, uses native `bfloat16` + single-GPU `cuda:0` + `batch_size=32`, supports `--cpu`, `--max-samples`, `--system-prompt-file`, `--lora-adapter`, `--run-name`, `--seed 42`, exports per-sample `*_samples.csv`, and clears CUDA cache between splits. |
| `al-qasida/eval/correct_scores.py` | Re-scores generated completions after stripping echoed prompts | Fixed upstream `ModuleNotFoundError: prep_feature_data` (added `../analysis` to `sys.path`), eliminated 8x redundant model loading at import time by sharing a lazy ALDi/NADI/LID bundle, and added direct support for our `*_samples.csv` (including MT chrF++ / spBLEU). |
| `al-qasida/eval/data_organizers.py` | Reads benchmark CSVs & writes `*_metrics.csv` / `*_samples.csv` | Added `--max-samples` deterministic slicing for CPU tests and per-sample CSV logging so `analyze_results.py` can perform real qualitative error analysis. |
| `al-qasida/eval/maps.py` | Dialect/country/macro-dialect/microlanguage constants | Explicitly guarantees all 4 Egyptian MT directions (`egy-eng`, `egy-msa`, `eng-egy`, `msa-egy`) in `TASK2DIALECTS["mt"]`. |
| `al-qasida/data_processing/download_flores.py` | Downloads FLORES `dev` split | Patched for `datasets 4.x` (parquet `openlanguagedata/flores_plus` + tarball fallback), skips missing `ajp` safely, and enforces `assert split == "dev"` for AMIYA compliance. |
| `al-qasida/UPSTREAM_PATCH.diff` | Exact `git diff` vs. upstream `JHU-CLSP/al-qasida` | Transparent audit trail for TAs showing every single line we modified relative to upstream commit `34e4dba`. |
| `src/train_qlora.py` | Reproducible A100 LoRA/QLoRA trainer for `NileChat-3B` | Native `bfloat16` LoRA (`r=16, alpha=32`) with optional `--use-4bit` QLoRA, fixed seed `42`, assistant-only loss masking (`-100` on prompt tokens), AMIYA off-limits dataset blocklist, loss curve plotting, and CPU `--dry-run` mode. |
| `src/prompts/egy_system_v1.txt` & `egy_fewshot_v2.json` | Versioned Egyptian dialect prompt templates | Original everyday Masri few-shot demonstrations (zero benchmark overlap) + task-aware MT overrides so `egy-eng` / `egy-msa` never get forced into Egyptian Arabic output. |
| `src/analyze_results.py` | Results aggregation, plotting & error analysis | Reads **only** our model outputs (`llama`, `nilechat`, `nilechat_prompt`, `nilechat_lora`, `nilechat_lora_prompt`), produces `variant_summary.csv`, ACL `tables.tex`, 3 publication charts, and `error_analysis/` (MSA drift, lowest ADI2, lowest chrF++, error taxonomy). |
| `notebooks/01..03_*_a100.ipynb` | Thin Colab A100 runners | Mount Drive, read `HF_TOKEN` from Colab Secrets, verify A100, stream live logs, fail fast on errors, and auto-sync outputs to Drive. Zero duplicated logic! |
| `paper/main.tex` & `references.bib` | ACL/SemEval paper scaffold | Complete 5+ page structure with `[TBD_FROM_A100_RUN]` placeholders (zero fabricated numbers) and verified BibTeX citations. |

---

## 2. Key Architecture & Engineering Decisions (Know the "Why"!)

1. **Why `UBC-NLP/NileChat-3B` instead of training from scratch or fine-tuning a 70B model?**
   - Built on `Qwen2.5-3B` and already pre-adapted for Egyptian & Moroccan Arabic (plus Arabizi).
   - At 3B parameters (~6.5 GB in `bfloat16`), it fits comfortably on a single A100 with `batch_size=32` for fast batched evaluation and full-precision `bfloat16` LoRA training without quantization distortion, while providing a compelling efficiency vs. quality comparison against the 8B general-purpose `Llama-3.1-8B-Instruct` baseline!

2. **Why fix `clean_text()` and Qwen2 chat templates in `evaluator.py`?**
   - Upstream `evaluator.py` had **two** subtle bugs:
     1. It only enabled chat templates if `"instruct"` was in the model ID — missing `UBC-NLP/NileChat-3B`!
     2. `adi2_eval()` ran `clean_text(prompt)` which expected a `str` (`text.replace("\n", " ")`), crashing on chat-message `list[dict]` inputs — and naively flattening a chat list back into a `str` would silently disable the chat template!
   - Our fix cleans `"content"` *inside* each chat dict while returning a `list[dict]`, preserving `NileChat-3B`'s exact Qwen2 ChatML template (`<|im_start|>system ... <|im_start|>user ... <|im_start|>assistant`).

3. **Why does `egy_fewshot_v2.json` use task-aware MT overrides?**
   - If you naively inject a global system prompt saying *"Always reply ONLY in Egyptian Arabic"* across all tasks, you will **destroy** `egy-eng` (which must output English) and `egy-msa` (which must output Modern Standard Arabic)!
   - Our structured JSON prompt automatically routes `monolingual`, `crosslingual`, `eng-egy`, and `msa-egy` to the Egyptian dialectal prompt + 2 original Masri few-shot turns, while routing `egy-eng` and `egy-msa` to faithful English/MSA translation instructions.

4. **Why native `bfloat16` LoRA (instead of 4-bit QLoRA) as our A100 default?**
   - 4-bit NF4 quantization (QLoRA) is designed to save VRAM when a model doesn't fit in 16-bit (e.g., 70B on 48GB or 8B on 16GB T4). On an A100 (40GB/80GB), `NileChat-3B` uses only ~6.5 GB in native `bfloat16`! Native `bf16` LoRA avoids dequantization overhead (faster training) and avoids quantization noise, while `--use-4bit` remains supported for smaller GPUs.
   - We also apply **assistant-only loss masking** (`labels = -100` on system/user prompt tokens) so gradients strictly optimize Egyptian response generation rather than memorizing prompts.

5. **Why merge LoRA (`merge_and_unload()`) at evaluation time?**
   - Merging $W' = W + \frac{\alpha}{r} B A$ into the base linear layers gives **exact mathematical equivalence** with zero extra inference latency during batched evaluation (`batch_size=32`).

6. **Why deterministic greedy decoding (`do_sample=False`) + fixed seed `42`?**
   - Eliminates sampling variance across controlled ablation variants so any delta between Variant 1, 2, 3, and 4 is strictly attributable to the controlled intervention (prompting / LoRA), not random temperature draws.

---

## 3. Evaluation Metrics Deep Dive

### 3.1 Language Identification (`acc` / LID)
- Model: `facebook/fasttext-language-identification`.
- Checks whether the predicted ISO code is in `MICROLANGUAGE_MAP["ara"]` (includes `ara`, `arb`, `arz`, `ary`, `apc`, etc.) for Arabic targets, or `eng` for `egy-eng`.
- **Gating rule:** If `LID == 0` (e.g., the model replied in English on a cross-lingual prompt), ALDi, NADI, and ADI2 are forced to **`0.0`**!

### 3.2 ALDi (`dialectness`, Keleg et al., EMNLP 2023)
- Model: `AMR-KELEG/Sentence-ALDi` (MARBERT-based regressor).
- Output clamped to $[0, 1]$: **`0.0` = pure Modern Standard Arabic (MSA)**, **`1.0` = strongly colloquial Dialectal Arabic**.
- **Limitation:** ALDi tells you *how dialectal* text is, NOT *which* dialect it is (Moroccan or Gulf slang also scores high on ALDi!).

### 3.3 NADI (`prob` & `macro_prob`, Abdul-Mageed et al., NADI 2024)
- Model: `AMR-KELEG/NADI2024-baseline` (18-country Arabic dialect classifier).
- Outputs softmax probabilities over 18 Arab countries (`Egypt` is index 2).
- `prob` = $P(\text{Egypt} \mid y)$.
- `macro_prob` = sum of probabilities in the Nile macro-region (`Egypt` + `Sudan`).
- **Limitation:** Even formal MSA with an Egyptian named entity ("القاهرة") might get moderate NADI `prob`, which is why NADI alone is not enough!

### 3.4 ADI2 (`score` & `macro_score`, Robinson et al., ACL 2025 Findings)
- **Formula:**
  $$\text{ADI2}(y) = \mathbb{I}[\text{LID}(y) \in \text{Ara}] \times \text{ALDi}(y) \times P_{\text{NADI}}(\text{egy} \mid y)$$
  $$\text{Macro-ADI2}(y) = \mathbb{I}[\text{LID}(y) \in \text{Ara}] \times \text{ALDi}(y) \times P_{\text{NADI}}(\text{Nile} \mid y)$$
- **Worked Examples:**
  1. *MSA Drift:* Fluent formal Arabic (`LID = 1`, `ALDi = 0.10`, `NADI_egy = 0.60`) $\Rightarrow \text{ADI2} = 1 \times 0.10 \times 0.60 = \mathbf{0.06}$ (correctly penalized!).
  2. *Wrong Dialect (Moroccan Darija):* Colloquial Moroccan (`LID = 1`, `ALDi = 0.90`, `NADI_egy = 0.05`) $\Rightarrow \text{ADI2} = 1 \times 0.90 \times 0.05 = \mathbf{0.045}$ (correctly penalized!).
  3. *Authentic Egyptian Arabic:* Natural Masri (`LID = 1`, `ALDi = 0.88`, `NADI_egy = 0.92`) $\Rightarrow \text{ADI2} = 1 \times 0.88 \times 0.92 = \mathbf{0.81}$ (rewarded!).
  4. *Refusal / English reply:* (`LID = 0`) $\Rightarrow \text{ADI2} = \mathbf{0.00}$.

### 3.5 Machine Translation Metrics (`chrF++`, `chrF`, `spBLEU`)
- **chrF++** (`sacrebleu.CHRF(word_order=2)`): Character $n$-gram F-score combined with word unigram/bigram overlap. **Why preferred for Dialectal Arabic?** Arabic dialects have rich agglutinative morphology (prefixes like `بـ`, `هـ`, `ماـ` and clitics like `ـش`, `ـها`) and non-standardized spelling (e.g., `ازاي` vs `إزاي`, `كده` vs `كدا`). Word-level BLEU harshly penalizes minor orthographic variants, whereas character $n$-grams in chrF++ handle them gracefully!
- **spBLEU** (`BLEU(tokenize="flores200")`): Official FLORES-200 SentencePiece-tokenized BLEU for comparability with published NLLB/AL-QASIDA papers.
- **To-EGY ADI2:** On `eng-egy` and `msa-egy`, AL-QASIDA computes BOTH MT adequacy (chrF++/spBLEU) AND dialect fidelity (ADI2), catching models that "cheat" by translating English into MSA instead of Egyptian!

---

## 4. Expected TA Oral Q&A Questions & Model Answers

**Q1: Why is `ADI2` better than reporting `ALDi` or `NADI` alone?**
> *Answer:* `ALDi` measures dialectness regardless of country (a Moroccan reply scores high even when Egyptian was requested), while `NADI` can assign high Egyptian probability to MSA text mentioning Egyptian topics/entities. Multiplying them (`ALDi × NADI`, gated by fastText `LID`) requires the response to be *simultaneously* Arabic, genuinely colloquial, and specifically Egyptian.

**Q2: What is "MSA drift" and why do instruction-tuned LLMs exhibit it?**
> *Answer:* MSA drift is when an LLM responds in formal Modern Standard Arabic despite being prompted in or explicitly asked for Egyptian Arabic. Robinson et al. (AL-QASIDA, 2025) showed LLMs understand dialectal Arabic far better than they generate it—post-training SFT/RLHF datasets heavily favor MSA/English, creating a systematic stylistic bias toward formal registers.

**Q3: How do you guarantee zero data leakage under AMIYA shared task rules?**
> *Answer:* AMIYA forbids training on FLORES `devtest`, MADAR-26 `test`, Palm, Alexandria, and AL-QASIDA dev prompts. We enforce this in three places: (1) `download_flores.py` asserts `split == "dev"` (never `devtest`), (2) `src/train_qlora.py` blocks forbidden dataset names via regex guard before loading data, and (3) all few-shot examples in `src/prompts/egy_fewshot_v2.json` were freshly written from scratch.

**Q4: Why did you choose `UBC-NLP/NileChat-3B` over `Llama-3.1-8B` as your adaptation backbone?**
> *Answer:* `Llama-3.1-8B-Instruct` serves as the official AMIYA baseline for fair benchmarking. `NileChat-3B` is 2.6x smaller yet specifically pre-adapted on Egyptian/Moroccan Arabic communities (Qwen2.5-3B backbone), allowing fast native `bfloat16` LoRA adaptation on a single A100 while testing whether a specialized 3B model + targeted adaptation can outperform a larger general-purpose 8B model.

**Q5: `NileChat-3B` was trained on both Egyptian AND Moroccan Arabic. Could that hurt Egyptian NADI scores?**
> *Answer:* Yes—that is a specific hypothesis we explicitly check in `src/analyze_results.py`! Our error taxonomy isolates "Wrong-Dialect Confusion" (`ALDi >= 0.30` and `NADI_egy < 0.50`) so we can measure whether Moroccan/Maghrebi lexical leakage occurs in zero-shot `NileChat-3B` and whether Egyptian-only LoRA fine-tuning (Variant 3) suppresses it.

**Q6: Why didn't you apply the Egyptian dialect prompt blindly to `egy-eng` and `egy-msa` MT?**
> *Answer:* Because `egy-eng` expects **English** output and `egy-msa` expects **Modern Standard Arabic** output! Forcing Egyptian Arabic on all tasks would tank `egy-eng` and `egy-msa` chrF++. Our `egy_fewshot_v2.json` uses task-aware `task_overrides` so `eng-egy` and `msa-egy` get Egyptian steering while `egy-eng` and `egy-msa` get faithful English/MSA translation prompts.

**Q7: Explain what `correct_scores.py` does and why upstream AL-QASIDA broke on it.**
> *Answer:* Some models echo the input prompt at the start of their generation. Because the prompt itself is in Egyptian Arabic, scoring an echoed prompt artificially inflates ALDi/NADI! `correct_scores.py` strips any echoed prompt before recomputing LID, ALDi, NADI, and ADI2. Upstream `correct_scores.py` crashed with `ModuleNotFoundError: prep_feature_data` because `prep_feature_data.py` is inside `../analysis` (not `..`), and it eagerly loaded 8 redundant copies of ALDi/NADI/fastText at import time. We fixed both cleanly.

**Q8: Explain your LoRA hyperparameters ($r=16, \alpha=32$, target modules) and why you used assistant-only loss masking.**
> *Answer:* Rank $r=16$ with scaling $\alpha/r = 2.0$ across all 7 Qwen2 attention + MLP projections (`q,k,v,o,gate,up,down_proj`) provides strong adaptation capacity (~1% trainable parameters) without catastrophic forgetting of base reasoning/translation skills. Assistant-only loss masking sets prompt token labels to `-100` so cross-entropy loss is computed strictly over the Egyptian Arabic response tokens.

**Q9: Why did you test on CPU with `tiny-Qwen2ForCausalLM-2.5` instead of `NileChat-3B`?**
> *Answer:* `NileChat-3B` is 6.8 GB and full AL-QASIDA evaluation requires an A100 GPU. Using Hugging Face's official 20 MB `trl-internal-testing/tiny-Qwen2ForCausalLM-2.5` (identical Qwen2.5 architecture + ChatML template) with `--cpu --max-samples 2` lets us verify 100% of our code paths—chat templating, prompt ablations, LoRA training + merging, ALDi/NADI/fastText/chrF++ scoring, `correct_scores.py`, and `analyze_results.py`—end-to-end on a laptop in minutes before spending A100 compute units.

**Q10: What are the limitations of AL-QASIDA's automated metrics?**
> *Answer:* (1) `ADI2` does **not** directly measure factual correctness, task completion, or fluency—a nonsensical string of Egyptian slang words could score high on ADI2! That is why qualitative sample inspection (`error_analysis/`) and MT chrF++ (which measures semantic adequacy against references) are essential complements. (2) `Sentence-ALDi` and `NADI2024` are BERT/MARBERT models capped at 512 tokens and trained primarily on social media/Cairo-heavy corpora.

**Q11: Why did you patch `al-qasida/` directly instead of monkey-patching inside Colab notebooks?**
> *Answer:* Regex monkey-patching inside notebooks is fragile (breaks on minor whitespace changes), hard to audit, and non-reproducible outside Colab. Vendoring `al-qasida/` with clean direct edits + exporting `al-qasida/UPSTREAM_PATCH.diff` means any TA or automated grading agent can inspect the exact diff and run identical CLI commands locally or on any GPU server.

**Q12: How did you control confounding variables across your 5 ablation systems?**
> *Answer:* Every variant shares the exact same random seed (`42`), deterministic greedy decoding (`do_sample=False`), generation length limit (`128` tokens), `bfloat16` precision on A100, identical AL-QASIDA dev splits, and identical `correct_scores.py` post-processing. Only one factor changes per step: Backbone (`Llama` → `NileChat`), Prompting (`+egy_fewshot_v2`), LoRA (`+adapter`), and Combination (`+adapter + prompt`).

**Q13: Why does `requirements.txt` NOT pin `torch` or `numpy==1.26.4`?**
> *Answer:* Upstream `al-qasida/setup.sh` pinned `torch==2.6.0` and `numpy==1.26.4`, which breaks Google Colab's Python 3.12/3.13 CUDA environment and NumPy 2.x pre-installed wheels. Leaving `torch`/`numpy` unpinned preserves Colab's optimized CUDA runtime, while our runtime NumPy 2.x compatibility guard in `evaluator.py` prevents `fastText`'s `np.array(probs, copy=False)` crash automatically.

**Q14: Why did you truncate ALDi/NADI inputs to 512 tokens?**
> *Answer:* Both `Sentence-ALDi` and `NADI2024-baseline` are BERT/MARBERT architectures with a hard positional embedding limit of 512 tokens. Without `truncation=True, max_length=512`, any long or repetitive LLM generation crashes evaluation mid-run with an `IndexError`.

**Q15: What would you expect to happen if Variant 4 (LoRA + Prompt) underperforms Variant 3 (LoRA alone)?**
> *Answer:* That is a scientifically meaningful negative/interaction result! If LoRA SFT already shifts the model's output distribution strongly toward Egyptian Arabic (especially if trained with `egy_system_v1.txt`), adding extra multi-turn few-shot demonstrations at inference time could either over-constrain generation style or shift context length away from the SFT distribution. Reporting both Variant 3 and Variant 4 transparently tests whether prompting and LoRA are synergistic or redundant.

**Q16: Why did you choose `ptrdvn/kakugo-arz` for AMIYA Open Track LoRA training, and why do you strip `<think>` tags and filter by Arabic character ratio?**
> *Answer:* `ptrdvn/kakugo-arz` (Apache-2.0, ungated, 41,902 Egyptian Arabic dialogues; Devine, 2026) was generated strictly from `FineWeb-2` Egyptian Arabic and translated `BAAI/Infinity-Instruct`, giving 100% clean AMIYA Open Track provenance with zero overlap with FLORES `devtest`, MADAR-26 `test`, Palm/PalmX, Alexandria, or AL-QASIDA. Its topic/scenario/context rows include English `<think>...</think>` chain-of-thought prefixes, and some translated rows are pure Python code completions. Stripping `<think>...</think>` blocks and filtering assistant replies below `--min-arabic-ratio 0.30` prevents `NileChat-3B` from wasting AL-QASIDA's 128-token generation budget on English reasoning tags (which would trigger fastText LID failures).
