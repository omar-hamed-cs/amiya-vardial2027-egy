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
| `results/` & `lora_training_logs/` | Committed A100-80GB benchmark outputs & LoRA step logs | Full 5-system `*_metrics.csv` / `*_samples.csv` (6,495 generations), `results/analysis/` tables/charts/error taxonomy, and `training_log.csv` / `loss_curve.png` from Colab A100. |
| `paper/main.tex`, `references.bib`, `paper/figures/` | Completed ACL/SemEval paper | Fully populated with verified A100 results, 3 embedded figures, real qualitative error examples, and verified BibTeX citations (zero `TBD` placeholders). |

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

## 4. Final A100-80GB Results Cheat Sheet (Memorize These Key Numbers!)

| System | Mono ADI2 (ALDi / NADI / LID) | Xling ADI2 (LID) | Avg MT chrF++ (spBLEU) | To-EGY MT ADI2 | Headline Behavior |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **Baseline:** `Llama-3.1-8B` | `0.189` (`0.269` / `0.379` / `1.000`) | `0.016` (`0.829`) | `0.478` (`0.309`) | `0.093` | Severe MSA drift (`64.5%` Mono, `71.2%` Xling, `73.5%` To-EGY MT) |
| **Var 1:** `NileChat-3B` (ZS) | `0.454` (`0.569` / `0.697` / `0.980`) | `0.281` (`0.896`) | `0.495` (`0.344`) | `0.156` | Beats 8B Llama everywhere; residual MSA drift (`17.0%`) & Maghrebi confusion (`13.0%`) |
| **Var 2:** `NileChat-3B` + Prompt | `0.588` (`0.660` / `0.857` / `0.990`) | **`0.477`** (**`0.956`**) | **`0.508`** (**`0.356`**) | **`0.214`** | **Best overall multi-task system** (`0.0%` To-EGY MT LID fail; `50.8%` strong EGY on Xling) |
| **Var 3:** `NileChat-3B` + LoRA | **`0.610`** (**`0.663`** / **`0.908`** / `0.995`) | `0.289` (`0.702`) | `0.340` (`0.112`) | `0.102` | **Best Monolingual ADI2 & NADI** (`71.5%` strong EGY, `4.0%` wrong dialect), but negative transfer on MT & Xling LID |
| **Var 4:** `NileChat-3B` + LoRA + Prompt | `0.577` (`0.632` / `0.893` / `0.995`) | `0.364` (`0.882`) | `0.337` (`0.107`) | `0.067` | Partially rescues Xling (`+0.075` ADI2, `+18.0` pts LID) without recovering MT (`64.0%` LID fail) |

**LoRA Training Numbers (`ptrdvn/kakugo-arz`, 9,436 train / 497 val, 1,180 steps, A100-80GB):**
- Step 10 train loss: `1.3934` → Epoch 1 (step 590): train `1.0415`, val `1.0259` (ppl `2.790`) → Final step 1180: train **`0.8182`**, val **`1.0276`** (ppl **`2.794`**).
- *(Do NOT confuse step 1180's real `0.8182` train loss with the `0.0` summary row written by Hugging Face's 0-step `--resume-from-checkpoint` verification run!)*

---

## 5. Expected TA Oral Q&A Questions & Model Answers

**Q1: Why is `ADI2` better than reporting `ALDi` or `NADI` alone?**
> *Answer:* `ALDi` measures dialectness regardless of country (a Moroccan reply scores high even when Egyptian was requested), while `NADI` can assign high Egyptian probability to MSA text mentioning Egyptian topics/entities. Multiplying them (`ALDi × NADI`, gated by fastText `LID`) requires the response to be *simultaneously* Arabic, genuinely colloquial, and specifically Egyptian.

**Q2: What is "MSA drift" and why do instruction-tuned LLMs exhibit it?**
> *Answer:* MSA drift is when an LLM responds in formal Modern Standard Arabic despite being prompted in or explicitly asked for Egyptian Arabic. Robinson et al. (AL-QASIDA, 2025) showed LLMs understand dialectal Arabic far better than they generate it—post-training SFT/RLHF datasets heavily favor MSA/English, creating a systematic stylistic bias toward formal registers.

**Q3: How do you guarantee zero data leakage under AMIYA shared task rules?**
> *Answer:* AMIYA forbids training on FLORES `devtest`, MADAR-26 `test`, Palm, Alexandria, and AL-QASIDA dev prompts. We enforce this in three places: (1) `download_flores.py` asserts `split == "dev"` (never `devtest`), (2) `src/train_qlora.py` blocks forbidden dataset names via regex guard before loading data, and (3) all few-shot examples in `src/prompts/egy_fewshot_v2.json` were freshly written from scratch.

**Q4: Why did you choose `UBC-NLP/NileChat-3B` over `Llama-3.1-8B` as your adaptation backbone?**
> *Answer:* `Llama-3.1-8B-Instruct` serves as the official AMIYA baseline for fair benchmarking. `NileChat-3B` is 2.6x smaller yet specifically pre-adapted on Egyptian/Moroccan Arabic communities (Qwen2.5-3B backbone), allowing fast native `bfloat16` LoRA adaptation on a single A100 while testing whether a specialized 3B model + targeted adaptation can outperform a larger general-purpose 8B model.

**Q5: `NileChat-3B` was trained on both Egyptian AND Moroccan Arabic. Did that actually hurt Egyptian NADI scores?**
> *Answer:* Yes—our error taxonomy explicitly verified this hypothesis! Zero-shot `NileChat-3B` (Variant 1) exhibited **`13.0%` Wrong-Dialect Confusion** (`ALDi >= 0.30, NADI_egy < 0.50`) on Monolingual prompts (e.g., generating Maghrebi/Levantine phrasing, keeping Monolingual NADI at `0.697`). Egyptian few-shot prompting (Variant 2) cut wrong-dialect confusion more than in half to `6.0%` (`NADI = 0.857`), and Egyptian-only LoRA fine-tuning on `kakugo-arz` (Variant 3) suppressed it all the way down to **`4.0%`** while pushing Monolingual NADI to **`0.908`**!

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

**Q15: Why did Variant 4 (LoRA + Prompt) score slightly lower than Variant 3 on Monolingual (`0.577` vs. `0.610`) yet much higher on Cross-lingual (`0.364` vs. `0.289`)?**
> *Answer:* This is a textbook interaction effect between SFT distribution shift and inference-time prompting:
> - On **Monolingual**, Variant 3's LoRA weights were already fine-tuned with the single-turn `egy_system_v1.txt` system prompt (`0.610` ADI2, `0.908` NADI). Adding `egy_fewshot_v2.json`'s extra 2-shot turns slightly shifted the context distribution away from the SFT format (`-0.033` ADI2).
> - On **Cross-lingual**, however, the English user prompt caused Variant 3 (without few-shot Masri examples) to reply in English `29.8%` of the time (`50.5%` on Cohere!). Adding `egy_fewshot_v2.json` in Variant 4 gave the model explicit in-context demonstrations of Egyptian Arabic replies, rescuing Cross-lingual LID from `70.2%` → `88.2%` and boosting Cross-lingual ADI2 by **`+0.075`** (`0.289` → `0.364`).

**Q16: Why did you choose `ptrdvn/kakugo-arz` for AMIYA Open Track LoRA training, and why do you strip `<think>` tags and filter by Arabic character ratio?**
> *Answer:* `ptrdvn/kakugo-arz` (Apache-2.0, ungated, 41,902 Egyptian Arabic dialogues; Devine, 2026) was generated strictly from `FineWeb-2` Egyptian Arabic and translated `BAAI/Infinity-Instruct`, giving 100% clean AMIYA Open Track provenance with zero overlap with FLORES `devtest`, MADAR-26 `test`, Palm/PalmX, Alexandria, or AL-QASIDA. Its topic/scenario/context rows include English `<think>...</think>` chain-of-thought prefixes, and some translated rows are pure Python code completions. Stripping `<think>...</think>` blocks and filtering assistant replies below `--min-arabic-ratio 0.30` prevents `NileChat-3B` from wasting AL-QASIDA's 128-token generation budget on English reasoning tags (which would trigger fastText LID failures).

**Q17: Explain the central LoRA vs. prompting trade-off in your results—which system actually won, and why?**
> *Answer:* There is a clear **specialization vs. generalization trade-off**:
> - **Variant 2 (`NileChat-3B` + EGY Prompt)** is the **best overall multi-task system**: it wins Cross-lingual ADI2 by a wide margin (**`0.477`** vs. `0.289` LoRA and `0.016` Llama) and wins every aggregate MT metric (**`0.508`** Avg chrF++, **`0.356`** spBLEU, **`0.214`** To-EGY ADI2) while keeping zero training cost and `0.0%` To-EGY MT LID failures.
> - **Variant 3 (`NileChat-3B` + LoRA)** achieves the **highest Monolingual Egyptian fidelity** (**`0.610`** ADI2, **`0.908`** NADI, `71.5%` strong-EGY rate, only `4.0%` wrong-dialect leakage), outperforming Variant 2 by `+0.022` ADI2 and `+0.051` NADI on Monolingual tasks because gradient updates directly internalize authentic Egyptian lexicons and suppress Maghrebi/MSA register drift.

**Q18: Why did chat-only LoRA SFT (Variants 3 & 4) hurt Machine Translation (`0.495 -> 0.340` chrF++) and Cross-lingual LID (`0.896 -> 0.702`), and why couldn't Variant 4 rescue MT?**
> *Answer:* Our per-sample inspection of `lowest_chrfpp_mt_examples.csv` and `nilechat_lora_mt_samples.csv` identified **three concrete root causes** (not guesswork—verified directly in the generated text!):
> 1. **EOS / turn-bleed hallucination on short single-sentence MT:** `ptrdvn/kakugo-arz` consists of multi-turn, long-form conversational Egyptian dialogues (`max_seq_length=1024`) with zero single-sentence translation pairs. After 2 epochs (where validation loss already plateaued `1.0259 -> 1.0276` while train loss kept dropping `1.0415 -> 0.8182`), the LoRA adapter over-specialized its stopping behavior to multi-turn chat: after producing a partial translation, it failed to emit EOS and hallucinated synthetic English role prefixes like `"You are a helpful assistant. User Translate the following..."` or conversational disclaimers (`"Sorry, I can't..."`). That injected English text caused fastText LID failures on **`41.3%`** of To-EGY MT outputs in Variant 3 (`69.5%` on `eng-egy`!) and **`64.0%`** in Variant 4, collapsing `spBLEU` from `0.344` → `0.112` and chrF++ from `0.495` → `0.340`. Because the turn-bleed is baked into the adapted Qwen2 attention/MLP weights (`r=16`, 2 epochs), adding task-aware MT prompts in Variant 4 could not suppress it.
> 2. **Task-distribution mismatch on Cross-lingual:** `kakugo-arz` is monolingual Egyptian chat (Egyptian prompt → Egyptian reply) with almost no English-prompt → Egyptian-reply pairs. So when Variant 3 saw an English prompt (especially Cohere's long English instructions), its adapted weights followed the prompt language (`49.5%` Cohere LID; `29.8%` overall Xling LID fail). Unlike MT's EOS failure, language choice on Cross-lingual *is* strongly steered by in-context examples, which is why Variant 4 recovered `+18.0` LID points (`88.2%`) and `+0.075` Xling ADI2 (`0.364`).
> 3. **Mild Epoch-2 overfitting:** The validation curve (`lora_training_logs/loss_curve.png`) shows optimal validation loss at **Epoch 1** (`1.0259`, ppl `2.790`), with a slight rise at Epoch 2 (`1.0276`, ppl `2.794`) despite train loss falling to `0.8182`. Stopping at Epoch 1 (or lowering `lr` / rank `r=8`) would retain more of the base model's MT capability.

**Q19: Given this finding, what concrete engineering changes would you make next to get the best of both worlds?**
> *Answer:* Two immediately actionable, AMIYA-compliant solutions:
> 1. **Multi-task SFT data mixture + Epoch-1 early stopping:** Mix `ptrdvn/kakugo-arz` Egyptian chat (~60%) with AMIYA-compliant single-sentence parallel MT bitext (~25%, e.g., ArzEn / Egyptian OpenSubtitles / curated non-FLORES pairs across all 4 directions) and English-prompt → Egyptian-reply cross-lingual instructions (~15%), paired with validation-based early stopping at Epoch 1 (or lower rank `r=8` / replay regularization) so the adapter preserves strict single-sentence EOS boundaries on MT and cross-lingual compliance.
> 2. **Zero-overhead inference-time task routing (MoE-style adapter switching):** Because LoRA adapters are only ~120 MB on top of the frozen `NileChat-3B` backbone, a deployed AMIYA system can simply enable the Variant 3 LoRA adapter for monolingual Egyptian conversation (`0.610` ADI2, `0.908` NADI) and disable the adapter (`disable_adapter()`) while applying the Variant 2 task-aware prompt for cross-lingual (`0.477` ADI2) and MT (`0.508` chrF++, `0.214` To-EGY ADI2). That hybrid system immediately achieves the envelope maximum across all 3 AL-QASIDA tasks using a single 3B base model in VRAM!

**Q20: Did you find any bugs in the official upstream AL-QASIDA evaluation pipeline, and how did you verify your reported numbers are exact?**
> *Answer:* Yes! Beyond the missing `NileChat-3B` Qwen2 chat template, `clean_text()` list crash, and `correct_scores.py` `ModuleNotFoundError`, we uncovered a subtle upstream bug in `al-qasida/analysis/prep_feature_data.py` (`df2responses()`): whenever an LLM output began with a quotation mark (`"`), the function treated the string as a quoted prompt/completion pair and sliced it to its first character (`[0]`), artificially suppressing `NileChat-3B`'s Monolingual ADI2 from `0.454` down to `0.354` during re-scoring! We patched `df2responses()` to skip literal-list slicing when clean `*_samples.csv` response columns are present, and re-scored all 5 systems identically in Notebook 03 so every number in our paper and repo is 100% consistent. Similarly, for LoRA training loss, we checked `training_log.csv` directly and reported the true final step-1180 loss (`0.8182`) rather than the `0.0` artifact logged when auto-resume verified `checkpoint-1180`.
