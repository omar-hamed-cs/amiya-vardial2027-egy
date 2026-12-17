# AMIYA Shared Task (VarDial 2027) — Egyptian Arabic (`egy`) LLM Evaluation & Adaptation

A complete, reproducible, publication-grade codebase for **NLP Final Project — Option 3: AMIYA Shared Task (VarDial 2027, Egyptian Arabic `egy`)**, evaluated on the official **AL-QASIDA** development benchmark (`JHU-CLSP/al-qasida`, Robinson et al., ACL 2025 Findings).

## Project Goals & Controlled Ablation Matrix

Standard instruction-tuned LLMs frequently suffer from **MSA drift** (reverting to Modern Standard Arabic even when prompted in Egyptian Arabic) due to post-training alignment bias. We systematically compare the official AMIYA baseline against `UBC-NLP/NileChat-3B` across controlled prompting and parameter-efficient fine-tuning (LoRA) interventions under a **fixed random seed (`42`)**:

| System | CLI Run Key | Model & Configuration | Controlled Factor Tested |
| :--- | :--- | :--- | :--- |
| **Baseline** | `llama` | `meta-llama/Meta-Llama-3.1-8B-Instruct` (`--llm llama`) | Official AMIYA 8B baseline |
| **Variant 1** | `nilechat` | `UBC-NLP/NileChat-3B` (zero-shot, default Qwen2 chat template) | Dialect-adapted 3B backbone vs. 8B general baseline |
| **Variant 2** | `nilechat_prompt` | `UBC-NLP/NileChat-3B` + `src/prompts/egy_fewshot_v2.json` | Dialect-targeted system prompt + 2 original Masri few-shot turns + task-aware MT overrides |
| **Variant 3** | `nilechat_lora` | `UBC-NLP/NileChat-3B` + LoRA adapter (`src/train_qlora.py`) | Native `bfloat16` LoRA SFT on approved AMIYA Egyptian Arabic training data |
| **Variant 4** | `nilechat_lora_prompt` | `UBC-NLP/NileChat-3B` + LoRA + `src/prompts/egy_fewshot_v2.json` | Combined parameter adaptation + prompt steering |

All variants are evaluated across **all three AL-QASIDA tasks** on Egyptian Arabic (6,495 total generations across 5 systems on NVIDIA A100-SXM4-80GB):
- **Monolingual (`egy`, 200 prompts/system)**: HABIBI, FLORES `dev` — scored with **ALDi**, **NADI**, **ADI2**, **Macro-ADI2**, and **fastText LID**.
- **Cross-lingual (`egy`, 299 prompts/system)**: Cohere (`hehe`), Okapi, ShareGPT — scored with **ALDi**, **NADI**, **ADI2**, **Macro-ADI2**, and **LID**.
- **Machine Translation (all 4 directions, 800 prompts/system)**: `egy-eng`, `egy-msa`, `eng-egy`, `msa-egy` (FLORES `dev`, 200 each) — scored with **chrF++**, **chrF**, **spBLEU**, plus **ADI2 / ALDi / NADI** on into-Egyptian directions (`eng-egy`, `msa-egy`).

---

## Final A100-80GB Results Summary (Seed `42`)

All numbers below are computed directly from the committed A100 outputs in [`results/`](results/) via `al-qasida/eval/correct_scores.py` and `src/analyze_results.py` (see [`results/analysis/variant_summary.csv`](results/analysis/variant_summary.csv) and [`paper/main.tex`](paper/main.tex)).

### 1. Five-System Comparison Across AL-QASIDA Tasks

| System | Mono LID | Mono ALDi | Mono NADI | Mono ADI2 | Xling LID | Xling ADI2 | `egy-eng` chrF++ | `egy-msa` chrF++ | `eng-egy` chrF++ (ADI2) | `msa-egy` chrF++ (ADI2) | Avg MT chrF++ | Avg MT spBLEU | To-EGY ADI2 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Baseline:** `Llama-3.1-8B` | **1.000** | 0.269 | 0.379 | 0.189 | 0.829 | 0.016 | 0.527 | 0.552 | 0.335 (0.010) | 0.499 (0.175) | 0.478 | 0.309 | 0.093 |
| **Var 1:** `NileChat-3B` (Zero-Shot) | 0.980 | 0.569 | 0.697 | 0.454 | 0.896 | 0.281 | **0.549** | 0.496 | 0.382 (0.218) | **0.551** (0.095) | 0.495 | 0.344 | 0.156 |
| **Var 2:** `NileChat-3B` + EGY Prompt | 0.990 | 0.660 | 0.857 | 0.588 | **0.956** | **0.477** | 0.512 | **0.587** | **0.383** (**0.286**) | 0.550 (0.142) | **0.508** | **0.356** | **0.214** |
| **Var 3:** `NileChat-3B` + LoRA | 0.995 | **0.663** | **0.908** | **0.610** | 0.702 | 0.289 | 0.366 | 0.380 | 0.233 (0.080) | 0.379 (0.123) | 0.340 | 0.112 | 0.102 |
| **Var 4:** `NileChat-3B` + LoRA + Prompt | 0.995 | 0.632 | 0.893 | 0.577 | 0.882 | 0.364 | 0.336 | 0.436 | 0.230 (0.082) | 0.346 (0.052) | 0.337 | 0.107 | 0.067 |

### 2. LoRA Training Summary (`lora_training_logs/`)
- **Dataset:** [`ptrdvn/kakugo-arz`](https://huggingface.co/datasets/ptrdvn/kakugo-arz) (AMIYA Open Track compliant; `9,436` train / `497` validation tokenized sequences after `<think>` stripping and `--min-arabic-ratio 0.30`).
- **Setup:** Native `bfloat16` LoRA (`r=16, alpha=32, dropout=0.05`, all 7 Qwen2 attention + MLP projections), `batch_size=8`, `grad_accum=2` (effective batch size `16`), `lr=2e-4` cosine schedule, `epochs=2` (`1,180` optimizer steps on A100-80GB).
- **Convergence:** Training loss dropped from `1.3934` (step 10) → `1.0415` (Epoch 1, step 590) → **`0.8182`** (final logged step 1180); validation loss plateaued from `1.0259` (Epoch 1, ppl `2.790`) to **`1.0276`** (Epoch 2, ppl **`2.794`**), indicating mild Epoch-2 chat specialization.

### 3. Key Empirical Findings
1. **Dialect-specialized 3B outperforms general 8B everywhere:** Zero-shot `NileChat-3B` (3B) beats `Llama-3.1-8B-Instruct` (8B) by **+0.265** Monolingual ADI2 (`0.454` vs. `0.189`), **+0.265** Cross-lingual ADI2 (`0.281` vs. `0.016`), and **+0.017** Avg MT chrF++ (`0.495` vs. `0.478`), slashing Monolingual MSA drift from `64.5%` to `17.0%`.
2. **Task-aware Egyptian prompting (Variant 2) is the best overall multi-task system:** Adding `egy_fewshot_v2.json` boosts Monolingual ADI2 to `0.588` (+0.134), achieves the highest Cross-lingual ADI2 (**`0.477`**, +0.196; `95.6%` LID), and achieves the best MT across Avg chrF++ (**`0.508`**), spBLEU (**`0.356`**), and To-EGY ADI2 (**`0.214`**).
3. **Chat-only LoRA (Variant 3) peaks on Monolingual (`0.610` ADI2, `0.908` NADI) but exhibits negative transfer on MT & Cross-lingual:** Because `kakugo-arz` contains exclusively multi-turn Egyptian chat (zero single-sentence MT pairs and minimal English-prompt → Egyptian-reply pairs), Variant 3 cuts wrong-dialect leakage to `4.0%` on Monolingual but develops turn-bleed / premature-EOS hallucination on MT (`41.3%` To-EGY LID failure, `0.340` chrF++) and defaults to English on `29.8%` of Cross-lingual prompts (`0.289` ADI2). Variant 4 (LoRA + Prompt) partially recovers Cross-lingual (`0.364` ADI2, `88.2%` LID) without recovering MT (`0.337` chrF++).

---

## Repository Structure

```text
.
├── al-qasida/                          # Cleanly vendored & directly patched JHU-CLSP/al-qasida
│   ├── UPSTREAM_VERSION.txt            # Upstream repo URL & exact commit hash (34e4dba...)
│   ├── UPSTREAM_PATCH.diff             # Full git diff of our clean code patches (no notebook regex hacks)
│   ├── data_processing/                # Patched download_flores.py (datasets 4.x + strict dev split)
│   ├── eval/
│   │   ├── evaluator.py                # Patched: nilechat + tiny-test, bf16, cuda:0, batch=32, --cpu,
│   │   │                               #   --max-samples, --system-prompt-file, --lora-adapter, --run-name
│   │   ├── correct_scores.py           # Fixed prep_feature_data import, lazy shared scorers, MT support
│   │   ├── data_organizers.py          # Added --max-samples slicing & per-sample *_samples.csv exports
│   │   └── maps.py                     # Explicitly guarantees all 4 Egyptian MT directions
│   └── analysis/prep_feature_data.py   # Upstream prompt/response extraction helpers
├── src/
│   ├── train_qlora.py                  # Reproducible A100 bf16 LoRA / optional 4-bit QLoRA trainer + --dry-run
│   ├── analyze_results.py              # Reads ONLY our outputs -> CSV, LaTeX tables, plots & error analysis
│   └── prompts/
│       ├── README.md                   # Prompt versioning & AMIYA data-compliance notes
│       ├── egy_system_v1.txt           # Controlled Egyptian dialect system prompt (v1)
│       └── egy_fewshot_v2.json         # Primary Variant 2/4 prompt (system + 2 original Masri shots + MT overrides)
├── notebooks/                          # Thin, fail-fast Google Colab A100 runner notebooks
│   ├── 01_eval_baselines_a100.ipynb    # FLORES dev setup + Variant 1 (NileChat-3B) + Baseline (Llama-3.1-8B)
│   ├── 02_train_lora_a100.ipynb        # Runs src/train_qlora.py on A100 & syncs adapter/curves to Drive
│   └── 03_eval_ablations_and_report_a100.ipynb  # Runs Variants 2-4, correct_scores, analyze_results & zip bundle
├── tests/smoke_data/                   # Minimal 2-row MT smoke fixture for local CPU verification only
├── results/                            # Committed Colab A100 outputs (15 run folders + results/analysis/)
├── lora_training_logs/                 # Real A100 LoRA training curves, step logs & final eval metrics
├── paper/
│   ├── figures/                        # Publication PNG figures embedded in paper/main.tex
│   ├── main.tex                        # Complete ACL/SemEval paper populated with real A100 results
│   └── references.bib                  # Verified BibTeX citations
├── requirements.txt                    # Colab Python 3.12/3.13 + NumPy 2.x compatible dependencies
├── requirements_frozen.txt             # Exact pip freeze snapshot captured from the Colab A100 runtime
├── STUDY_GUIDE.md                      # Team walkthrough of code, metrics, results & TA oral Q&A prep
└── README.md                           # This file
```

---

## AMIYA Shared Task Data Compliance

Per the official AMIYA (VarDial 2027) shared task rules:
- **Strictly Prohibited for Training:** FLORES `devtest`, MADAR-26 `test`, Palm, Alexandria, and AL-QASIDA development prompts.
- **Built-in Enforcement:**
  1. `al-qasida/data_processing/download_flores.py` enforces `split="dev"` via assertion (`assert split == "dev"`).
  2. `src/train_qlora.py` runs `check_amiya_data_compliance()` and aborts if `--dataset-path` matches any prohibited benchmark name.
  3. All few-shot demonstrations in `src/prompts/egy_fewshot_v2.json` are 100% newly authored everyday Egyptian Arabic examples with zero benchmark overlap.
  4. AL-QASIDA is used strictly for development evaluation.

---

## Reproduction Instructions

### 1. Local CPU End-to-End Smoke Verification (No GPU / No Large Downloads)

Verify every script end-to-end on CPU using the tiny Qwen2.5 test model (`trl-internal-testing/tiny-Qwen2ForCausalLM-2.5`, ~20 MB; registered as `--llm tiny-test`) with `--cpu --max-samples 2`:

```bash
# 1. Install dependencies (without overwriting system CUDA/torch if already present)
pip install -r requirements.txt

# 2. Dry-run LoRA training (streams 4 rows from ptrdvn/kakugo-arz on CPU without downloading the full dataset)
python3 src/train_qlora.py --dry-run --dataset-path ptrdvn/kakugo-arz --system-prompt-file src/prompts/egy_system_v1.txt --output-dir tests/tmp_dryrun_lora

# 3. Run AL-QASIDA evaluator on CPU (Monolingual, Cross-lingual + Prompt, MT + LoRA)
cd al-qasida/eval
python3 evaluator.py \
  --data-dir ../data_processing/data \
  --llm tiny-test --dialects egy --cpu --max-samples 2 --max-new-tokens 16 \
  --out-dir ../../tests/tmp_eval_out

python3 evaluator.py \
  --data-dir ../data_processing/data \
  --llm tiny-test --dialects egy --task crosslingual --cpu --max-samples 2 --max-new-tokens 16 \
  --system-prompt-file ../../src/prompts/egy_fewshot_v2.json \
  --out-dir ../../tests/tmp_eval_out

python3 evaluator.py \
  --data-dir ../../tests/smoke_data \
  --llm tiny-test --dialects egy-eng --task mt --cpu --max-samples 2 --max-new-tokens 16 \
  --lora-adapter ../../tests/tmp_dryrun_lora/adapter \
  --out-dir ../../tests/tmp_eval_out

# 4. Run prompt-stripped score correction
python3 correct_scores.py --outputs-dir ../../tests/tmp_eval_out --cpu

# 5. Generate quantitative tables (CSV + LaTeX), plots & qualitative error analysis
cd ../..
python3 src/analyze_results.py \
  --results-dir tests/tmp_eval_out \
  --out-dir tests/tmp_eval_out/analysis
```

### 2. Full A100 Training & Evaluation (Google Colab A100)

**Prerequisites:**
1. Accept gated Hugging Face licenses for [`UBC-NLP/NileChat-3B`](https://huggingface.co/UBC-NLP/NileChat-3B), [`openlanguagedata/flores_plus`](https://huggingface.co/datasets/openlanguagedata/flores_plus) (or [`facebook/flores`](https://huggingface.co/datasets/facebook/flores)), and [`meta-llama/Meta-Llama-3.1-8B-Instruct`](https://huggingface.co/meta-llama/Meta-Llama-3.1-8B-Instruct).
2. Store your Hugging Face Read token in Google Colab Secrets under the name `HF_TOKEN`.
3. Each notebook is pre-configured with `REPO_URL = "https://github.com/omar-hamed-cs/amiya-vardial2027-egy.git"` to clone this repository directly on Colab (with Google Drive fallback at `/MyDrive/AMIYA_VarDial2027_EGY/repo`).
4. Notebook 02 automatically loads the public, ungated, AMIYA Open Track compliant Hugging Face dataset [`ptrdvn/kakugo-arz`](https://huggingface.co/datasets/ptrdvn/kakugo-arz) (Apache-2.0, 41,902 Egyptian Arabic conversations/instructions; zero manual Drive dataset upload required).

**Execution Order (NVIDIA A100 Runtime, Fixed Seed `42`):**
1. Run [`notebooks/01_eval_baselines_a100.ipynb`](notebooks/01_eval_baselines_a100.ipynb) — Prepares FLORES `dev` splits and evaluates **Variant 1** (`nilechat`) and **Baseline** (`llama`).
2. Run [`notebooks/02_train_lora_a100.ipynb`](notebooks/02_train_lora_a100.ipynb) — Fine-tunes `UBC-NLP/NileChat-3B` with native `bfloat16` LoRA (`r=16, alpha=32, lr=2e-4, epochs=2, seed=42`) on `ptrdvn/kakugo-arz` and saves the adapter + loss curves to Drive.
3. Run [`notebooks/03_eval_ablations_and_report_a100.ipynb`](notebooks/03_eval_ablations_and_report_a100.ipynb) — Evaluates **Variants 2–4**, runs `correct_scores.py` and `src/analyze_results.py`, and exports a timestamped reproducibility `.zip` bundle.
4. All real Colab A100 outputs (`results/`, `lora_training_logs/`, `requirements_frozen.txt`, and `paper/figures/`) are committed in this repository. To regenerate all tables, charts, and qualitative error reports from the saved outputs locally (CPU-only, ~5 seconds), run:
   ```bash
   python3 src/analyze_results.py --results-dir results --out-dir results/analysis
   ```
   To compile the ACL/SemEval paper PDF from [`paper/main.tex`](paper/main.tex):
   ```bash
   cd paper && pdflatex main.tex && bibtex main && pdflatex main.tex && pdflatex main.tex
   ```

### 3. Exact Standalone CLI Commands (For Headless GPU Servers)

```bash
export HF_TOKEN="<your_hf_token>"

# Prepare FLORES dev splits (AMIYA compliant)
cd al-qasida/data_processing
python3 download_flores.py --egy-only && python3 create_dataset.py

# Variant 1: NileChat-3B zero-shot
cd ../eval
python3 evaluator.py --data-dir ../data_processing/data --llm nilechat --run-name nilechat --dialects egy --batch-size 32 --seed 42
python3 evaluator.py --data-dir ../data_processing/data --llm nilechat --run-name nilechat --task crosslingual --dialects egy --batch-size 32 --seed 42
python3 evaluator.py --data-dir ../data_processing/data --llm nilechat --run-name nilechat --task mt --dialects egy-eng egy-msa eng-egy msa-egy --batch-size 32 --seed 42

# Variant 2: NileChat-3B + Egyptian Prompt
python3 evaluator.py --data-dir ../data_processing/data --llm nilechat --run-name nilechat_prompt --system-prompt-file ../../src/prompts/egy_fewshot_v2.json --dialects egy --batch-size 32 --seed 42
python3 evaluator.py --data-dir ../data_processing/data --llm nilechat --run-name nilechat_prompt --system-prompt-file ../../src/prompts/egy_fewshot_v2.json --task crosslingual --dialects egy --batch-size 32 --seed 42
python3 evaluator.py --data-dir ../data_processing/data --llm nilechat --run-name nilechat_prompt --system-prompt-file ../../src/prompts/egy_fewshot_v2.json --task mt --dialects egy-eng egy-msa eng-egy msa-egy --batch-size 32 --seed 42

# Train Variant 3 LoRA adapter (from repo root, directly loading HF dataset ptrdvn/kakugo-arz)
cd ../..
python3 src/train_qlora.py --model-id UBC-NLP/NileChat-3B --dataset-path ptrdvn/kakugo-arz --max-samples 10000 --epochs 2 --min-arabic-ratio 0.30 --system-prompt-file src/prompts/egy_system_v1.txt --output-dir outputs/nilechat_lora_egy_s42 --seed 42

# Variant 3 (LoRA) & Variant 4 (LoRA + Prompt): pass --lora-adapter ../../outputs/nilechat_lora_egy_s42/adapter
# Then re-score and analyze:
cd al-qasida/eval && python3 correct_scores.py
cd ../.. && python3 src/analyze_results.py --results-dir al-qasida/llm_outputs --out-dir results/analysis
```

---

## AI-Assistance Disclosure

In accordance with course academic integrity guidelines, we disclose that AI coding assistants (Antigravity / Gemini) were used during repository scaffolding, code refactoring of the vendored `al-qasida` evaluation harness, boilerplate script structuring (`src/train_qlora.py`, `src/analyze_results.py`), LaTeX formatting templates, and debugging compatibility issues (`datasets 4.x`, NumPy 2.x fastText, Qwen2 chat-template handling). All experimental design decisions, AMIYA data selection and compliance checks, Colab A100 training/evaluation runs, error-analysis interpretation, and final paper writing/verification are authored and owned by the project team. No benchmark scores or citations were fabricated by any AI tool.

---

## Individual Contributions (Team Placeholder — Complete Before Final Submission)

> Every team member must own substantive modeling, implementation, or experimental work (not solely writing or slides). Update names, IDs, and verified responsibilities before submission.

| Team Member | Student ID | Core Technical & Experimental Ownership |
| :--- | :--- | :--- |
| `[Member 1 Name]` | `[ID]` | AL-QASIDA integration, FLORES `dev` pipeline, Baseline (`Llama-3.1-8B`) & Variant 1 (`NileChat-3B`) A100 evaluations, score-correction validation |
| `[Member 2 Name]` | `[ID]` | Prompt engineering & controlled ablation design (`src/prompts/egy_system_v1.txt`, `egy_fewshot_v2.json`), Variant 2 evaluation & MT direction routing analysis |
| `[Member 3 Name]` | `[ID]` | Approved AMIYA training data curation & compliance audit, `src/train_qlora.py` LoRA hyperparameter tuning & A100 training runs (Variants 3 & 4) |
| `[Member 4 Name]` | `[ID]` | Quantitative/qualitative analysis pipeline (`src/analyze_results.py`), error taxonomy labeling (MSA drift vs. dialect confusion), statistical reporting & paper synthesis |
