# Egyptian Arabic (`egy`) Prompt Templates

Versioned prompt templates for controlled prompt-engineering ablations in AMIYA (VarDial 2027) evaluated on AL-QASIDA.

## Files

| File | Variant Usage | Format | Description |
| :--- | :--- | :--- | :--- |
| `egy_system_v1.txt` | Prompt ablation (zero-shot system prompt) | Plain text | Concise Egyptian Arabic system instruction discouraging MSA drift while preserving explicit translation target languages. |
| `egy_fewshot_v2.json` | **Variant 2 (primary prompt ablation)** & **Variant 4 (LoRA + prompt)** | Structured JSON | Egyptian Arabic system prompt + 2 original Masri few-shot chat turns + task-aware MT overrides (`mt_to_egy`, `mt_from_egy_to_eng`, `mt_from_egy_to_msa`) so `egy-eng` and `egy-msa` translation directions are never forced into Arabic output. |

## Data Compliance Note
All few-shot demonstrations in `egy_fewshot_v2.json` are 100% newly authored everyday Egyptian Arabic examples with zero overlap with any off-limits benchmark datasets (FLORES devtest, MADAR-26 test, Palm, Alexandria, or AL-QASIDA dev prompts).
