#!/usr/bin/env python3
"""
Quantitative & qualitative analysis script for AMIYA Shared Task (Egyptian Arabic `egy`).

Reads ONLY our evaluated model outputs from `--results-dir` (default: `results/`),
builds side-by-side variant comparison tables (CSV + LaTeX), generates publication-ready
matplotlib charts, and exports qualitative error-analysis examples (MSA drift, wrong-dialect
confusion, lowest ADI2, and lowest chrF++ MT samples).
"""

import argparse
import glob
import os
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# Canonical display names & ordering for controlled ablation variants
DEFAULT_VARIANT_ORDER = [
    "llama",
    "nilechat",
    "nilechat_prompt",
    "nilechat_lora",
    "nilechat_lora_prompt",
    "tiny-test",
]

VARIANT_LABELS = {
    "llama": "Baseline: Llama-3.1-8B",
    "nilechat": "Var 1: NileChat-3B (Zero-Shot)",
    "nilechat_prompt": "Var 2: NileChat-3B + EGY Prompt",
    "nilechat_lora": "Var 3: NileChat-3B + LoRA",
    "nilechat_lora_prompt": "Var 4: NileChat-3B + LoRA + Prompt",
    "tiny-test": "Smoke Test: tiny-random-Qwen2",
}

KNOWN_TASKS = ("monolingual", "crosslingual", "mt")


def parse_run_folder(folder_name: str) -> Optional[Tuple[str, str]]:
    """Split `<run_name>_<task>` into `(run_name, task)` for known tasks."""
    for task in KNOWN_TASKS:
        suffix = f"_{task}"
        if folder_name.endswith(suffix):
            return folder_name[: -len(suffix)], task
    return None


def parse_metric_filename(filename: str) -> Tuple[str, str, str]:
    """Parse `Dialect{ID|MT}_<GENRE>_<dialect>_{metrics|samples}.csv`."""
    stem = filename
    for tail in ("_metrics.csv", "_samples.csv"):
        if stem.endswith(tail):
            stem = stem[: -len(tail)]
            break
    parts = stem.split("_")
    if len(parts) < 3:
        return "UNKNOWN", "UNKNOWN", stem
    prefix = parts[0]
    genre = parts[1]
    dialect = "_".join(parts[2:])
    return prefix, genre, dialect


def discover_result_files(
    results_dir: Path,
    suffix: str,
    allowed_runs: Optional[List[str]] = None,
) -> List[Tuple[str, str, Path]]:
    """Find ONLY our project's evaluation CSVs matching `<run>_<task>/*_<suffix>.csv`."""
    found: List[Tuple[str, str, Path]] = []
    if not results_dir.exists():
        return found

    # Support both `<results_dir>/<run>_<task>/*.csv` and `<results_dir>/llm_outputs/<run>_<task>/*.csv`
    search_roots = [results_dir]
    if (results_dir / "llm_outputs").is_dir():
        search_roots.append(results_dir / "llm_outputs")

    seen_paths = set()
    for root in search_roots:
        for folder in sorted(root.iterdir()):
            if not folder.is_dir():
                continue
            parsed = parse_run_folder(folder.name)
            if not parsed:
                continue
            run_name, task = parsed
            if allowed_runs and run_name not in allowed_runs:
                continue
            for csv_path in sorted(folder.glob(f"*_{suffix}.csv")):
                resolved = csv_path.resolve()
                if resolved not in seen_paths:
                    seen_paths.add(resolved)
                    found.append((run_name, task, csv_path))
    return found


def sort_runs(runs: List[str]) -> List[str]:
    rank = {name: idx for idx, name in enumerate(DEFAULT_VARIANT_ORDER)}
    return sorted(set(runs), key=lambda r: (rank.get(r, 999), r))


def load_all_metrics(
    results_dir: Path, allowed_runs: Optional[List[str]] = None
) -> pd.DataFrame:
    entries = discover_result_files(results_dir, suffix="metrics", allowed_runs=allowed_runs)
    if not entries:
        raise FileNotFoundError(
            f"No '*_metrics.csv' files found under '{results_dir}'. "
            "Run evaluation (or place Colab A100 outputs in results/) first."
        )

    rows = []
    for run_name, task, csv_path in entries:
        _, genre, dialect = parse_metric_filename(csv_path.name)
        df = pd.read_csv(csv_path)
        for _, row in df.iterrows():
            rec = {
                "run_name": run_name,
                "variant_label": VARIANT_LABELS.get(run_name, run_name),
                "task": task,
                "genre": genre,
                "dialect": dialect,
                "source_file": str(csv_path),
            }
            for col in df.columns:
                rec[col] = row[col]
            rows.append(rec)

    metrics_df = pd.DataFrame(rows)
    return metrics_df


def build_variant_summary(metrics_df: pd.DataFrame) -> pd.DataFrame:
    """Build a compact side-by-side table across variants for paper reporting."""
    ordered_runs = sort_runs(metrics_df["run_name"].tolist())
    summary_rows = []

    for run_name in ordered_runs:
        sub = metrics_df[metrics_df["run_name"] == run_name]
        row: Dict[str, object] = {
            "run_name": run_name,
            "variant": VARIANT_LABELS.get(run_name, run_name),
        }

        # Monolingual (egy)
        mono = sub[(sub["task"] == "monolingual") & (sub["dialect"] == "egy")]
        for col, out_col in (
            ("score", "mono_adi2"),
            ("dialectness", "mono_aldi"),
            ("prob", "mono_nadi"),
            ("macro_score", "mono_macro_adi2"),
            ("acc", "mono_lid_acc"),
        ):
            row[out_col] = float(mono[col].mean()) if (not mono.empty and col in mono.columns) else np.nan

        # Cross-lingual (egy)
        xling = sub[(sub["task"] == "crosslingual") & (sub["dialect"] == "egy")]
        for col, out_col in (
            ("score", "xling_adi2"),
            ("dialectness", "xling_aldi"),
            ("prob", "xling_nadi"),
            ("macro_score", "xling_macro_adi2"),
            ("acc", "xling_lid_acc"),
        ):
            row[out_col] = float(xling[col].mean()) if (not xling.empty and col in xling.columns) else np.nan

        # Machine Translation (all 4 EGY directions + averages)
        mt = sub[sub["task"] == "mt"]
        chrf_col = "ChrF++_corpus_score" if "ChrF++_corpus_score" in mt.columns else "ChrF_corpus_score"
        for direction in ("egy-eng", "egy-msa", "eng-egy", "msa-egy"):
            d_sub = mt[mt["dialect"] == direction]
            row[f"mt_{direction}_chrfpp"] = (
                float(d_sub[chrf_col].mean())
                if (not d_sub.empty and chrf_col in d_sub.columns)
                else np.nan
            )
            if direction.endswith("-egy"):
                row[f"mt_{direction}_adi2"] = (
                    float(d_sub["score"].mean())
                    if (not d_sub.empty and "score" in d_sub.columns)
                    else np.nan
                )

        row["mt_avg_chrfpp"] = (
            float(mt[chrf_col].mean()) if (not mt.empty and chrf_col in mt.columns) else np.nan
        )
        row["mt_avg_spbleu"] = (
            float(mt["SpBLEU_corpus_score"].mean())
            if (not mt.empty and "SpBLEU_corpus_score" in mt.columns)
            else np.nan
        )
        mt_to_egy = mt[mt["dialect"].isin(["eng-egy", "msa-egy"])]
        row["mt_to_egy_adi2"] = (
            float(mt_to_egy["score"].mean())
            if (not mt_to_egy.empty and "score" in mt_to_egy.columns)
            else np.nan
        )
        summary_rows.append(row)

    return pd.DataFrame(summary_rows)


def _fmt(val: object, digits: int = 3) -> str:
    if val is None or (isinstance(val, float) and np.isnan(val)):
        return "--"
    return f"{float(val):.{digits}f}"


def _tex_escape(text: str) -> str:
    return (
        str(text)
        .replace("\\", "\\textbackslash{}")
        .replace("_", "\\_")
        .replace("&", "\\&")
        .replace("%", "\\%")
        .replace("#", "\\#")
    )


def export_latex_tables(summary_df: pd.DataFrame, out_path: Path) -> None:
    """Export publication-grade ACL/SemEval booktabs LaTeX tables."""
    lines = [
        "% Auto-generated by src/analyze_results.py — DO NOT HAND-EDIT SCORES",
        "\\begin{table*}[t]",
        "\\centering",
        "\\small",
        "\\begin{tabular}{lcccccc}",
        "\\toprule",
        "\\textbf{System / Variant} & \\multicolumn{3}{c}{\\textbf{Monolingual (\\texttt{egy})}} & \\multicolumn{3}{c}{\\textbf{Cross-lingual (\\texttt{egy})}} \\\\",
        "\\cmidrule(lr){2-4} \\cmidrule(lr){5-7}",
        " & \\textbf{ALDi} & \\textbf{NADI} & \\textbf{ADI2} & \\textbf{ALDi} & \\textbf{NADI} & \\textbf{ADI2} \\\\",
        "\\midrule",
    ]
    for _, r in summary_df.iterrows():
        lines.append(
            f"{_tex_escape(r['variant'])} & "
            f"{_fmt(r.get('mono_aldi'))} & {_fmt(r.get('mono_nadi'))} & {_fmt(r.get('mono_adi2'))} & "
            f"{_fmt(r.get('xling_aldi'))} & {_fmt(r.get('xling_nadi'))} & {_fmt(r.get('xling_adi2'))} \\\\"
        )
    lines.extend(
        [
            "\\bottomrule",
            "\\end{tabular}",
            "\\caption{AL-QASIDA development set results on Egyptian Arabic (\\texttt{egy}) Monolingual and Cross-lingual generation. ALDi measures dialectness, NADI measures Egyptian dialect probability, and ADI2 = ALDi $\\times$ NADI (gated by Arabic LID).}",
            "\\label{tab:mono-xling-results}",
            "\\end{table*}",
            "",
            "\\begin{table*}[t]",
            "\\centering",
            "\\small",
            "\\begin{tabular}{lcccccc}",
            "\\toprule",
            "\\textbf{System / Variant} & \\textbf{egy-eng} & \\textbf{egy-msa} & \\textbf{eng-egy} & \\textbf{msa-egy} & \\textbf{Avg chrF++} & \\textbf{To-EGY ADI2} \\\\",
            "\\midrule",
        ]
    )
    for _, r in summary_df.iterrows():
        lines.append(
            f"{_tex_escape(r['variant'])} & "
            f"{_fmt(r.get('mt_egy-eng_chrfpp'))} & {_fmt(r.get('mt_egy-msa_chrfpp'))} & "
            f"{_fmt(r.get('mt_eng-egy_chrfpp'))} & {_fmt(r.get('mt_msa-egy_chrfpp'))} & "
            f"{_fmt(r.get('mt_avg_chrfpp'))} & {_fmt(r.get('mt_to_egy_adi2'))} \\\\"
        )
    lines.extend(
        [
            "\\bottomrule",
            "\\end{tabular}",
            "\\caption{AL-QASIDA Machine Translation development results across all four Egyptian Arabic directions (chrF++ corpus scores and average into-Egyptian ADI2).}",
            "\\label{tab:mt-results}",
            "\\end{table*}",
            "",
        ]
    )
    out_path.write_text("\n".join(lines), encoding="utf-8")


def generate_charts(metrics_df: pd.DataFrame, summary_df: pd.DataFrame, out_dir: Path) -> List[Path]:
    """Generate publication-ready matplotlib charts."""
    saved: List[Path] = []
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})

    # Chart 1: Monolingual & Cross-lingual ADI2 / ALDi / NADI across variants
    mono_cols = [c for c in ("mono_aldi", "mono_nadi", "mono_adi2", "xling_aldi", "xling_nadi", "xling_adi2") if c in summary_df.columns]
    if mono_cols and not summary_df[mono_cols].isna().all().all():
        fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.8), sharey=True)
        variants = summary_df["variant"].tolist()
        x = np.arange(len(variants))
        width = 0.25

        for ax, prefix, title in (
            (axes[0], "mono", "Monolingual (egy)"),
            (axes[1], "xling", "Cross-lingual (egy)"),
        ):
            aldi_v = summary_df[f"{prefix}_aldi"].fillna(0.0).values
            nadi_v = summary_df[f"{prefix}_nadi"].fillna(0.0).values
            adi2_v = summary_df[f"{prefix}_adi2"].fillna(0.0).values

            ax.bar(x - width, aldi_v, width, label="ALDi (Dialectness)", color="#4C72B0")
            ax.bar(x, nadi_v, width, label="NADI (EGY Prob)", color="#55A868")
            ax.bar(x + width, adi2_v, width, label="ADI2 (Joint Score)", color="#C44E52")
            ax.set_title(title, fontweight="bold")
            ax.set_xticks(x)
            ax.set_xticklabels(variants, rotation=20, ha="right", fontsize=8.5)
            ax.set_ylim(0, 1.05)
            ax.grid(axis="y", linestyle="--", alpha=0.35)

        axes[0].set_ylabel("Score (0.0 – 1.0)")
        axes[1].legend(loc="upper right", frameon=True)
        fig.suptitle("AL-QASIDA Egyptian Arabic Generation Fidelity by Variant", fontweight="bold", y=1.02)
        plt.tight_layout()
        p1 = out_dir / "fig_monolingual_crosslingual_adi2.png"
        fig.savefig(p1, dpi=200, bbox_inches="tight")
        plt.close(fig)
        saved.append(p1)

    # Chart 2: Machine Translation chrF++ across all 4 Egyptian directions
    mt_dirs = ["egy-eng", "egy-msa", "eng-egy", "msa-egy"]
    mt_cols = [f"mt_{d}_chrfpp" for d in mt_dirs if f"mt_{d}_chrfpp" in summary_df.columns]
    if mt_cols and not summary_df[mt_cols].isna().all().all():
        fig, ax = plt.subplots(figsize=(9.5, 4.6))
        plot_df = summary_df.set_index("variant")[mt_cols].rename(
            columns={f"mt_{d}_chrfpp": d for d in mt_dirs}
        )
        plot_df.plot(kind="bar", ax=ax, edgecolor="black", alpha=0.88)
        ax.set_title("AL-QASIDA Machine Translation (chrF++) Across Egyptian Directions", fontweight="bold")
        ax.set_ylabel("chrF++ (0.0 – 1.0)")
        ax.set_xlabel("")
        ax.set_ylim(0, 1.05)
        ax.grid(axis="y", linestyle="--", alpha=0.35)
        plt.xticks(rotation=18, ha="right")
        plt.tight_layout()
        p2 = out_dir / "fig_mt_chrf_comparison.png"
        fig.savefig(p2, dpi=200, bbox_inches="tight")
        plt.close(fig)
        saved.append(p2)

    # Chart 3: Per-split / per-genre ADI2 breakdown
    if "score" in metrics_df.columns and not metrics_df["score"].isna().all():
        fig_h = max(4.0, 0.42 * len(metrics_df) + 1.5)
        fig, ax = plt.subplots(figsize=(10.5, fig_h))
        plot_m = metrics_df.copy()
        plot_m["split_label"] = (
            plot_m["run_name"] + " | " + plot_m["task"] + " | " + plot_m["genre"] + " (" + plot_m["dialect"] + ")"
        )
        score_cols = [c for c in ("dialectness", "prob", "score", "ChrF++_corpus_score") if c in plot_m.columns]
        plot_m.set_index("split_label")[score_cols].plot(kind="barh", ax=ax, edgecolor="black", alpha=0.88)
        ax.set_title("Per-Split AL-QASIDA Evaluation Breakdown", fontweight="bold")
        ax.set_xlabel("Score (0.0 – 1.0)")
        ax.set_ylabel("")
        ax.set_xlim(0, 1.05)
        ax.grid(axis="x", linestyle="--", alpha=0.35)
        ax.invert_yaxis()
        plt.tight_layout()
        p3 = out_dir / "fig_genre_breakdown.png"
        fig.savefig(p3, dpi=200, bbox_inches="tight")
        plt.close(fig)
        saved.append(p3)

    return saved


def run_qualitative_error_analysis(
    results_dir: Path,
    out_dir: Path,
    allowed_runs: Optional[List[str]] = None,
    top_k: int = 15,
) -> Dict[str, Path]:
    """Export MSA drift, wrong-dialect, lowest ADI2, and lowest chrF++ examples for paper discussion."""
    err_dir = out_dir / "error_analysis"
    err_dir.mkdir(parents=True, exist_ok=True)
    exported: Dict[str, Path] = {}

    sample_entries = discover_result_files(results_dir, suffix="samples", allowed_runs=allowed_runs)
    if not sample_entries:
        note = err_dir / "error_analysis_report.md"
        note.write_text(
            "# Qualitative Error Analysis\n\nNo `*_samples.csv` files were found to analyze.\n",
            encoding="utf-8",
        )
        exported["report"] = note
        return exported

    frames = []
    for run_name, task, csv_path in sample_entries:
        _, genre, dialect = parse_metric_filename(csv_path.name)
        df = pd.read_csv(csv_path)
        df.insert(0, "run_name", run_name)
        df.insert(1, "task", task)
        df.insert(2, "genre", genre)
        df.insert(3, "dialect", dialect)
        frames.append(df)

    all_samples = pd.concat(frames, ignore_index=True)

    # 1. Error Taxonomy per Variant on Egyptian-target splits
    egy_samples = all_samples[
        (all_samples["task"].isin(["monolingual", "crosslingual"]))
        | (all_samples["dialect"].isin(["eng-egy", "msa-egy"]))
    ].copy()

    tax_rows = []
    if not egy_samples.empty:
        for (run_name, task), grp in egy_samples.groupby(["run_name", "task"]):
            n = len(grp)
            lid_fail = int((grp.get("acc", 1) == 0).sum()) if "acc" in grp.columns else 0
            valid_ar = grp[grp["acc"] == 1] if "acc" in grp.columns else grp
            msa_drift = int((valid_ar["dialectness"] < 0.30).sum()) if "dialectness" in valid_ar.columns else 0
            wrong_dial = (
                int(((valid_ar["dialectness"] >= 0.30) & (valid_ar["prob"] < 0.50)).sum())
                if ("dialectness" in valid_ar.columns and "prob" in valid_ar.columns)
                else 0
            )
            strong_egy = int((valid_ar["score"] >= 0.50).sum()) if "score" in valid_ar.columns else 0
            tax_rows.append(
                {
                    "run_name": run_name,
                    "task": task,
                    "total_samples": n,
                    "lid_failure_pct": 100.0 * lid_fail / n if n else 0.0,
                    "msa_drift_pct": 100.0 * msa_drift / n if n else 0.0,
                    "wrong_dialect_pct": 100.0 * wrong_dial / n if n else 0.0,
                    "strong_egy_adi2_ge_0.5_pct": 100.0 * strong_egy / n if n else 0.0,
                    "mean_aldi": float(grp["dialectness"].mean()) if "dialectness" in grp.columns else np.nan,
                    "mean_nadi": float(grp["prob"].mean()) if "prob" in grp.columns else np.nan,
                    "mean_adi2": float(grp["score"].mean()) if "score" in grp.columns else np.nan,
                }
            )
    tax_df = pd.DataFrame(tax_rows)
    tax_path = err_dir / "error_taxonomy_summary.csv"
    tax_df.to_csv(tax_path, index=False)
    exported["taxonomy"] = tax_path

    # 2. MSA Drift Examples (valid Arabic output, lowest ALDi dialectness)
    msa_candidates = egy_samples.copy()
    if "acc" in msa_candidates.columns:
        valid_ar_only = msa_candidates[msa_candidates["acc"] == 1]
        if not valid_ar_only.empty:
            msa_candidates = valid_ar_only
    if not msa_candidates.empty and "dialectness" in msa_candidates.columns:
        msa_df = msa_candidates.sort_values(by=["dialectness", "score"], ascending=True).head(top_k)
        msa_path = err_dir / "msa_drift_examples.csv"
        msa_df.to_csv(msa_path, index=False)
        exported["msa_drift"] = msa_path

    # 3. Lowest ADI2 Examples
    if not egy_samples.empty and "score" in egy_samples.columns:
        low_adi2_df = egy_samples.sort_values(by="score", ascending=True).head(top_k)
        low_adi2_path = err_dir / "lowest_adi2_examples.csv"
        low_adi2_df.to_csv(low_adi2_path, index=False)
        exported["lowest_adi2"] = low_adi2_path

    # 4. Lowest chrF++ MT Examples
    mt_samples = all_samples[all_samples["task"] == "mt"].copy()
    chrf_col = "chrf++" if "chrf++" in mt_samples.columns else ("chrf" if "chrf" in mt_samples.columns else None)
    if not mt_samples.empty and chrf_col:
        low_mt_df = mt_samples.sort_values(by=chrf_col, ascending=True).head(top_k)
        low_mt_path = err_dir / "lowest_chrfpp_mt_examples.csv"
        low_mt_df.to_csv(low_mt_path, index=False)
        exported["lowest_mt"] = low_mt_path

    # 5. Concise Markdown Error Analysis Summary
    md_lines = [
        "# Qualitative Error Analysis Report",
        "",
        f"Analyzed **{len(all_samples)}** total generated samples across **{all_samples['run_name'].nunique()}** variant(s).",
        "",
        "## Error Taxonomy Summary (Egyptian-Target Splits)",
        "",
    ]
    if not tax_df.empty:
        md_lines.append(tax_df.to_markdown(index=False))
    else:
        md_lines.append("_No Egyptian-target samples available._")

    if "msa_drift" in exported:
        md_lines.extend(["", "## Sample MSA-Drift Cases (Lowest ALDi among Arabic outputs)", ""])
        for _, r in pd.read_csv(exported["msa_drift"]).head(5).iterrows():
            md_lines.append(
                f"- **[{r['run_name']} | {r['task']}/{r['genre']}]** "
                f"`ALDi={r.get('dialectness', 0):.3f}`, `NADI={r.get('prob', 0):.3f}`, `ADI2={r.get('score', 0):.3f}`\n"
                f"  - Prompt: `{str(r.get('prompts', ''))[:160]}`\n"
                f"  - Generation: `{str(r.get('generations', ''))[:200]}`"
            )

    if "lowest_mt" in exported:
        md_lines.extend(["", "## Sample Lowest-chrF++ MT Cases", ""])
        for _, r in pd.read_csv(exported["lowest_mt"]).head(5).iterrows():
            md_lines.append(
                f"- **[{r['run_name']} | {r['dialect']}/{r['genre']}]** "
                f"`chrF++={r.get('chrf++', r.get('chrf', 0)):.3f}`\n"
                f"  - Reference: `{str(r.get('refs', ''))[:160]}`\n"
                f"  - Hypothesis: `{str(r.get('generations', ''))[:160]}`"
            )

    report_path = err_dir / "error_analysis_report.md"
    report_path.write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    exported["report"] = report_path
    return exported


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Analyze AMIYA / AL-QASIDA evaluation outputs and build paper tables & plots."
    )
    parser.add_argument(
        "--results-dir",
        type=str,
        default="results",
        help="Directory containing `<run>_<task>/*_metrics.csv` and `*_samples.csv` folders",
    )
    parser.add_argument(
        "--out-dir",
        type=str,
        default=None,
        help="Output directory for CSV/LaTeX tables, figures, and error analysis (default: <results-dir>/analysis)",
    )
    parser.add_argument(
        "--runs",
        nargs="+",
        default=None,
        help="Optional whitelist of run names to include (e.g. llama nilechat nilechat_prompt nilechat_lora)",
    )
    parser.add_argument("--top-k", type=int, default=15, help="Number of error examples per category")
    args = parser.parse_args()

    results_dir = Path(args.results_dir)
    out_dir = Path(args.out_dir) if args.out_dir else (results_dir / "analysis")
    out_dir.mkdir(parents=True, exist_ok=True)

    metrics_df = load_all_metrics(results_dir, allowed_runs=args.runs)
    metrics_df.to_csv(out_dir / "all_metrics_raw.csv", index=False)

    summary_df = build_variant_summary(metrics_df)
    summary_df.to_csv(out_dir / "variant_summary.csv", index=False)

    tex_path = out_dir / "tables.tex"
    export_latex_tables(summary_df, tex_path)

    charts = generate_charts(metrics_df, summary_df, out_dir)
    err_exports = run_qualitative_error_analysis(
        results_dir=results_dir, out_dir=out_dir, allowed_runs=args.runs, top_k=args.top_k
    )

    print("=" * 72)
    print(f"[OK] Loaded {len(metrics_df)} metric rows across {summary_df['run_name'].nunique()} variant(s).")
    print(f"[OK] Raw metrics CSV    : {out_dir / 'all_metrics_raw.csv'}")
    print(f"[OK] Variant summary CSV: {out_dir / 'variant_summary.csv'}")
    print(f"[OK] LaTeX tables       : {tex_path}")
    for c in charts:
        print(f"[OK] Chart              : {c}")
    for k, p in err_exports.items():
        print(f"[OK] Error analysis ({k}): {p}")
    print("=" * 72)
    print("\nVariant Summary Preview:")
    print(summary_df.to_string(index=False))


if __name__ == "__main__":
    main()
