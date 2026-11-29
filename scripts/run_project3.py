"""Single reproducible CLI entrypoint for Project 3 (Option 3)."""
from __future__ import annotations

import argparse
from pathlib import Path
from cfquant.project3.study import run_project3_study


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Project 3 (Option 3) factor study.")
    parser.add_argument("--config", default="configs/project3.yaml", help="Path to Project 3 YAML config.")
    parser.add_argument("--mode", choices=["auto", "real", "sample"], default="auto",
                        help="auto: use real snapshot if present, else sample smoke run.")
    parser.add_argument("--output", default=None, help="Optional custom evidence output directory.")
    args = parser.parse_args()

    root = Path(__file__).resolve().parents[1]
    summary = run_project3_study(root, config_path=args.config, output_dir=args.output, mode=args.mode)
    print(f"[Project 3] Completed in mode={summary['data_mode']} | assets={summary['dataset']['assets']}")
    print(f"  Train/Dev: {summary['splits']['dev'][0]} ~ {summary['splits']['dev'][1]}")
    print(f"  Val/Eval:  {summary['splits']['eval'][0]} ~ {summary['splits']['eval'][1]}")
    print(
        f"  P5 Holdout: {summary['splits']['p5_holdout'][0]} ~ {summary['splits']['p5_holdout'][1]} "
        f"(tuning_performed={summary['splits'].get('p5_holdout_tuning_performed', False)}, "
        f"one_shot_eval={summary['splits'].get('p5_holdout_one_shot_eval', False)})"
    )
    print("  --- Validation (Eval) ---")
    for arm_key in ("A_baseline", "B_new_factor", "C_composite", "V_variant", "P_placebo"):
        arm = summary["arms"][arm_key]
        print(f"    {arm['label']}: RankIC={arm['rank_ic_mean']:.4f} | NetRet={arm['total_return']:.2%} | Sharpe={arm['sharpe']:.3f}")
    if summary.get("holdout_final_eval"):
        print("  --- Final Holdout (P5, One-Shot Frozen, No Tuning) ---")
        for arm_key in ("A_baseline", "B_new_factor", "C_composite", "V_variant", "P_placebo"):
            arm = summary["holdout_final_eval"]["arms"][arm_key]
            print(f"    {arm['label']}: RankIC={arm['rank_ic_mean']:.4f} | NetRet={arm['total_return']:.2%} | Sharpe={arm['sharpe']:.3f}")
    print(f"  Manual formula audit passed: {summary['audits']['manual_formula_check']['passed']}")
    print(f"  Causal check passed: {summary['audits']['causal_check']['passed']}")


if __name__ == "__main__":
    main()
