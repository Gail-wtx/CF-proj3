"""Project 3 (Option 3): Orthogonal microstructure increments over P2 CogAlpha."""
from .factors import (
    P3_CANDIDATES,
    build_cogalpha_fixed16_baseline,
    compute_p3_candidate,
    export_long_factors,
    manual_formula_audit,
    preprocess_cross_section,
)
from .stats import (
    benjamini_hochberg,
    block_bootstrap_mean,
    newey_west_mean_test,
    whites_reality_check,
)
from .study import run_project3_study

__all__ = [
    "P3_CANDIDATES",
    "build_cogalpha_fixed16_baseline",
    "compute_p3_candidate",
    "export_long_factors",
    "manual_formula_audit",
    "preprocess_cross_section",
    "benjamini_hochberg",
    "block_bootstrap_mean",
    "newey_west_mean_test",
    "whites_reality_check",
    "run_project3_study",
]
