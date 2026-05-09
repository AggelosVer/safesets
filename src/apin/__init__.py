"""APIN-D-26-00857 revision experiments package.

Implements the framework described in the manuscript "Scalable Privacy-Preserving
Data Mining with Safe Sets and Linear Programming". Use the public API to run
trials, compute metrics, or invoke individual algorithm pieces.
"""

from apin.algorithms import (
    mine_frequent_itemsets,
    dependency_graph,
    compute_safe_set,
    restrict_to_safe_set,
    solve_lp,
    realize,
    frontier,
)
from apin.metrics import (
    support,
    graph_density,
    graph_modularity,
    metric_dim_red,
    metric_utility_lp,
    metric_privacy,
    metric_fidelity,
)
from apin.trial import run_one_trial
from apin.data import (
    generate_synthetic_db,
    download_dataset,
    load_fimi,
    SYNTHETIC_CONFIGS,
    DATASETS,
    DEFAULT_REAL,
    EXTENDED_REAL,
)
from apin.baselines import (
    baseline_random_transaction_deletion,
    baseline_random_perturbation,
    baseline_border_no_safe,
    evaluate_method_metrics,
)

__version__ = "0.1.0"

__all__ = [
    "mine_frequent_itemsets",
    "dependency_graph",
    "compute_safe_set",
    "restrict_to_safe_set",
    "solve_lp",
    "realize",
    "frontier",
    "support",
    "graph_density",
    "graph_modularity",
    "metric_dim_red",
    "metric_utility_lp",
    "metric_privacy",
    "metric_fidelity",
    "run_one_trial",
    "generate_synthetic_db",
    "download_dataset",
    "load_fimi",
    "SYNTHETIC_CONFIGS",
    "DATASETS",
    "DEFAULT_REAL",
    "EXTENDED_REAL",
    "baseline_random_transaction_deletion",
    "baseline_random_perturbation",
    "baseline_border_no_safe",
    "evaluate_method_metrics",
]
