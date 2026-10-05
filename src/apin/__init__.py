"""APIN-D-26-00857 experiments package (v1.1, second revision round).

Implements the framework of "Scalable Privacy-Preserving Data Mining with Safe
Sets and Linear Programming".
"""
from apin.algorithms import (
    item_bitsets, mine_frequent_itemsets, dependency_graph, compute_safe_set,
    restrict_to_safe_set, solve_lp, realize, frontier,
)
from apin.metrics import (
    SupportIndex, support, graph_density, graph_modularity, metric_dim_red,
    metric_utility_lp, metric_utility_realized, metric_privacy, metric_fidelity,
    metric_side_effects,
)
from apin.trial import run_one_trial, sample_sensitive, default_eps
from apin.data import (
    generate_synthetic_db, download_dataset, load_fimi, load_dataset,
    SYNTHETIC_CONFIGS, DATASETS, DEFAULT_REAL, EXTENDED_REAL,
)
from apin.baselines import (
    baseline_random_transaction_deletion, baseline_random_perturbation,
    baseline_greedy_border, baseline_lp_no_safe_set, baseline_border_no_safe,
    evaluate_method_metrics,
)
from apin.inference import ndi_bounds, attack_one

__version__ = "1.1.0"
