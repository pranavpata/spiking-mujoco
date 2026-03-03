"""
Analysis and visualization tools for Spiking RL.

Provides modular analysis for:
- Learning dynamics (rewards, TD error, weight drift)
- Population activity (spike rasters, firing rates, sparsity)
- Weight analysis (distributions, matrices, evolution)
- Tuning curves (neural selectivity to state features)
- Policy analysis (state-action correlations)
- Full report generation (combines all analyses)
"""

from .activity import (
    plot_spike_raster,
    plot_firing_rates,
    plot_layer_activity,
    compute_spike_statistics,
    create_activity_report
)
from .weights import (
    plot_weight_histogram,
    plot_weight_matrix,
    plot_weight_evolution,
    compute_weight_statistics,
    create_weight_report
)
from .performance import (
    plot_reward_curve,
    plot_episode_lengths,
    plot_value_vs_return,
    compute_performance_statistics,
    create_training_summary_figure,
    create_performance_report
)
from .tuning import (
    compute_tuning_responses,
    compute_selectivity,
    plot_tuning_curves,
    plot_selectivity_heatmap,
    compute_tuning_statistics,
    create_tuning_report,
)
from .policy import (
    collect_policy_data,
    compute_state_action_correlation,
    plot_action_distribution,
    plot_state_action_correlation,
    plot_action_in_state_space,
    plot_policy_analysis,
    compute_policy_statistics,
    create_policy_report,
)
from .report import (
    plot_learning_curves,
    plot_population_activity,
    plot_weight_analysis,
    generate_full_report,
    print_summary,
)
from .video import (
    record_agent_video,
    record_comparison_videos,
)

__all__ = [
    # Activity
    'plot_spike_raster',
    'plot_firing_rates',
    'plot_layer_activity',
    'compute_spike_statistics',
    'create_activity_report',
    # Weights
    'plot_weight_histogram',
    'plot_weight_matrix',
    'plot_weight_evolution',
    'compute_weight_statistics',
    'create_weight_report',
    # Performance
    'plot_reward_curve',
    'plot_episode_lengths',
    'plot_value_vs_return',
    'compute_performance_statistics',
    'create_training_summary_figure',
    'create_performance_report',
    # Tuning
    'compute_tuning_responses',
    'compute_selectivity',
    'plot_tuning_curves',
    'plot_selectivity_heatmap',
    'compute_tuning_statistics',
    'create_tuning_report',
    # Policy
    'collect_policy_data',
    'compute_state_action_correlation',
    'plot_action_distribution',
    'plot_state_action_correlation',
    'plot_action_in_state_space',
    'plot_policy_analysis',
    'compute_policy_statistics',
    'create_policy_report',
    # Report
    'plot_learning_curves',
    'plot_population_activity',
    'plot_weight_analysis',
    'generate_full_report',
    'print_summary',
    # Video
    'record_agent_video',
    'record_comparison_videos',
]
