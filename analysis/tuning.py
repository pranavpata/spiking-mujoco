"""
Tuning Curve Analysis Tools

Analyze what state features neurons are tuned to.
Generates tuning curves, selectivity indices, and population preferences.
"""

import numpy as np
import matplotlib.pyplot as plt
from typing import Dict, List, Optional, Tuple, Any
from pathlib import Path


def compute_tuning_responses(
    agent: Any,
    state_dim: int,
    n_neurons: int,
    state_ranges: List[Tuple[float, float]],
    n_samples: int = 100,
) -> Dict[int, Tuple[np.ndarray, np.ndarray]]:
    """
    Compute neuron responses across state dimensions.

    Args:
        agent: Trained agent with actor network
        state_dim: Number of state dimensions
        n_neurons: Number of neurons in the pool
        state_ranges: List of (min, max) for each state dimension
        n_samples: Number of samples per dimension

    Returns:
        Dictionary mapping dimension -> (values, responses)
    """
    baseline_state = np.zeros(state_dim)
    dim_responses = {}

    for dim in range(state_dim):
        min_val, max_val = state_ranges[dim]
        values = np.linspace(min_val, max_val, n_samples)
        responses = np.zeros((n_samples, n_neurons))

        for i, val in enumerate(values):
            state = baseline_state.copy()
            state[dim] = val

            agent.actor.reset()
            spikes = agent.encode_state(state)
            _, _, actor_info = agent.actor.select_action(spikes, add_noise=False)

            total_spikes = np.zeros(n_neurons)
            for info in actor_info:
                if isinstance(info, dict) and 'pool_spikes' in info:
                    total_spikes += info['pool_spikes']

            responses[i] = total_spikes

        dim_responses[dim] = (values, responses)

    return dim_responses


def compute_selectivity(
    dim_responses: Dict[int, Tuple[np.ndarray, np.ndarray]],
    n_neurons: int,
    state_dim: int,
) -> np.ndarray:
    """
    Compute selectivity index for each neuron to each state dimension.

    Selectivity = max_response - min_response across the dimension.

    Args:
        dim_responses: Dictionary from compute_tuning_responses
        n_neurons: Number of neurons
        state_dim: Number of state dimensions

    Returns:
        Selectivity matrix (n_neurons, state_dim)
    """
    selectivity = np.zeros((n_neurons, state_dim))

    for dim in range(state_dim):
        _, responses = dim_responses[dim]
        response_range = responses.max(axis=0) - responses.min(axis=0)
        selectivity[:, dim] = response_range

    return selectivity


def plot_tuning_curves(
    dim_responses: Dict[int, Tuple[np.ndarray, np.ndarray]],
    state_names: List[str],
    n_top_neurons: int = 5,
    figsize: Tuple[int, int] = (20, 8),
) -> plt.Figure:
    """
    Plot tuning curves for top neurons in each dimension.

    Args:
        dim_responses: Dictionary from compute_tuning_responses
        state_names: Names for each state dimension
        n_top_neurons: Number of top selective neurons to plot per dim
        figsize: Figure size

    Returns:
        Matplotlib figure
    """
    state_dim = len(dim_responses)
    n_cols = 5
    n_rows = (state_dim + n_cols - 1) // n_cols

    fig, axes = plt.subplots(n_rows, n_cols, figsize=figsize)
    axes = axes.flatten() if state_dim > 1 else [axes]

    fig.suptitle('Neuron Tuning Curves Across State Dimensions', fontsize=14, fontweight='bold')

    for dim in range(state_dim):
        values, responses = dim_responses[dim]
        ax = axes[dim]

        # Find most selective neurons
        response_range = responses.max(axis=0) - responses.min(axis=0)
        top_neurons = np.argsort(response_range)[-n_top_neurons:]

        for n in top_neurons:
            ax.plot(values, responses[:, n], alpha=0.7, linewidth=1.5)

        ax.set_xlabel(state_names[dim] if dim < len(state_names) else f'Dim {dim}')
        ax.set_ylabel('Spike Count')
        ax.set_title(f'{state_names[dim][:15] if dim < len(state_names) else f"Dim {dim}"}')
        ax.grid(True, alpha=0.3)

    # Hide unused axes
    for i in range(state_dim, len(axes)):
        axes[i].set_visible(False)

    plt.tight_layout()
    return fig


def plot_selectivity_heatmap(
    selectivity: np.ndarray,
    state_names: List[str],
    n_top_neurons: int = 50,
    figsize: Tuple[int, int] = (14, 6),
) -> plt.Figure:
    """
    Plot selectivity heatmap and preferred dimension distribution.

    Args:
        selectivity: Selectivity matrix (n_neurons, state_dim)
        state_names: Names for each state dimension
        n_top_neurons: Number of top neurons to show in heatmap
        figsize: Figure size

    Returns:
        Matplotlib figure
    """
    state_dim = selectivity.shape[1]

    fig, axes = plt.subplots(1, 2, figsize=figsize)
    fig.suptitle('Neural Selectivity Analysis', fontsize=14, fontweight='bold')

    # 1. Selectivity heatmap (sorted by max selectivity)
    ax = axes[0]
    max_selectivity = selectivity.max(axis=1)
    sorted_idx = np.argsort(max_selectivity)[::-1]

    im = ax.imshow(selectivity[sorted_idx[:n_top_neurons]], aspect='auto', cmap='viridis')
    ax.set_xlabel('State Dimension')
    ax.set_ylabel('Neuron (sorted by selectivity)')
    ax.set_xticks(range(state_dim))
    ax.set_xticklabels([s[:8] if i < len(state_names) else f'D{i}'
                        for i, s in enumerate(state_names)], rotation=45, ha='right')
    ax.set_title(f'Top {n_top_neurons} Neurons: Selectivity')
    plt.colorbar(im, ax=ax, label='Response Range')

    # 2. Preferred dimension distribution
    ax = axes[1]
    preferred_dim = selectivity.argmax(axis=1)
    counts = [np.sum(preferred_dim == d) for d in range(state_dim)]

    ax.bar(range(state_dim), counts, color='steelblue', edgecolor='black')
    ax.set_xticks(range(state_dim))
    ax.set_xticklabels([s[:8] if i < len(state_names) else f'D{i}'
                        for i, s in enumerate(state_names)], rotation=45, ha='right')
    ax.set_xlabel('State Dimension')
    ax.set_ylabel('Number of Neurons')
    ax.set_title('Preferred State Dimension Distribution')

    plt.tight_layout()
    return fig


def compute_tuning_statistics(
    selectivity: np.ndarray,
    state_names: List[str],
) -> Dict[str, Any]:
    """
    Compute statistics about neural tuning.

    Args:
        selectivity: Selectivity matrix (n_neurons, state_dim)
        state_names: Names for each state dimension

    Returns:
        Dictionary of tuning statistics
    """
    preferred_dim = selectivity.argmax(axis=1)
    state_dim = selectivity.shape[1]

    stats = {
        'n_neurons': selectivity.shape[0],
        'state_dim': state_dim,
        'per_dimension': {},
    }

    for dim in range(state_dim):
        name = state_names[dim] if dim < len(state_names) else f'Dim {dim}'
        n_preferred = int(np.sum(preferred_dim == dim))
        mean_selectivity = float(np.mean(selectivity[:, dim]))

        stats['per_dimension'][name] = {
            'n_preferred': n_preferred,
            'mean_selectivity': mean_selectivity,
            'max_selectivity': float(np.max(selectivity[:, dim])),
        }

    return stats


def create_tuning_report(
    agent: Any,
    output_dir: Path,
    state_names: Optional[List[str]] = None,
    state_ranges: Optional[List[Tuple[float, float]]] = None,
    n_samples: int = 100,
) -> Dict[str, Any]:
    """
    Create comprehensive tuning curve analysis report.

    Args:
        agent: Trained agent
        output_dir: Directory to save figures
        state_names: Names for state dimensions
        state_ranges: Ranges for state dimensions
        n_samples: Number of samples per dimension

    Returns:
        Report dictionary with statistics and figure paths
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    state_dim = agent.config.state_dim
    n_neurons = agent.config.n_neurons

    # Default Reacher-v5 state names and ranges
    if state_names is None:
        state_names = [
            'cos(theta1)', 'cos(theta2)', 'sin(theta1)', 'sin(theta2)',
            'target_x', 'target_y', 'theta1_dot', 'theta2_dot',
            'delta_x', 'delta_y'
        ]

    if state_ranges is None:
        state_ranges = [
            (-1.0, 1.0), (-1.0, 1.0), (-1.0, 1.0), (-1.0, 1.0),
            (-0.25, 0.25), (-0.25, 0.25), (-10.0, 10.0), (-10.0, 10.0),
            (-0.4, 0.4), (-0.4, 0.4)
        ]

    report = {'figures': [], 'statistics': {}}

    # Compute tuning responses
    dim_responses = compute_tuning_responses(
        agent, state_dim, n_neurons, state_ranges, n_samples
    )

    # Compute selectivity
    selectivity = compute_selectivity(dim_responses, n_neurons, state_dim)

    # Generate tuning curves figure
    fig = plot_tuning_curves(dim_responses, state_names)
    fig_path = output_dir / 'tuning_curves.png'
    fig.savefig(fig_path, dpi=150, bbox_inches='tight')
    plt.close(fig)
    report['figures'].append(str(fig_path))

    # Generate selectivity figure
    fig = plot_selectivity_heatmap(selectivity, state_names)
    fig_path = output_dir / 'selectivity_analysis.png'
    fig.savefig(fig_path, dpi=150, bbox_inches='tight')
    plt.close(fig)
    report['figures'].append(str(fig_path))

    # Compute statistics
    report['statistics'] = compute_tuning_statistics(selectivity, state_names)

    return report
