"""
Weight Analysis Tools

Visualization and analysis of synaptic weights in the networks.
Includes weight distributions, changes over training, and connectivity patterns.
"""

import numpy as np
import matplotlib.pyplot as plt
from typing import List, Optional, Dict, Tuple
from pathlib import Path


def plot_weight_histogram(
    weights: np.ndarray,
    ax: Optional[plt.Axes] = None,
    title: str = "Weight Distribution",
    bins: int = 50,
    color: str = 'steelblue',
    log_scale: bool = False
) -> plt.Axes:
    """
    Plot histogram of weight values.

    Args:
        weights: Weight array (any shape, will be flattened)
        ax: Matplotlib axes
        title: Plot title
        bins: Number of histogram bins
        color: Bar color
        log_scale: Use log scale for y-axis

    Returns:
        Matplotlib axes
    """
    if ax is None:
        fig, ax = plt.subplots(figsize=(8, 5))

    flat_weights = weights.flatten()

    ax.hist(flat_weights, bins=bins, color=color, alpha=0.7, edgecolor='black')
    ax.axvline(x=0, color='red', linestyle='--', alpha=0.5)
    ax.set_xlabel('Weight Value')
    ax.set_ylabel('Count')
    ax.set_title(title)

    if log_scale:
        ax.set_yscale('log')

    # Add statistics text
    stats_text = f'Mean: {flat_weights.mean():.4f}\nStd: {flat_weights.std():.4f}'
    ax.text(
        0.95, 0.95, stats_text,
        transform=ax.transAxes,
        verticalalignment='top',
        horizontalalignment='right',
        fontsize=9,
        bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5)
    )

    return ax


def plot_weight_matrix(
    weights: np.ndarray,
    ax: Optional[plt.Axes] = None,
    title: str = "Weight Matrix",
    cmap: str = 'RdBu_r',
    vmin: Optional[float] = None,
    vmax: Optional[float] = None
) -> plt.Axes:
    """
    Plot weight matrix as heatmap.

    Args:
        weights: Weight matrix (shape: n_post, n_pre)
        ax: Matplotlib axes
        title: Plot title
        cmap: Colormap
        vmin, vmax: Color scale limits

    Returns:
        Matplotlib axes
    """
    if ax is None:
        fig, ax = plt.subplots(figsize=(10, 8))

    # Symmetric color scale if not specified
    if vmin is None and vmax is None:
        max_abs = np.abs(weights).max()
        vmin, vmax = -max_abs, max_abs

    im = ax.imshow(weights, aspect='auto', cmap=cmap, vmin=vmin, vmax=vmax)
    plt.colorbar(im, ax=ax, label='Weight')

    ax.set_xlabel('Presynaptic Neuron')
    ax.set_ylabel('Postsynaptic Neuron')
    ax.set_title(title)

    return ax


def plot_weight_evolution(
    weight_history: List[np.ndarray],
    percentiles: List[int] = [5, 25, 50, 75, 95],
    ax: Optional[plt.Axes] = None,
    title: str = "Weight Evolution",
    episode_interval: int = 1
) -> plt.Axes:
    """
    Plot evolution of weight distribution over training.

    Args:
        weight_history: List of weight arrays over training
        percentiles: Percentiles to plot
        ax: Matplotlib axes
        title: Plot title
        episode_interval: Episodes between weight snapshots

    Returns:
        Matplotlib axes
    """
    if ax is None:
        fig, ax = plt.subplots(figsize=(12, 6))

    n_snapshots = len(weight_history)
    episodes = np.arange(n_snapshots) * episode_interval

    # Compute percentiles
    percentile_values = np.zeros((len(percentiles), n_snapshots))
    for i, weights in enumerate(weight_history):
        flat = weights.flatten()
        for j, p in enumerate(percentiles):
            percentile_values[j, i] = np.percentile(flat, p)

    # Plot
    colors = plt.cm.viridis(np.linspace(0, 1, len(percentiles)))
    for j, (p, color) in enumerate(zip(percentiles, colors)):
        ax.plot(episodes, percentile_values[j], label=f'{p}th percentile', color=color)

    ax.fill_between(
        episodes,
        percentile_values[0],
        percentile_values[-1],
        alpha=0.2
    )

    ax.axhline(y=0, color='red', linestyle='--', alpha=0.3)
    ax.set_xlabel('Episode')
    ax.set_ylabel('Weight Value')
    ax.set_title(title)
    ax.legend(loc='upper right')

    return ax


def plot_weight_change_histogram(
    weights_before: np.ndarray,
    weights_after: np.ndarray,
    ax: Optional[plt.Axes] = None,
    title: str = "Weight Changes",
    bins: int = 50
) -> plt.Axes:
    """
    Plot histogram of weight changes.

    Args:
        weights_before: Weights before update
        weights_after: Weights after update
        ax: Matplotlib axes
        title: Plot title
        bins: Number of bins

    Returns:
        Matplotlib axes
    """
    if ax is None:
        fig, ax = plt.subplots(figsize=(8, 5))

    changes = (weights_after - weights_before).flatten()

    ax.hist(changes, bins=bins, color='green', alpha=0.7, edgecolor='black')
    ax.axvline(x=0, color='red', linestyle='--', alpha=0.5)
    ax.set_xlabel('Weight Change')
    ax.set_ylabel('Count')
    ax.set_title(title)

    # Statistics
    stats_text = f'Mean: {changes.mean():.6f}\nStd: {changes.std():.6f}\nMax |Δw|: {np.abs(changes).max():.6f}'
    ax.text(
        0.95, 0.95, stats_text,
        transform=ax.transAxes,
        verticalalignment='top',
        horizontalalignment='right',
        fontsize=9,
        bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5)
    )

    return ax


def compute_weight_statistics(weights: np.ndarray) -> Dict[str, float]:
    """
    Compute statistics about weight matrix.

    Args:
        weights: Weight array

    Returns:
        Dictionary of statistics
    """
    flat = weights.flatten()

    return {
        'mean': float(np.mean(flat)),
        'std': float(np.std(flat)),
        'min': float(np.min(flat)),
        'max': float(np.max(flat)),
        'abs_mean': float(np.mean(np.abs(flat))),
        'sparsity': float((np.abs(flat) < 0.01).mean()),  # Fraction near zero
        'positive_fraction': float((flat > 0).mean()),
        'negative_fraction': float((flat < 0).mean()),
    }


def plot_layer_weights(
    layer_weights: List[np.ndarray],
    layer_names: Optional[List[str]] = None,
    figsize: Tuple[int, int] = (14, 10)
) -> plt.Figure:
    """
    Plot weight histograms for multiple layers.

    Args:
        layer_weights: List of weight arrays for each layer
        layer_names: Names for each layer
        figsize: Figure size

    Returns:
        Matplotlib figure
    """
    n_layers = len(layer_weights)

    if layer_names is None:
        layer_names = [f'Layer {i}' for i in range(n_layers)]

    # Create subplot grid
    n_cols = min(3, n_layers)
    n_rows = (n_layers + n_cols - 1) // n_cols

    fig, axes = plt.subplots(n_rows, n_cols, figsize=figsize)
    if n_layers == 1:
        axes = np.array([[axes]])
    elif n_rows == 1:
        axes = axes.reshape(1, -1)

    for i, (weights, name) in enumerate(zip(layer_weights, layer_names)):
        row, col = i // n_cols, i % n_cols
        plot_weight_histogram(weights, ax=axes[row, col], title=name)

    # Hide unused axes
    for i in range(n_layers, n_rows * n_cols):
        row, col = i // n_cols, i % n_cols
        axes[row, col].set_visible(False)

    plt.tight_layout()
    return fig


def plot_weight_stats_over_training(
    weight_stats_history: List[Dict[str, float]],
    metrics: List[str] = ['mean', 'std', 'abs_mean'],
    figsize: Tuple[int, int] = (12, 6)
) -> plt.Figure:
    """
    Plot weight statistics over training episodes.

    Args:
        weight_stats_history: List of weight stats dicts
        metrics: Which metrics to plot
        figsize: Figure size

    Returns:
        Matplotlib figure
    """
    fig, ax = plt.subplots(figsize=figsize)

    episodes = np.arange(len(weight_stats_history))

    for metric in metrics:
        values = [stats[metric] for stats in weight_stats_history]
        ax.plot(episodes, values, label=metric)

    ax.set_xlabel('Episode')
    ax.set_ylabel('Value')
    ax.set_title('Weight Statistics Over Training')
    ax.legend()
    ax.grid(True, alpha=0.3)

    return fig


def create_weight_report(
    actor_weights: List[np.ndarray],
    critic_weights: List[np.ndarray],
    actor_history: Optional[List[List[np.ndarray]]] = None,
    critic_history: Optional[List[List[np.ndarray]]] = None,
    output_dir: Optional[str] = None
) -> Dict:
    """
    Create a comprehensive weight analysis report.

    Args:
        actor_weights: Current actor weights
        critic_weights: Current critic weights
        actor_history: History of actor weights over training
        critic_history: History of critic weights over training
        output_dir: Directory to save figures

    Returns:
        Report dictionary
    """
    if output_dir:
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)

    report = {
        'actor_stats': [compute_weight_statistics(w) for w in actor_weights],
        'critic_stats': [compute_weight_statistics(w) for w in critic_weights],
        'figures': []
    }

    if output_dir:
        # Current weight distributions
        fig = plot_layer_weights(
            actor_weights,
            [f'Actor Layer {i}' for i in range(len(actor_weights))]
        )
        fig_path = output_path / 'actor_weights.png'
        fig.savefig(fig_path, dpi=150)
        plt.close(fig)
        report['figures'].append(str(fig_path))

        fig = plot_layer_weights(
            critic_weights,
            [f'Critic Layer {i}' for i in range(len(critic_weights))]
        )
        fig_path = output_path / 'critic_weights.png'
        fig.savefig(fig_path, dpi=150)
        plt.close(fig)
        report['figures'].append(str(fig_path))

        # Weight evolution if history provided
        if actor_history and len(actor_history) > 1:
            fig, ax = plt.subplots(figsize=(12, 6))
            # Flatten all weights at each timestep
            flattened_history = [
                np.concatenate([w.flatten() for w in weights])
                for weights in actor_history
            ]
            plot_weight_evolution(flattened_history, ax=ax, title='Actor Weight Evolution')
            fig_path = output_path / 'actor_weight_evolution.png'
            fig.savefig(fig_path, dpi=150)
            plt.close(fig)
            report['figures'].append(str(fig_path))

    return report
