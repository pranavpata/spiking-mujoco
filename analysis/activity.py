"""
Activity Analysis Tools

Visualization and analysis of spiking activity in the networks.
Includes spike rasters, firing rate plots, and population activity.
"""

import numpy as np
import matplotlib.pyplot as plt
from typing import List, Optional, Dict, Tuple, Any
from pathlib import Path


def plot_spike_raster(
    spikes: np.ndarray,
    ax: Optional[plt.Axes] = None,
    title: str = "Spike Raster",
    neuron_indices: Optional[np.ndarray] = None,
    time_range: Optional[Tuple[int, int]] = None,
    marker_size: float = 1.0,
    color: str = 'black'
) -> plt.Axes:
    """
    Plot a spike raster diagram.

    Args:
        spikes: Binary spike array (shape: n_timesteps, n_neurons)
        ax: Matplotlib axes (creates new if None)
        title: Plot title
        neuron_indices: Subset of neurons to plot
        time_range: (start, end) timesteps to plot
        marker_size: Size of spike markers
        color: Color of spike markers

    Returns:
        Matplotlib axes
    """
    if ax is None:
        fig, ax = plt.subplots(figsize=(12, 6))

    # Apply time range
    if time_range is not None:
        spikes = spikes[time_range[0]:time_range[1]]

    # Apply neuron selection
    if neuron_indices is not None:
        spikes = spikes[:, neuron_indices]

    # Find spike times and neuron indices
    spike_times, spike_neurons = np.where(spikes > 0)

    ax.scatter(spike_times, spike_neurons, s=marker_size, c=color, marker='|')
    ax.set_xlabel('Time (ms)')
    ax.set_ylabel('Neuron Index')
    ax.set_title(title)
    ax.set_xlim(0, len(spikes))
    ax.set_ylim(-0.5, spikes.shape[1] - 0.5)

    return ax


def plot_firing_rates(
    spikes: np.ndarray,
    window_size: int = 50,
    ax: Optional[plt.Axes] = None,
    title: str = "Population Firing Rate",
    label: Optional[str] = None
) -> plt.Axes:
    """
    Plot population firing rate over time.

    Args:
        spikes: Binary spike array (shape: n_timesteps, n_neurons)
        window_size: Sliding window size for rate calculation
        ax: Matplotlib axes
        title: Plot title
        label: Line label for legend

    Returns:
        Matplotlib axes
    """
    if ax is None:
        fig, ax = plt.subplots(figsize=(12, 4))

    # Compute mean spike count per neuron over sliding window
    n_timesteps = len(spikes)
    rates = np.zeros(n_timesteps)

    for t in range(n_timesteps):
        start = max(0, t - window_size // 2)
        end = min(n_timesteps, t + window_size // 2)
        rates[t] = spikes[start:end].sum() / (end - start) / spikes.shape[1]

    # Convert to Hz (assuming 1ms timesteps)
    rates_hz = rates * 1000

    ax.plot(rates_hz, label=label)
    ax.set_xlabel('Time (ms)')
    ax.set_ylabel('Firing Rate (Hz)')
    ax.set_title(title)

    if label is not None:
        ax.legend()

    return ax


def plot_layer_activity(
    layer_spikes: List[np.ndarray],
    layer_names: Optional[List[str]] = None,
    figsize: Tuple[int, int] = (14, 10)
) -> plt.Figure:
    """
    Plot spike rasters for multiple layers.

    Args:
        layer_spikes: List of spike arrays for each layer
        layer_names: Names for each layer
        figsize: Figure size

    Returns:
        Matplotlib figure
    """
    n_layers = len(layer_spikes)

    if layer_names is None:
        layer_names = [f'Layer {i}' for i in range(n_layers)]

    fig, axes = plt.subplots(n_layers, 1, figsize=figsize, sharex=True)
    if n_layers == 1:
        axes = [axes]

    for i, (spikes, name) in enumerate(zip(layer_spikes, layer_names)):
        plot_spike_raster(spikes, ax=axes[i], title=name)

    plt.tight_layout()
    return fig


def compute_spike_statistics(spikes: np.ndarray) -> Dict[str, float]:
    """
    Compute statistics about spiking activity.

    Args:
        spikes: Binary spike array (shape: n_timesteps, n_neurons)

    Returns:
        Dictionary of statistics
    """
    n_timesteps, n_neurons = spikes.shape

    # Total and mean spike counts
    total_spikes = spikes.sum()
    mean_rate = total_spikes / n_timesteps / n_neurons * 1000  # Hz

    # Per-neuron statistics
    neuron_counts = spikes.sum(axis=0)
    active_neurons = (neuron_counts > 0).sum()
    silent_neurons = n_neurons - active_neurons

    # Coefficient of variation of spike counts
    cv = neuron_counts.std() / (neuron_counts.mean() + 1e-10)

    # Inter-spike intervals (for active neurons)
    isis = []
    for n in range(n_neurons):
        spike_times = np.where(spikes[:, n] > 0)[0]
        if len(spike_times) > 1:
            isis.extend(np.diff(spike_times))

    mean_isi = np.mean(isis) if isis else float('inf')
    cv_isi = np.std(isis) / (np.mean(isis) + 1e-10) if isis else 0

    return {
        'total_spikes': int(total_spikes),
        'mean_firing_rate_hz': float(mean_rate),
        'active_neurons': int(active_neurons),
        'silent_neurons': int(silent_neurons),
        'fraction_active': float(active_neurons / n_neurons),
        'spike_count_cv': float(cv),
        'mean_isi_ms': float(mean_isi),
        'isi_cv': float(cv_isi)
    }


def plot_activity_over_training(
    firing_rates: List[float],
    episode_rewards: Optional[List[float]] = None,
    window: int = 10,
    figsize: Tuple[int, int] = (12, 6)
) -> plt.Figure:
    """
    Plot firing rates and rewards over training.

    Args:
        firing_rates: Mean firing rate per episode
        episode_rewards: Rewards per episode
        window: Smoothing window
        figsize: Figure size

    Returns:
        Matplotlib figure
    """
    fig, axes = plt.subplots(2 if episode_rewards else 1, 1, figsize=figsize)

    if episode_rewards is None:
        axes = [axes]

    # Smooth firing rates
    smoothed_rates = np.convolve(
        firing_rates,
        np.ones(window) / window,
        mode='valid'
    )

    axes[0].plot(firing_rates, alpha=0.3, label='Raw')
    axes[0].plot(range(window - 1, len(firing_rates)), smoothed_rates, label='Smoothed')
    axes[0].set_xlabel('Episode')
    axes[0].set_ylabel('Mean Firing Rate (Hz)')
    axes[0].set_title('Firing Rate Over Training')
    axes[0].legend()

    if episode_rewards is not None:
        smoothed_rewards = np.convolve(
            episode_rewards,
            np.ones(window) / window,
            mode='valid'
        )
        axes[1].plot(episode_rewards, alpha=0.3, label='Raw')
        axes[1].plot(range(window - 1, len(episode_rewards)), smoothed_rewards, label='Smoothed')
        axes[1].set_xlabel('Episode')
        axes[1].set_ylabel('Episode Reward')
        axes[1].set_title('Reward Over Training')
        axes[1].legend()

    plt.tight_layout()
    return fig


def create_activity_report(
    spike_history: List[Dict[str, Any]],
    output_dir: Optional[str] = None
) -> Dict[str, Any]:
    """
    Create a comprehensive activity report.

    Args:
        spike_history: List of spike data from recording
        output_dir: Directory to save figures

    Returns:
        Report dictionary with statistics and figure paths
    """
    if output_dir:
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)

    report = {'statistics': {}, 'figures': []}

    # Aggregate spikes
    if spike_history:
        # Input spikes
        input_spikes = np.array([h['input'] for h in spike_history])
        report['statistics']['input'] = compute_spike_statistics(input_spikes)

        # Hidden layer spikes
        if 'hidden' in spike_history[0] and spike_history[0]['hidden']:
            for i, _ in enumerate(spike_history[0]['hidden']):
                hidden_spikes = np.array([h['hidden'][i] for h in spike_history])
                report['statistics'][f'hidden_{i}'] = compute_spike_statistics(hidden_spikes)

        # Create figures if output directory specified
        if output_dir:
            # Input raster
            fig, ax = plt.subplots(figsize=(12, 6))
            plot_spike_raster(input_spikes, ax=ax, title='Input Layer Spikes')
            fig_path = output_path / 'input_raster.png'
            fig.savefig(fig_path, dpi=150)
            plt.close(fig)
            report['figures'].append(str(fig_path))

            # Hidden layer rasters
            if 'hidden' in spike_history[0] and spike_history[0]['hidden']:
                hidden_arrays = [
                    np.array([h['hidden'][i] for h in spike_history])
                    for i in range(len(spike_history[0]['hidden']))
                ]
                fig = plot_layer_activity(
                    hidden_arrays,
                    layer_names=[f'Hidden {i}' for i in range(len(hidden_arrays))]
                )
                fig_path = output_path / 'hidden_rasters.png'
                fig.savefig(fig_path, dpi=150)
                plt.close(fig)
                report['figures'].append(str(fig_path))

    return report
