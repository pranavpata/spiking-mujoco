"""
Performance Analysis Tools

Visualization and analysis of training performance.
Includes reward curves, value predictions, and learning metrics.
"""

import numpy as np
import matplotlib.pyplot as plt
from typing import List, Optional, Dict, Tuple
from pathlib import Path


def plot_reward_curve(
    rewards: List[float],
    ax: Optional[plt.Axes] = None,
    title: str = "Episode Rewards",
    window: int = 20,
    show_raw: bool = True
) -> plt.Axes:
    """
    Plot episode rewards over training.

    Args:
        rewards: List of episode rewards
        ax: Matplotlib axes
        title: Plot title
        window: Smoothing window size
        show_raw: Whether to show raw rewards

    Returns:
        Matplotlib axes
    """
    if ax is None:
        fig, ax = plt.subplots(figsize=(12, 6))

    episodes = np.arange(len(rewards))

    if show_raw:
        ax.plot(episodes, rewards, alpha=0.3, color='blue', label='Raw')

    # Compute smoothed rewards
    if len(rewards) >= window:
        smoothed = np.convolve(
            rewards,
            np.ones(window) / window,
            mode='valid'
        )
        ax.plot(
            episodes[window - 1:],
            smoothed,
            color='blue',
            linewidth=2,
            label=f'Smoothed (window={window})'
        )

    ax.set_xlabel('Episode')
    ax.set_ylabel('Total Reward')
    ax.set_title(title)
    ax.legend()
    ax.grid(True, alpha=0.3)

    return ax


def plot_episode_lengths(
    lengths: List[int],
    ax: Optional[plt.Axes] = None,
    title: str = "Episode Lengths",
    window: int = 20
) -> plt.Axes:
    """
    Plot episode lengths over training.

    Args:
        lengths: List of episode lengths
        ax: Matplotlib axes
        title: Plot title
        window: Smoothing window size

    Returns:
        Matplotlib axes
    """
    if ax is None:
        fig, ax = plt.subplots(figsize=(12, 6))

    episodes = np.arange(len(lengths))
    ax.plot(episodes, lengths, alpha=0.3, color='green', label='Raw')

    if len(lengths) >= window:
        smoothed = np.convolve(
            lengths,
            np.ones(window) / window,
            mode='valid'
        )
        ax.plot(
            episodes[window - 1:],
            smoothed,
            color='green',
            linewidth=2,
            label=f'Smoothed (window={window})'
        )

    ax.set_xlabel('Episode')
    ax.set_ylabel('Episode Length')
    ax.set_title(title)
    ax.legend()
    ax.grid(True, alpha=0.3)

    return ax


def plot_value_vs_return(
    values: List[float],
    returns: List[float],
    ax: Optional[plt.Axes] = None,
    title: str = "Value Predictions vs Returns"
) -> plt.Axes:
    """
    Plot value predictions against actual returns (critic sanity check).

    Args:
        values: Predicted state values
        returns: Actual returns
        ax: Matplotlib axes
        title: Plot title

    Returns:
        Matplotlib axes
    """
    if ax is None:
        fig, ax = plt.subplots(figsize=(8, 8))

    values = np.array(values)
    returns = np.array(returns)

    ax.scatter(returns, values, alpha=0.5, s=10)

    # Add diagonal line (perfect prediction)
    min_val = min(values.min(), returns.min())
    max_val = max(values.max(), returns.max())
    ax.plot([min_val, max_val], [min_val, max_val], 'r--', label='Perfect prediction')

    # Compute correlation
    if len(values) > 1 and values.std() > 0 and returns.std() > 0:
        correlation = np.corrcoef(values, returns)[0, 1]
        ax.text(
            0.05, 0.95,
            f'Correlation: {correlation:.3f}',
            transform=ax.transAxes,
            fontsize=10,
            verticalalignment='top',
            bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5)
        )

    ax.set_xlabel('Actual Return')
    ax.set_ylabel('Predicted Value')
    ax.set_title(title)
    ax.legend()
    ax.grid(True, alpha=0.3)

    return ax


def plot_td_errors(
    td_errors: List[float],
    ax: Optional[plt.Axes] = None,
    title: str = "TD Errors Over Training",
    window: int = 100
) -> plt.Axes:
    """
    Plot TD errors over training.

    Args:
        td_errors: List of TD errors
        ax: Matplotlib axes
        title: Plot title
        window: Smoothing window

    Returns:
        Matplotlib axes
    """
    if ax is None:
        fig, ax = plt.subplots(figsize=(12, 6))

    steps = np.arange(len(td_errors))

    # Plot mean TD error per window
    if len(td_errors) >= window:
        mean_td = []
        for i in range(0, len(td_errors) - window, window):
            mean_td.append(np.mean(td_errors[i:i + window]))
        ax.plot(
            np.arange(len(mean_td)) * window,
            mean_td,
            color='purple',
            linewidth=2,
            label=f'Mean (window={window})'
        )

    ax.axhline(y=0, color='red', linestyle='--', alpha=0.3)
    ax.set_xlabel('Step')
    ax.set_ylabel('TD Error')
    ax.set_title(title)
    ax.legend()
    ax.grid(True, alpha=0.3)

    return ax


def plot_learning_metrics(
    td_errors: List[float],
    advantages: List[float],
    ax: Optional[plt.Axes] = None,
    title: str = "Learning Metrics",
    window: int = 100
) -> plt.Axes:
    """
    Plot TD errors and advantages together.

    Args:
        td_errors: Mean TD errors per episode
        advantages: Mean advantages per episode
        ax: Matplotlib axes
        title: Plot title
        window: Smoothing window

    Returns:
        Matplotlib axes
    """
    if ax is None:
        fig, ax = plt.subplots(figsize=(12, 6))

    episodes = np.arange(len(td_errors))

    ax.plot(episodes, td_errors, alpha=0.5, color='purple', label='TD Error')
    ax.plot(episodes, advantages, alpha=0.5, color='orange', label='Advantage')

    if len(td_errors) >= window:
        smoothed_td = np.convolve(td_errors, np.ones(window) / window, mode='valid')
        smoothed_adv = np.convolve(advantages, np.ones(window) / window, mode='valid')
        ax.plot(episodes[window - 1:], smoothed_td, color='purple', linewidth=2)
        ax.plot(episodes[window - 1:], smoothed_adv, color='orange', linewidth=2)

    ax.axhline(y=0, color='red', linestyle='--', alpha=0.3)
    ax.set_xlabel('Episode')
    ax.set_ylabel('Value')
    ax.set_title(title)
    ax.legend()
    ax.grid(True, alpha=0.3)

    return ax


def compute_performance_statistics(
    rewards: List[float],
    lengths: List[int],
    window: int = 100
) -> Dict[str, float]:
    """
    Compute summary statistics about training performance.

    Args:
        rewards: Episode rewards
        lengths: Episode lengths
        window: Window for recent performance

    Returns:
        Dictionary of statistics
    """
    rewards = np.array(rewards)
    lengths = np.array(lengths)

    stats = {
        'total_episodes': len(rewards),
        'mean_reward': float(rewards.mean()),
        'std_reward': float(rewards.std()),
        'max_reward': float(rewards.max()),
        'min_reward': float(rewards.min()),
        'mean_length': float(lengths.mean()),
        'max_length': int(lengths.max()),
    }

    # Recent performance
    if len(rewards) >= window:
        recent_rewards = rewards[-window:]
        stats['recent_mean_reward'] = float(recent_rewards.mean())
        stats['recent_std_reward'] = float(recent_rewards.std())
        stats['recent_max_reward'] = float(recent_rewards.max())

    # Improvement
    if len(rewards) >= 2 * window:
        early_rewards = rewards[:window]
        late_rewards = rewards[-window:]
        stats['improvement'] = float(late_rewards.mean() - early_rewards.mean())

    return stats


def create_training_summary_figure(
    training_stats: Dict,
    figsize: Tuple[int, int] = (14, 12)
) -> plt.Figure:
    """
    Create a comprehensive training summary figure.

    Args:
        training_stats: Dictionary from agent.get_training_stats()
        figsize: Figure size

    Returns:
        Matplotlib figure
    """
    fig = plt.figure(figsize=figsize)

    # Rewards
    ax1 = fig.add_subplot(2, 2, 1)
    if 'episode_rewards' in training_stats:
        plot_reward_curve(training_stats['episode_rewards'], ax=ax1)

    # Episode lengths
    ax2 = fig.add_subplot(2, 2, 2)
    if 'episode_lengths' in training_stats:
        plot_episode_lengths(training_stats['episode_lengths'], ax=ax2)

    # Learning metrics
    ax3 = fig.add_subplot(2, 2, 3)
    if 'mean_td_error' in training_stats and 'mean_advantage' in training_stats:
        plot_learning_metrics(
            training_stats['mean_td_error'],
            training_stats['mean_advantage'],
            ax=ax3
        )

    # Weight statistics
    ax4 = fig.add_subplot(2, 2, 4)
    if 'actor_weight_stats' in training_stats:
        episodes = np.arange(len(training_stats['actor_weight_stats']))
        means = [s['mean'] for s in training_stats['actor_weight_stats']]
        stds = [s['std'] for s in training_stats['actor_weight_stats']]
        ax4.plot(episodes, means, label='Actor mean weight')
        ax4.fill_between(
            episodes,
            np.array(means) - np.array(stds),
            np.array(means) + np.array(stds),
            alpha=0.3
        )
        ax4.set_xlabel('Episode')
        ax4.set_ylabel('Weight Value')
        ax4.set_title('Actor Weight Statistics')
        ax4.legend()
        ax4.grid(True, alpha=0.3)

    plt.tight_layout()
    return fig


def create_performance_report(
    training_stats: Dict,
    output_dir: Optional[str] = None
) -> Dict:
    """
    Create a comprehensive performance report.

    Args:
        training_stats: Dictionary from agent.get_training_stats()
        output_dir: Directory to save figures

    Returns:
        Report dictionary
    """
    if output_dir:
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)

    report = {'figures': []}

    # Compute statistics
    if 'episode_rewards' in training_stats and 'episode_lengths' in training_stats:
        report['statistics'] = compute_performance_statistics(
            training_stats['episode_rewards'],
            training_stats['episode_lengths']
        )

    if output_dir:
        # Training summary
        fig = create_training_summary_figure(training_stats)
        fig_path = output_path / 'training_summary.png'
        fig.savefig(fig_path, dpi=150)
        plt.close(fig)
        report['figures'].append(str(fig_path))

        # Detailed reward plot
        if 'episode_rewards' in training_stats:
            fig, ax = plt.subplots(figsize=(12, 6))
            plot_reward_curve(training_stats['episode_rewards'], ax=ax)
            fig_path = output_path / 'reward_curve.png'
            fig.savefig(fig_path, dpi=150)
            plt.close(fig)
            report['figures'].append(str(fig_path))

    return report
