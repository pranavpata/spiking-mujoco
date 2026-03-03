"""
Policy Analysis Tools

Analyze the learned policy mapping states to actions.
Includes action distributions, state-action correlations, and policy visualizations.
"""

import numpy as np
import matplotlib.pyplot as plt
from typing import Dict, List, Optional, Tuple, Any
from pathlib import Path


def collect_policy_data(
    agent: Any,
    env: Any,
    n_episodes: int = 20,
    add_noise: bool = False,
) -> Dict[str, np.ndarray]:
    """
    Collect state-action data from the policy.

    Args:
        agent: Trained agent
        env: Environment
        n_episodes: Number of episodes to collect
        add_noise: Whether to add exploration noise

    Returns:
        Dictionary with states, actions, rewards arrays
    """
    states = []
    actions = []
    rewards = []

    for _ in range(n_episodes):
        state, _ = env.reset()
        agent.reset_episode()
        done = False

        while not done:
            action, _ = agent.select_action(state, add_noise=add_noise)
            states.append(state.copy())
            actions.append(action.copy())

            next_state, reward, terminated, truncated, _ = env.step(action)
            rewards.append(reward)
            state = next_state
            done = terminated or truncated

    return {
        'states': np.array(states),
        'actions': np.array(actions),
        'rewards': np.array(rewards),
    }


def compute_state_action_correlation(
    states: np.ndarray,
    actions: np.ndarray,
) -> np.ndarray:
    """
    Compute correlation between state dimensions and actions.

    Args:
        states: State array (n_samples, state_dim)
        actions: Action array (n_samples, n_actions)

    Returns:
        Correlation matrix (state_dim, n_actions)
    """
    state_dim = states.shape[1]
    n_actions = actions.shape[1]

    correlations = np.zeros((state_dim, n_actions))

    for i in range(state_dim):
        for j in range(n_actions):
            if states[:, i].std() > 1e-8 and actions[:, j].std() > 1e-8:
                correlations[i, j] = np.corrcoef(states[:, i], actions[:, j])[0, 1]

    return correlations


def plot_action_distribution(
    actions: np.ndarray,
    action_names: Optional[List[str]] = None,
    ax: Optional[plt.Axes] = None,
    title: str = "Action Distribution",
) -> plt.Axes:
    """
    Plot histogram of action values.

    Args:
        actions: Action array (n_samples, n_actions)
        action_names: Names for each action
        ax: Matplotlib axes
        title: Plot title

    Returns:
        Matplotlib axes
    """
    if ax is None:
        fig, ax = plt.subplots(figsize=(10, 6))

    n_actions = actions.shape[1]
    colors = plt.cm.tab10(np.linspace(0, 1, n_actions))

    for a in range(n_actions):
        name = action_names[a] if action_names and a < len(action_names) else f'Action {a}'
        ax.hist(actions[:, a], bins=30, alpha=0.6, label=name, color=colors[a])

    ax.set_xlabel('Action Value')
    ax.set_ylabel('Frequency')
    ax.set_title(title)
    ax.legend()

    return ax


def plot_state_action_correlation(
    correlations: np.ndarray,
    state_names: List[str],
    action_names: Optional[List[str]] = None,
    ax: Optional[plt.Axes] = None,
    title: str = "State-Action Correlation",
) -> plt.Axes:
    """
    Plot correlation heatmap between states and actions.

    Args:
        correlations: Correlation matrix (state_dim, n_actions)
        state_names: Names for state dimensions
        action_names: Names for actions
        ax: Matplotlib axes
        title: Plot title

    Returns:
        Matplotlib axes
    """
    if ax is None:
        fig, ax = plt.subplots(figsize=(8, 10))

    n_actions = correlations.shape[1]

    if action_names is None:
        action_names = [f'Action {a}' for a in range(n_actions)]

    im = ax.imshow(correlations, cmap='RdBu_r', vmin=-1, vmax=1, aspect='auto')
    ax.set_yticks(range(len(state_names)))
    ax.set_yticklabels(state_names)
    ax.set_xticks(range(n_actions))
    ax.set_xticklabels(action_names)
    ax.set_title(title)
    plt.colorbar(im, ax=ax, label='Correlation')

    return ax


def plot_action_in_state_space(
    states: np.ndarray,
    actions: np.ndarray,
    state_dims: Tuple[int, int] = (8, 9),
    state_names: Optional[Tuple[str, str]] = None,
    ax: Optional[plt.Axes] = None,
    title: str = "Action in State Space",
) -> plt.Axes:
    """
    Plot action magnitude in 2D state space.

    Args:
        states: State array (n_samples, state_dim)
        actions: Action array (n_samples, n_actions)
        state_dims: Which state dimensions to use for x,y
        state_names: Names for the state dimensions
        ax: Matplotlib axes
        title: Plot title

    Returns:
        Matplotlib axes
    """
    if ax is None:
        fig, ax = plt.subplots(figsize=(10, 8))

    action_mag = np.sqrt((actions ** 2).sum(axis=1))

    scatter = ax.scatter(
        states[:, state_dims[0]],
        states[:, state_dims[1]],
        c=action_mag,
        cmap='viridis',
        alpha=0.5,
        s=10
    )

    xlabel = state_names[0] if state_names else f'State dim {state_dims[0]}'
    ylabel = state_names[1] if state_names else f'State dim {state_dims[1]}'

    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.axhline(0, color='gray', linestyle='--', alpha=0.5)
    ax.axvline(0, color='gray', linestyle='--', alpha=0.5)
    plt.colorbar(scatter, ax=ax, label='|Action|')

    return ax


def plot_policy_analysis(
    states: np.ndarray,
    actions: np.ndarray,
    rewards: np.ndarray,
    state_names: List[str],
    action_names: Optional[List[str]] = None,
    figsize: Tuple[int, int] = (15, 10),
) -> plt.Figure:
    """
    Create comprehensive policy analysis figure.

    Args:
        states: State array
        actions: Action array
        rewards: Reward array
        state_names: Names for state dimensions
        action_names: Names for actions
        figsize: Figure size

    Returns:
        Matplotlib figure
    """
    fig, axes = plt.subplots(2, 3, figsize=figsize)
    fig.suptitle('Learned Policy Analysis', fontsize=14, fontweight='bold')

    # 1. Action distribution
    plot_action_distribution(actions, action_names, ax=axes[0, 0])

    # 2-3. Action vs distance to target (assuming Reacher)
    if states.shape[1] >= 10:
        dist_to_target = np.sqrt(states[:, 8]**2 + states[:, 9]**2)

        for a in range(min(2, actions.shape[1])):
            ax = axes[0, 1 + a]
            scatter = ax.scatter(dist_to_target, actions[:, a],
                                 c=rewards, cmap='RdYlGn', alpha=0.5, s=10)
            ax.set_xlabel('Distance to Target')
            ax.set_ylabel(f'Action {a}')
            ax.set_title(f'Action {a} vs Target Distance')
            plt.colorbar(scatter, ax=ax, label='Reward')

    # 4. State-Action correlation
    correlations = compute_state_action_correlation(states, actions)
    plot_state_action_correlation(correlations, state_names, action_names, ax=axes[1, 0])

    # 5. Actions in target space
    if states.shape[1] >= 10:
        plot_action_in_state_space(
            states, actions,
            state_dims=(8, 9),
            state_names=('delta_x', 'delta_y'),
            ax=axes[1, 1],
            title='Action Magnitude in Target Space'
        )

    # 6. Reward vs action magnitude
    ax = axes[1, 2]
    action_mag = np.sqrt((actions ** 2).sum(axis=1))
    ax.scatter(action_mag, rewards, alpha=0.3, s=10)
    ax.set_xlabel('Action Magnitude')
    ax.set_ylabel('Reward')
    ax.set_title('Reward vs Action Magnitude')
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    return fig


def compute_policy_statistics(
    states: np.ndarray,
    actions: np.ndarray,
    rewards: np.ndarray,
    state_names: List[str],
) -> Dict[str, Any]:
    """
    Compute statistics about the learned policy.

    Args:
        states: State array
        actions: Action array
        rewards: Reward array
        state_names: Names for state dimensions

    Returns:
        Dictionary of policy statistics
    """
    correlations = compute_state_action_correlation(states, actions)

    stats = {
        'n_samples': len(states),
        'mean_reward': float(np.mean(rewards)),
        'action_stats': {},
        'top_correlations': [],
    }

    # Per-action statistics
    for a in range(actions.shape[1]):
        stats['action_stats'][f'action_{a}'] = {
            'mean': float(np.mean(actions[:, a])),
            'std': float(np.std(actions[:, a])),
            'min': float(np.min(actions[:, a])),
            'max': float(np.max(actions[:, a])),
        }

    # Top correlations
    for i in range(len(state_names)):
        for j in range(actions.shape[1]):
            if abs(correlations[i, j]) > 0.2:
                stats['top_correlations'].append({
                    'state': state_names[i] if i < len(state_names) else f'Dim {i}',
                    'action': j,
                    'correlation': float(correlations[i, j]),
                })

    # Sort by absolute correlation
    stats['top_correlations'].sort(key=lambda x: abs(x['correlation']), reverse=True)

    return stats


def create_policy_report(
    agent: Any,
    env: Any,
    output_dir: Path,
    state_names: Optional[List[str]] = None,
    action_names: Optional[List[str]] = None,
    n_episodes: int = 20,
) -> Dict[str, Any]:
    """
    Create comprehensive policy analysis report.

    Args:
        agent: Trained agent
        env: Environment
        output_dir: Directory to save figures
        state_names: Names for state dimensions
        action_names: Names for actions
        n_episodes: Number of episodes to collect

    Returns:
        Report dictionary with statistics and figure paths
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Default Reacher-v5 state names
    if state_names is None:
        state_names = [
            'cos(theta1)', 'cos(theta2)', 'sin(theta1)', 'sin(theta2)',
            'target_x', 'target_y', 'theta1_dot', 'theta2_dot',
            'delta_x', 'delta_y'
        ]

    if action_names is None:
        action_names = ['Torque 1', 'Torque 2']

    report = {'figures': [], 'statistics': {}}

    # Collect data
    data = collect_policy_data(agent, env, n_episodes, add_noise=False)

    # Generate policy analysis figure
    fig = plot_policy_analysis(
        data['states'], data['actions'], data['rewards'],
        state_names, action_names
    )
    fig_path = output_dir / 'policy_analysis.png'
    fig.savefig(fig_path, dpi=150, bbox_inches='tight')
    plt.close(fig)
    report['figures'].append(str(fig_path))

    # Compute statistics
    report['statistics'] = compute_policy_statistics(
        data['states'], data['actions'], data['rewards'], state_names
    )

    return report
