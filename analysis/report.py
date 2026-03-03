"""
Report Generation Tools

Generate comprehensive analysis reports combining learning curves,
population activity, weight analysis, tuning curves, and policy analysis.
"""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from typing import Dict, List, Optional, Tuple, Any
from pathlib import Path
from datetime import datetime
import json

from .performance import (
    plot_reward_curve,
    compute_performance_statistics,
)
from .activity import (
    plot_spike_raster,
    compute_spike_statistics,
)
from .weights import (
    plot_weight_histogram,
    compute_weight_statistics,
)


def plot_learning_curves(
    training_stats: Dict[str, Any],
    output_dir: Path,
) -> str:
    """
    Plot comprehensive learning curves.

    Args:
        training_stats: Training statistics dictionary
        output_dir: Output directory

    Returns:
        Path to saved figure
    """
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle('Spiking Actor-Critic Learning Dynamics', fontsize=14, fontweight='bold')

    rewards = training_stats.get('episode_rewards', [])
    td_errors = training_stats.get('mean_td_error', [])
    noise_std = training_stats.get('noise_std', [])
    weight_drift = training_stats.get('cumulative_weight_drift', [])

    episodes = np.arange(len(rewards))

    # Reward curve
    ax = axes[0, 0]
    if rewards:
        window = min(100, len(rewards) // 10) if len(rewards) > 10 else 1
        ax.plot(episodes, rewards, alpha=0.3, color='blue', label='Episode reward')
        if window > 1:
            reward_ma = np.convolve(rewards, np.ones(window)/window, mode='valid')
            ax.plot(episodes[window-1:], reward_ma, color='blue', linewidth=2,
                    label=f'{window}-ep moving avg')
        ax.axhline(y=0, color='gray', linestyle='--', alpha=0.5)
        ax.set_xlabel('Episode')
        ax.set_ylabel('Total Reward')
        ax.set_title('Reward Progression')
        ax.legend()
        ax.grid(True, alpha=0.3)

    # TD error
    ax = axes[0, 1]
    if td_errors:
        ax.plot(episodes[:len(td_errors)], td_errors, color='red', alpha=0.7)
        ax.axhline(y=0, color='gray', linestyle='--', alpha=0.5)
        ax.set_xlabel('Episode')
        ax.set_ylabel('Mean TD Error')
        ax.set_title('Temporal Difference Error')
        ax.grid(True, alpha=0.3)

    # Weight drift
    ax = axes[1, 0]
    if weight_drift:
        ax.plot(episodes[:len(weight_drift)], weight_drift, color='green', linewidth=2)
        ax.set_xlabel('Episode')
        ax.set_ylabel('Cumulative Weight Change')
        ax.set_title('Synaptic Plasticity (Weight Drift)')
        ax.grid(True, alpha=0.3)

    # Noise decay
    ax = axes[1, 1]
    if noise_std:
        ax.plot(episodes[:len(noise_std)], noise_std, color='purple', linewidth=2)
        ax.set_xlabel('Episode')
        ax.set_ylabel('Noise Std')
        ax.set_title('Exploration Noise Decay')
        ax.grid(True, alpha=0.3)

    plt.tight_layout()
    fig_path = output_dir / 'learning_curves.png'
    fig.savefig(fig_path, dpi=150, bbox_inches='tight')
    plt.close(fig)

    return str(fig_path)


def plot_population_activity(
    agent: Any,
    env: Any,
    output_dir: Path,
    n_episodes: int = 5,
) -> str:
    """
    Plot population activity analysis.

    Args:
        agent: Trained agent
        env: Environment
        output_dir: Output directory
        n_episodes: Number of episodes to analyze

    Returns:
        Path to saved figure
    """
    all_spike_counts = []
    episode_activities = []

    for _ in range(n_episodes):
        state, _ = env.reset()
        agent.reset_episode()

        episode_spikes = []
        step = 0
        done = False

        while not done and step < 50:
            spikes = agent.encode_state(state)
            action, info = agent.select_action(state, add_noise=False)

            actor_infos = info['actor_info']
            step_spikes = []
            for t_info in actor_infos:
                if isinstance(t_info, dict) and 'pool_spikes' in t_info:
                    step_spikes.append(t_info['pool_spikes'])

            if step_spikes:
                episode_spikes.append(np.array(step_spikes))
                avg_spikes = np.mean([s.sum() for s in step_spikes])
                all_spike_counts.append(avg_spikes)

            state, _, terminated, truncated, _ = env.step(action)
            done = terminated or truncated
            step += 1

        if episode_spikes:
            episode_activities.append(episode_spikes)

    # Create figure
    fig = plt.figure(figsize=(16, 12))
    gs = gridspec.GridSpec(3, 2, figure=fig, hspace=0.3, wspace=0.3)
    fig.suptitle('Spiking Neural Network Population Activity', fontsize=14, fontweight='bold')

    # 1. Spike raster
    if episode_activities:
        ax = fig.add_subplot(gs[0, :])
        ep_data = episode_activities[0]

        spike_times = []
        neuron_ids = []
        t_offset = 0

        for env_step, step_spikes in enumerate(ep_data[:20]):
            for t, spikes in enumerate(step_spikes):
                spiking_neurons = np.where(spikes > 0)[0]
                for n in spiking_neurons:
                    spike_times.append(t_offset + t)
                    neuron_ids.append(n)
            t_offset += len(step_spikes) + 2

        if spike_times:
            ax.scatter(spike_times, neuron_ids, s=1, c='black', marker='|')
            ax.set_xlabel('Time (simulation steps)')
            ax.set_ylabel('Neuron ID')
            ax.set_title('Spike Raster Plot (First 20 Environment Steps)')
            ax.set_ylim(-5, agent.config.n_neurons + 5)

    # 2. Sparsity histogram
    ax = fig.add_subplot(gs[1, 0])
    if all_spike_counts:
        ax.hist(all_spike_counts, bins=30, color='steelblue', edgecolor='black', alpha=0.7)
        ax.axvline(np.mean(all_spike_counts), color='red', linestyle='--',
                   label=f'Mean: {np.mean(all_spike_counts):.1f}')
        ax.set_xlabel('Active Neurons per Timestep')
        ax.set_ylabel('Frequency')
        ax.set_title('Population Sparsity Distribution')
        ax.legend()

    # 3. Activity over time
    ax = fig.add_subplot(gs[1, 1])
    if episode_activities and len(episode_activities[0]) > 0:
        ep_data = episode_activities[0]
        step_activities = [np.mean([s.sum() for s in step_spikes]) for step_spikes in ep_data]
        ax.plot(step_activities, color='green', linewidth=2)
        ax.fill_between(range(len(step_activities)), step_activities, alpha=0.3, color='green')
        ax.set_xlabel('Environment Step')
        ax.set_ylabel('Avg Active Neurons')
        ax.set_title('Network Activity Over Episode')
        ax.grid(True, alpha=0.3)

    # 4. Per-neuron firing rates
    ax = fig.add_subplot(gs[2, 0])
    if episode_activities:
        neuron_counts = np.zeros(agent.config.n_neurons)
        total_steps = 0
        for ep_data in episode_activities:
            for step_spikes in ep_data:
                for spikes in step_spikes:
                    neuron_counts += spikes
                    total_steps += 1
        if total_steps > 0:
            firing_rates = neuron_counts / total_steps * 1000
            sorted_rates = np.sort(firing_rates)[::-1]
            ax.bar(range(len(sorted_rates)), sorted_rates, color='coral', edgecolor='none')
            ax.set_xlabel('Neuron (sorted by activity)')
            ax.set_ylabel('Firing Rate (Hz)')
            ax.set_title('Per-Neuron Firing Rate Distribution')

    # 5. E/I balance
    ax = fig.add_subplot(gs[2, 1])
    if hasattr(agent.actor.network, 'neuron_types') and 'firing_rates' in dir():
        neuron_types = agent.actor.network.neuron_types
        exc_mask = neuron_types > 0
        inh_mask = neuron_types < 0
        exc_rates = firing_rates[exc_mask]
        inh_rates = firing_rates[inh_mask]
        if len(exc_rates) > 0 and len(inh_rates) > 0:
            ax.boxplot([exc_rates, inh_rates], labels=['Excitatory', 'Inhibitory'])
            ax.set_ylabel('Firing Rate (Hz)')
            ax.set_title('E/I Balance')
            ax.grid(True, alpha=0.3)

    fig_path = output_dir / 'population_activity.png'
    fig.savefig(fig_path, dpi=150, bbox_inches='tight')
    plt.close(fig)

    return str(fig_path)


def plot_weight_analysis(
    agent: Any,
    output_dir: Path,
) -> str:
    """
    Plot weight distribution analysis.

    Args:
        agent: Trained agent
        output_dir: Output directory

    Returns:
        Path to saved figure
    """
    fig, axes = plt.subplots(2, 3, figsize=(15, 10))
    fig.suptitle('Synaptic Weight Analysis', fontsize=14, fontweight='bold')

    actor_weights = agent.actor.get_weights()
    input_w, recurrent_w, output_w, bias = actor_weights

    # Input weights
    ax = axes[0, 0]
    nonzero_input = input_w[input_w != 0]
    ax.hist(nonzero_input.flatten(), bins=50, color='blue', alpha=0.7, edgecolor='black')
    ax.axvline(0, color='red', linestyle='--')
    ax.set_xlabel('Weight Value')
    ax.set_ylabel('Count')
    ax.set_title(f'Input Weights (n={len(nonzero_input)})')

    # Recurrent weights (E/I)
    ax = axes[0, 1]
    exc_w = recurrent_w[recurrent_w > 0]
    inh_w = recurrent_w[recurrent_w < 0]
    ax.hist(exc_w.flatten(), bins=30, color='green', alpha=0.6, label='Excitatory')
    ax.hist(inh_w.flatten(), bins=30, color='red', alpha=0.6, label='Inhibitory')
    ax.axvline(0, color='black', linestyle='--')
    ax.set_xlabel('Weight Value')
    ax.set_ylabel('Count')
    ax.set_title("Recurrent Weights (Dale's Law)")
    ax.legend()

    # Output weights
    ax = axes[0, 2]
    ax.hist(output_w.flatten(), bins=30, color='purple', alpha=0.7, edgecolor='black')
    ax.axvline(0, color='red', linestyle='--')
    ax.set_xlabel('Weight Value')
    ax.set_ylabel('Count')
    ax.set_title('Output Weights')

    # Input weight matrix
    ax = axes[1, 0]
    subsample = min(50, input_w.shape[0], input_w.shape[1])
    im = ax.imshow(input_w[:subsample, :subsample], cmap='RdBu_r', aspect='auto',
                   vmin=-np.abs(input_w).max(), vmax=np.abs(input_w).max())
    ax.set_xlabel('Input Neurons')
    ax.set_ylabel('Pool Neurons')
    ax.set_title(f'Input Weight Matrix ({subsample}x{subsample})')
    plt.colorbar(im, ax=ax, fraction=0.046)

    # Recurrent weight matrix
    ax = axes[1, 1]
    subsample = min(50, recurrent_w.shape[0])
    im = ax.imshow(recurrent_w[:subsample, :subsample], cmap='RdBu_r', aspect='auto',
                   vmin=-np.abs(recurrent_w).max(), vmax=np.abs(recurrent_w).max())
    ax.set_xlabel('Pre-synaptic')
    ax.set_ylabel('Post-synaptic')
    ax.set_title(f'Recurrent Weight Matrix ({subsample}x{subsample})')
    plt.colorbar(im, ax=ax, fraction=0.046)

    # Output weights per action
    ax = axes[1, 2]
    for a in range(output_w.shape[0]):
        sorted_w = np.sort(output_w[a])[::-1]
        ax.plot(sorted_w, label=f'Action {a}', linewidth=2)
    ax.axhline(0, color='gray', linestyle='--', alpha=0.5)
    ax.set_xlabel('Neuron (sorted)')
    ax.set_ylabel('Output Weight')
    ax.set_title('Output Weights per Action')
    ax.legend()
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    fig_path = output_dir / 'weight_analysis.png'
    fig.savefig(fig_path, dpi=150, bbox_inches='tight')
    plt.close(fig)

    return str(fig_path)


def generate_full_report(
    agent: Any,
    env: Any,
    training_stats: Dict[str, Any],
    output_dir: Path,
    state_names: Optional[List[str]] = None,
    include_tuning: bool = True,
    include_policy: bool = True,
) -> Dict[str, Any]:
    """
    Generate comprehensive analysis report.

    Args:
        agent: Trained agent
        env: Environment
        training_stats: Training statistics (may include video info)
        output_dir: Output directory
        state_names: Names for state dimensions
        include_tuning: Whether to include tuning analysis
        include_policy: Whether to include policy analysis

    Returns:
        Report dictionary
    """
    from .tuning import create_tuning_report
    from .policy import create_policy_report

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    if state_names is None:
        state_names = [
            'cos(theta1)', 'cos(theta2)', 'sin(theta1)', 'sin(theta2)',
            'target_x', 'target_y', 'theta1_dot', 'theta2_dot',
            'delta_x', 'delta_y'
        ]

    report = {
        'timestamp': datetime.now().isoformat(),
        'figures': [],
        'videos': [],
        'statistics': {},
    }

    # Include video information if available
    if 'untrained_video' in training_stats:
        report['videos'].append(training_stats['untrained_video'])
    if 'trained_video' in training_stats:
        report['videos'].append(training_stats['trained_video'])

    print("Generating learning curves...")
    fig_path = plot_learning_curves(training_stats, output_dir)
    report['figures'].append(fig_path)

    # Learning statistics
    rewards = training_stats.get('episode_rewards', [])
    if rewards:
        report['statistics']['learning'] = {
            'n_episodes': len(rewards),
            'initial_avg': float(np.mean(rewards[:min(100, len(rewards))])),
            'final_avg': float(np.mean(rewards[-min(100, len(rewards)):])),
            'best_reward': float(np.max(rewards)),
            'improvement': float(np.mean(rewards[-100:]) - np.mean(rewards[:100])) if len(rewards) >= 200 else 0,
        }

    print("Analyzing population activity...")
    fig_path = plot_population_activity(agent, env, output_dir)
    report['figures'].append(fig_path)

    print("Analyzing weight structure...")
    fig_path = plot_weight_analysis(agent, output_dir)
    report['figures'].append(fig_path)

    # Weight statistics
    actor_weights = agent.actor.get_weights()
    report['statistics']['weights'] = {
        'input': compute_weight_statistics(actor_weights[0]),
        'recurrent': compute_weight_statistics(actor_weights[1]),
        'output': compute_weight_statistics(actor_weights[2]),
    }

    if include_tuning:
        print("Analyzing tuning curves...")
        tuning_report = create_tuning_report(agent, output_dir, state_names)
        report['figures'].extend(tuning_report['figures'])
        report['statistics']['tuning'] = tuning_report['statistics']

    if include_policy:
        print("Analyzing learned policy...")
        policy_report = create_policy_report(agent, env, output_dir, state_names)
        report['figures'].extend(policy_report['figures'])
        report['statistics']['policy'] = policy_report['statistics']

    # Save report as JSON
    report_path = output_dir / 'analysis_report.json'
    with open(report_path, 'w') as f:
        json.dump(report, f, indent=2, default=str)

    print(f"\nAnalysis complete! Saved to: {output_dir}")
    print(f"Generated {len(report['figures'])} figures")

    return report


def print_summary(report: Dict[str, Any]):
    """Print a text summary of the analysis report."""
    print("\n" + "=" * 60)
    print("ANALYSIS SUMMARY")
    print("=" * 60)

    stats = report.get('statistics', {})

    if 'learning' in stats:
        learn = stats['learning']
        print(f"\nLearning:")
        print(f"  Episodes: {learn.get('n_episodes', 'N/A')}")
        print(f"  Initial avg reward (first 100 episodes): {learn.get('initial_avg', 0):.2f}")
        print(f"  Final avg reward (last 100 episodes): {learn.get('final_avg', 0):.2f}")
        print(f"  Best reward: {learn.get('best_reward', 0):.2f}")
        print(f"  Improvement: {learn.get('improvement', 0):.2f}")

    if 'weights' in stats:
        print(f"\nWeights:")
        for layer, w_stats in stats['weights'].items():
            print(f"  {layer}: mean={w_stats.get('mean', 0):.4f}, std={w_stats.get('std', 0):.4f}")

    if 'policy' in stats:
        policy = stats['policy']
        print(f"\nPolicy:")
        print(f"  Mean reward: {policy.get('mean_reward', 0):.3f}")
        if 'top_correlations' in policy:
            print("  Top state-action correlations:")
            for corr in policy['top_correlations'][:5]:
                print(f"    {corr['state']} -> Action {corr['action']}: r={corr['correlation']:.3f}")

    print("\nFigures generated:")
    for fig in report.get('figures', []):
        print(f"  - {Path(fig).name}")

    if report.get('videos'):
        print("\nVideos generated:")
        for video in report['videos']:
            stage = video.get('stage', 'unknown')
            video_path = video.get('video_path', 'N/A')
            mean_reward = video.get('mean_reward', 0)
            print(f"  - {Path(video_path).name} ({stage}): mean reward = {mean_reward:.2f}")

    print("=" * 60)
