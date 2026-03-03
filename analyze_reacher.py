"""
Analysis Script for Spiking Actor-Critic on Reacher

Standalone analysis script that can be run on existing training results.
For integrated training + analysis, use train_reacher.py instead.

Usage:
    # Analyze existing results:
    python analyze_reacher.py --results-dir ./results/reacher_YYYYMMDD_HHMMSS

    # Auto-detect latest results:
    python analyze_reacher.py

    # Train + analyze in one go:
    python analyze_reacher.py --live --episodes 500 --seed 42
"""

import argparse
from pathlib import Path
from typing import Optional

import numpy as np

try:
    import gymnasium as gym
except ImportError:
    import gym

from learning.continuous_actor_critic import (
    SpikingActorCriticContinuous,
    ContinuousAgentConfig,
)
from analysis.report import generate_full_report, print_summary


def create_default_config() -> ContinuousAgentConfig:
    """Create default agent config for analysis."""
    return ContinuousAgentConfig(
        state_dim=10,
        n_actions=2,
        neurons_per_dim=15,
        n_neurons=256,
    )


def load_training_stats(results_dir: Path) -> dict:
    """Load training statistics from results directory."""
    stats_path = results_dir / 'training_stats.npz'
    if not stats_path.exists():
        return {}

    data = np.load(stats_path, allow_pickle=True)
    return {
        'episode_rewards': list(data.get('episode_rewards', [])),
        'episode_lengths': list(data.get('episode_lengths', [])),
        'mean_td_error': list(data.get('mean_td_error', [])),
        'noise_std': list(data.get('noise_std', [])),
        'cumulative_weight_drift': list(data.get('cumulative_weight_drift', [])),
    }


def run_analysis_on_results(
    results_dir: Path,
    output_dir: Optional[Path] = None,
    seed: int = 42,
    skip_tuning: bool = False,
):
    """
    Run analysis on existing training results.

    Args:
        results_dir: Directory containing training results
        output_dir: Output directory for analysis (default: results_dir/analysis)
        seed: Random seed
        skip_tuning: Skip tuning curve analysis
    """
    if output_dir is None:
        output_dir = results_dir / 'analysis'

    print(f"Analyzing results from: {results_dir}")
    print(f"Output directory: {output_dir}")

    # Load training stats
    training_stats = load_training_stats(results_dir)
    if not training_stats:
        print("Warning: No training statistics found")

    # Load agent
    weights_path = results_dir / 'best_weights.npz'
    if not weights_path.exists():
        weights_path = results_dir / 'final_weights.npz'

    if not weights_path.exists():
        print(f"Error: No weights found in {results_dir}")
        return None

    print(f"Loading weights from: {weights_path}")
    config = create_default_config()
    agent = SpikingActorCriticContinuous(config, seed=seed)
    agent.load_weights(str(weights_path))

    # Create environment
    env = gym.make("Reacher-v5")
    env.reset(seed=seed)

    try:
        # Generate report
        report = generate_full_report(
            agent=agent,
            env=env,
            training_stats=training_stats,
            output_dir=output_dir,
            include_tuning=not skip_tuning,
            include_policy=True,
        )
        print_summary(report)
        return report
    finally:
        env.close()


def run_live_training_and_analysis(
    episodes: int = 500,
    seed: int = 42,
    output_dir: Optional[Path] = None,
    skip_tuning: bool = False,
):
    """
    Train agent and run analysis in one go.

    Args:
        episodes: Number of training episodes
        seed: Random seed
        output_dir: Output directory
        skip_tuning: Skip tuning curve analysis
    """
    from datetime import datetime
    from tqdm import tqdm

    if output_dir is None:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        output_dir = Path(f"./results/reacher_analysis_{timestamp}")
    output_dir.mkdir(parents=True, exist_ok=True)

    print(f"Training for {episodes} episodes...")
    print(f"Output directory: {output_dir}")

    # Create agent and environment
    config = create_default_config()
    agent = SpikingActorCriticContinuous(config, seed=seed)
    env = gym.make("Reacher-v5")
    env.reset(seed=seed)

    try:
        # Training loop
        pbar = tqdm(range(episodes), desc="Training")
        for episode in pbar:
            state, _ = env.reset()
            agent.reset_episode()
            total_reward = 0

            for step in range(50):
                action, info = agent.select_action(state)
                next_state, reward, terminated, truncated, _ = env.step(action)
                done = terminated or truncated

                agent.step(state, action, reward, next_state, done, info)
                total_reward += reward
                state = next_state

                if done:
                    break

            stats = agent.end_episode()
            rewards = agent.training_stats['episode_rewards']
            avg_reward = np.mean(rewards[-100:]) if len(rewards) >= 100 else np.mean(rewards)
            pbar.set_postfix_str(f"R: {total_reward:.1f} | Avg: {avg_reward:.1f}")

        pbar.close()

        # Save results
        agent.save_weights(str(output_dir / 'final_weights.npz'))

        training_stats = agent.get_training_stats()
        np.savez(
            output_dir / 'training_stats.npz',
            episode_rewards=training_stats['episode_rewards'],
            episode_lengths=training_stats['episode_lengths'],
            mean_td_error=training_stats['mean_td_error'],
            noise_std=training_stats['noise_std'],
            cumulative_weight_drift=training_stats['cumulative_weight_drift'],
        )

        # Run analysis
        print("\nRunning analysis...")
        report = generate_full_report(
            agent=agent,
            env=env,
            training_stats=training_stats,
            output_dir=output_dir / 'analysis',
            include_tuning=not skip_tuning,
            include_policy=True,
        )
        print_summary(report)
        return agent, report

    finally:
        env.close()


def find_latest_results() -> Optional[Path]:
    """Find the most recent results directory."""
    results_base = Path('./results')
    if not results_base.exists():
        return None

    dirs = sorted([
        d for d in results_base.iterdir()
        if d.is_dir() and d.name.startswith('reacher_')
    ])

    return dirs[-1] if dirs else None


def parse_args():
    parser = argparse.ArgumentParser(
        description='Analyze spiking actor-critic on Reacher'
    )

    parser.add_argument(
        '--results-dir', type=str, default=None,
        help='Path to results directory from training'
    )
    parser.add_argument(
        '--output-dir', type=str, default=None,
        help='Output directory for analysis figures'
    )
    parser.add_argument(
        '--live', action='store_true',
        help='Run live training + analysis'
    )
    parser.add_argument(
        '--episodes', type=int, default=500,
        help='Episodes for live training'
    )
    parser.add_argument(
        '--seed', type=int, default=42,
        help='Random seed'
    )
    parser.add_argument(
        '--skip-tuning', action='store_true',
        help='Skip tuning curve analysis (faster)'
    )

    return parser.parse_args()


if __name__ == '__main__':
    args = parse_args()

    if args.live:
        # Live training + analysis
        output_dir = Path(args.output_dir) if args.output_dir else None
        run_live_training_and_analysis(
            episodes=args.episodes,
            seed=args.seed,
            output_dir=output_dir,
            skip_tuning=args.skip_tuning,
        )
    elif args.results_dir:
        # Analyze specific results
        results_dir = Path(args.results_dir)
        output_dir = Path(args.output_dir) if args.output_dir else None
        run_analysis_on_results(
            results_dir,
            output_dir,
            seed=args.seed,
            skip_tuning=args.skip_tuning,
        )
    else:
        # Auto-detect latest results
        latest = find_latest_results()
        if latest:
            print(f"Using most recent results: {latest}")
            run_analysis_on_results(
                latest,
                seed=args.seed,
                skip_tuning=args.skip_tuning,
            )
        else:
            print("No results found. Run training first or use --live flag.")
            print("\nUsage:")
            print("  python analyze_reacher.py --live --episodes 500")
            print("  python analyze_reacher.py --results-dir ./results/reacher_YYYYMMDD")
