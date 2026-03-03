"""
Training Script for Spiking Actor-Critic on MuJoCo Reacher

End-to-end framework for training and analyzing spiking neural network
agents with reward-modulated STDP on the continuous control Reacher-v5 task.

Features:
- Training with R-STDP learning
- Automatic analysis generation after training
- Comprehensive visualizations (learning curves, population activity,
  weight analysis, tuning curves, policy analysis)

Usage:
    python train_reacher.py --episodes 1000 --seed 42

    # Skip analysis:
    python train_reacher.py --episodes 1000 --no-analysis
"""

import argparse
import json
import time
from datetime import datetime
from pathlib import Path
from typing import Dict

import numpy as np
from tqdm import tqdm

try:
    import gymnasium as gym
except ImportError:
    import gym

from learning.continuous_actor_critic import (
    SpikingActorCriticContinuous,
    ContinuousAgentConfig,
)
from analysis.video import record_comparison_videos


def parse_args():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(
        description="Train spiking actor-critic on MuJoCo Reacher"
    )

    # Training parameters
    parser.add_argument(
        "--episodes", type=int, default=2000, help="Number of training episodes"
    )
    parser.add_argument(
        "--max-steps", type=int, default=50, help="Maximum steps per episode (Reacher default is 50)"
    )
    parser.add_argument("--seed", type=int, default=None, help="Random seed")

    # Network architecture
    parser.add_argument(
        "--neurons-per-dim",
        type=int,
        default=15,
        help="Neurons per state dimension in encoder",
    )
    parser.add_argument(
        "--n-neurons", type=int, default=256, help="Neurons in recurrent pool"
    )
    parser.add_argument(
        "--connection-prob",
        type=float,
        default=0.15,
        help="Connection probability between neurons",
    )

    # Learning parameters
    parser.add_argument("--actor-lr", type=float, default=0.0005, help="Actor learning rate")
    parser.add_argument("--critic-lr", type=float, default=0.005, help="Critic learning rate")
    parser.add_argument("--gamma", type=float, default=0.99, help="Discount factor")
    parser.add_argument(
        "--tau-eligibility",
        type=float,
        default=200.0,
        help="Eligibility trace time constant",
    )

    # Exploration
    parser.add_argument(
        "--noise-std", type=float, default=0.2, help="Initial exploration noise std"
    )
    parser.add_argument(
        "--noise-decay", type=float, default=0.999, help="Noise decay per episode"
    )
    parser.add_argument(
        "--min-noise-std", type=float, default=0.05, help="Minimum noise std"
    )

    # Simulation
    parser.add_argument(
        "--n-steps", type=int, default=20, help="SNN steps per environment step"
    )

    # Output
    parser.add_argument(
        "--output-dir",
        type=str,
        default=None,
        help="Output directory for results",
    )
    parser.add_argument(
        "--save-interval", type=int, default=200, help="Episodes between checkpoints"
    )
    parser.add_argument(
        "--log-interval", type=int, default=50, help="Episodes between detailed logging"
    )

    parser.add_argument("--quiet", action="store_true", help="Reduce output verbosity")

    # Analysis options
    parser.add_argument(
        "--no-analysis",
        action="store_true",
        help="Skip automatic analysis after training"
    )
    parser.add_argument(
        "--skip-tuning",
        action="store_true",
        help="Skip tuning curve analysis (faster)"
    )

    return parser.parse_args()


def create_config(args) -> ContinuousAgentConfig:
    """Create agent configuration from arguments."""
    return ContinuousAgentConfig(
        state_dim=10,  # Reacher-v5 has 10D observation
        n_actions=2,  # 2 continuous torque outputs
        neurons_per_dim=args.neurons_per_dim,
        encoding_sigma=1.5,
        max_firing_rate=200.0,
        n_neurons=args.n_neurons,
        connection_prob=args.connection_prob,
        excitatory_fraction=0.8,
        tau_m=20.0,
        v_threshold=0.5,
        refractory_period=2,
        actor_lr=args.actor_lr,
        critic_lr=args.critic_lr,
        tau_eligibility=args.tau_eligibility,
        weight_min=-2.0,
        weight_max=2.0,
        delta_w_max=0.01,
        gamma=args.gamma,
        baseline_decay=0.99,
        dt=1.0,
        n_steps=args.n_steps,
        noise_std=args.noise_std,
        noise_decay=args.noise_decay,
        min_noise_std=args.min_noise_std,
        value_smooth_alpha=0.9,
        signal_norm_decay=0.95,
        signal_clip=2.0,
        encoding_sparse_k=4,
        pool_sparse_k=50,
        lateral_inhibition=True,
    )


def shape_reward(obs: np.ndarray, reward: float, done: bool) -> float:
    """
    Shape reward for better learning signal.

    Reacher reward is already distance-based (-dist - ctrl_cost).
    We add a bonus for getting close to the target.

    Args:
        obs: Observation vector
        reward: Original reward
        done: Whether episode ended

    Returns:
        Shaped reward
    """
    # Extract fingertip-to-target distance from obs
    # obs[8:10] is the vector from fingertip to target
    dist_to_target = np.sqrt(obs[8] ** 2 + obs[9] ** 2)

    # Bonus for being close to target
    closeness_bonus = np.exp(-10 * dist_to_target)  # Exponential bonus for closeness

    # Scale original reward and add bonus
    shaped = reward + 0.5 * closeness_bonus

    return shaped


def train_episode(
    env,
    agent: SpikingActorCriticContinuous,
    max_steps: int,
    use_reward_shaping: bool = False,
) -> Dict:
    """
    Train for one episode.

    Args:
        env: Gymnasium environment
        agent: Spiking actor-critic agent
        max_steps: Maximum steps per episode
        use_reward_shaping: Whether to use shaped rewards

    Returns:
        Episode statistics
    """
    state, _ = env.reset()
    agent.reset_episode()

    total_reward = 0
    total_shaped_reward = 0
    step = 0

    for step in range(max_steps):
        # Select action
        action, info = agent.select_action(state)

        # Take step
        next_state, reward, terminated, truncated, _ = env.step(action)
        done = terminated or truncated

        # Shape reward
        if use_reward_shaping:
            learning_reward = shape_reward(next_state, reward, done)
        else:
            learning_reward = reward

        # Update agent
        agent.step(state, action, learning_reward, next_state, done, info)

        total_reward += reward
        total_shaped_reward += learning_reward
        state = next_state

        if done:
            break

    # End episode
    episode_stats = agent.end_episode()
    episode_stats["steps"] = step + 1
    episode_stats["raw_reward"] = total_reward
    episode_stats["shaped_reward"] = total_shaped_reward

    return episode_stats


def run_training(args, return_env: bool = False):
    """
    Main training loop.

    Args:
        args: Command line arguments
        return_env: If True, return env for analysis (don't close it)

    Returns:
        agent: Trained agent
        training_stats: Training statistics dict
        output_dir: Path to output directory
        env: Environment (only if return_env=True)
    """
    # Setup output directory
    if args.output_dir is None:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        output_dir = Path(f"./results/reacher_{timestamp}")
    else:
        output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Save configuration
    config_dict = vars(args)
    with open(output_dir / "config.json", "w") as f:
        json.dump(config_dict, f, indent=2)

    # Set random seed
    if args.seed is not None:
        np.random.seed(args.seed)

    # Create environment
    env = gym.make("Reacher-v5")
    if args.seed is not None:
        env.reset(seed=args.seed)

    # Create agent
    config = create_config(args)
    agent = SpikingActorCriticContinuous(config, seed=args.seed)

    # Record untrained agent video
    print("Recording untrained agent video...")
    untrained_video_info = record_comparison_videos(
        agent=agent,
        output_dir=str(output_dir),
        env_name="Reacher-v5",
        n_episodes=3,
        max_steps=args.max_steps,
        fps=30,
        seed=args.seed,
        stage="untrained",
    )
    print(f"Untrained agent mean reward: {untrained_video_info['mean_reward']:.2f}")

    # Training loop
    print(f"\nStarting training for {args.episodes} episodes...")
    print(f"Output directory: {output_dir}")
    print(f"Environment: Reacher-v5 (11D state, 2D continuous action)")
    print(f"Network: {config.n_neurons} neurons, {config.neurons_per_dim} per dim")

    start_time = time.time()
    best_reward = float("-inf")
    recent_rewards = []

    pbar = tqdm(
        range(args.episodes),
        desc="Training",
        unit="ep",
        bar_format="{l_bar}{bar}| {n_fmt}/{total_fmt} [{elapsed}<{remaining}] {postfix}",
    )

    for episode in pbar:
        stats = train_episode(env, agent, args.max_steps)

        # Track recent rewards
        recent_rewards.append(stats["reward"])
        if len(recent_rewards) > 100:
            recent_rewards.pop(0)

        # Update progress bar
        avg_reward = np.mean(recent_rewards)
        pbar.set_postfix_str(
            f"R: {stats['reward']:.1f} | Avg: {avg_reward:.1f} | "
            f"Best: {best_reward:.1f} | σ: {stats['noise_std']:.3f}"
        )

        # Detailed logging
        if (episode + 1) % args.log_interval == 0 and not args.quiet:
            pbar.write(f"\n--- Episode {episode + 1} ---")
            pbar.write(f"  Reward: {stats['reward']:.2f} (raw: {stats.get('raw_reward', 0):.2f})")
            pbar.write(f"  Mean value: {stats['mean_value']:.4f}")
            pbar.write(f"  Mean TD error: {stats['mean_td_error']:.4f}")
            pbar.write(f"  Noise std: {stats['noise_std']:.4f}")
            pbar.write(f"  Episode signal: {stats.get('episode_signal', 0):.4f}")
            pbar.write(f"  Actor drift: {stats['actor_drift']:.6f}")
            pbar.write(f"  Critic drift: {stats['critic_drift']:.6f}")
            pbar.write(f"  Cumulative drift: {stats['cumulative_drift']:.4f}")

            # Weight stats
            actor_weights = stats.get("actor_weights", {})
            pbar.write(
                f"  Actor weights: mean={actor_weights.get('mean', 0):.4f}, "
                f"std={actor_weights.get('std', 0):.4f}"
            )

            # Check learning health
            if stats["actor_drift"] < 1e-8 and stats["critic_drift"] < 1e-8:
                pbar.write("  ⚠ WARNING: No weight changes - learning may be stalled")
            else:
                pbar.write(f"  ✓ Learning active")

        # Save best model
        if stats["reward"] > best_reward:
            best_reward = stats["reward"]
            agent.save_weights(str(output_dir / "best_weights.npz"))

        # Periodic checkpoints
        if (episode + 1) % args.save_interval == 0:
            agent.save_weights(str(output_dir / f"weights_ep{episode + 1}.npz"))

    pbar.close()
    total_time = time.time() - start_time
    print(f"\nTraining complete in {total_time:.1f}s")
    print(f"Best reward: {best_reward:.2f}")

    # Save final weights
    agent.save_weights(str(output_dir / "final_weights.npz"))

    # Record trained agent video
    print("\nRecording trained agent video...")
    trained_video_info = record_comparison_videos(
        agent=agent,
        output_dir=str(output_dir),
        env_name="Reacher-v5",
        n_episodes=3,
        max_steps=args.max_steps,
        fps=30,
        seed=args.seed,
        stage="trained",
    )
    print(f"Trained agent mean reward: {trained_video_info['mean_reward']:.2f}")

    # Save training statistics
    training_stats = agent.get_training_stats()
    # Add video info to training stats
    training_stats["untrained_video"] = untrained_video_info
    training_stats["trained_video"] = trained_video_info

    np.savez(
        output_dir / "training_stats.npz",
        episode_rewards=training_stats["episode_rewards"],
        episode_lengths=training_stats["episode_lengths"],
        mean_td_error=training_stats["mean_td_error"],
        noise_std=training_stats["noise_std"],
        cumulative_weight_drift=training_stats["cumulative_weight_drift"],
        untrained_video_path=untrained_video_info["video_path"],
        trained_video_path=trained_video_info["video_path"],
        untrained_video_reward=untrained_video_info["mean_reward"],
        trained_video_reward=trained_video_info["mean_reward"],
    )

    # Print summary
    if training_stats["episode_rewards"]:
        rewards = training_stats["episode_rewards"]
        print("\nFinal Statistics:")
        print(f"  Mean reward: {np.mean(rewards):.2f}")
        print(f"  Max reward: {np.max(rewards):.2f}")

        # Calculate averages based on first/last 100 samples
        first_100 = np.mean(rewards[:100]) if len(rewards) >= 100 else np.mean(rewards)
        last_100 = np.mean(rewards[-100:]) if len(rewards) >= 100 else np.mean(rewards)
        print(f"  Initial avg (first 100 episodes): {first_100:.2f}")
        print(f"  Final avg (last 100 episodes): {last_100:.2f}")

        improvement = last_100 - first_100
        print(f"  Improvement: {improvement:.2f}")

        if improvement > 0:
            print("  Learning detected!")
        else:
            print("  No clear improvement - may need more training or tuning")

    # Video comparison summary
    print("\nVideo Comparison:")
    print(f"  Untrained agent: {untrained_video_info['mean_reward']:.2f} avg reward")
    print(f"  Trained agent: {trained_video_info['mean_reward']:.2f} avg reward")
    video_improvement = trained_video_info['mean_reward'] - untrained_video_info['mean_reward']
    print(f"  Video improvement: {video_improvement:.2f}")
    print(f"  Videos saved to: {output_dir}")

    if return_env:
        return agent, training_stats, output_dir, env
    else:
        env.close()
        return agent, training_stats, output_dir, None


def run_analysis(agent, env, training_stats, output_dir, skip_tuning: bool = False):
    """
    Run comprehensive analysis after training.

    Args:
        agent: Trained agent
        env: Environment
        training_stats: Training statistics
        output_dir: Output directory
        skip_tuning: Skip tuning curve analysis
    """
    from analysis.report import generate_full_report, print_summary

    print("\n" + "=" * 60)
    print("GENERATING ANALYSIS REPORT")
    print("=" * 60)

    analysis_dir = output_dir / "analysis"

    report = generate_full_report(
        agent=agent,
        env=env,
        training_stats=training_stats,
        output_dir=analysis_dir,
        include_tuning=not skip_tuning,
        include_policy=True,
    )

    print_summary(report)

    return report


if __name__ == "__main__":
    args = parse_args()

    # Run training (keep env open if we need analysis)
    run_analysis_after = not args.no_analysis
    agent, stats, output_dir, env = run_training(args, return_env=run_analysis_after)

    # Run analysis if requested
    if run_analysis_after:
        try:
            # Create new env if needed
            if env is None:
                env = gym.make("Reacher-v5")
                if args.seed is not None:
                    env.reset(seed=args.seed)

            run_analysis(agent, env, stats, output_dir, skip_tuning=args.skip_tuning)
        finally:
            if env is not None:
                env.close()

    print(f"\nResults saved to: {output_dir}")
