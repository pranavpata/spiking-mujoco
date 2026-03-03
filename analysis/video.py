"""
Video Recording Tools for MuJoCo Environments

Record videos of agent behavior for visualization and comparison
of untrained vs trained performance.
"""

import numpy as np
from pathlib import Path
from typing import Any, Optional, Tuple

try:
    import gymnasium as gym
except ImportError:
    import gym


def record_agent_video(
    agent: Any,
    env_name: str = "Reacher-v5",
    output_path: str = "agent_video.mp4",
    n_episodes: int = 3,
    max_steps: int = 50,
    fps: int = 30,
    seed: Optional[int] = None,
    add_noise: bool = False,
) -> Tuple[str, float]:
    """
    Record a video of the agent acting in the environment.

    Args:
        agent: The spiking actor-critic agent
        env_name: Name of the gymnasium environment
        output_path: Path to save the video file
        n_episodes: Number of episodes to record
        max_steps: Maximum steps per episode
        fps: Frames per second for the video
        seed: Random seed for reproducibility
        add_noise: Whether to add exploration noise to actions

    Returns:
        Tuple of (video_path, mean_reward)
    """
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    # Create environment with rgb_array render mode
    env = gym.make(env_name, render_mode="rgb_array")
    if seed is not None:
        env.reset(seed=seed)

    frames = []
    episode_rewards = []

    for ep in range(n_episodes):
        state, _ = env.reset()
        agent.reset_episode()

        episode_reward = 0

        for step in range(max_steps):
            # Render frame
            frame = env.render()
            if frame is not None:
                frames.append(frame)

            # Get action from agent
            action, _ = agent.select_action(state, add_noise=add_noise)

            # Step environment
            next_state, reward, terminated, truncated, _ = env.step(action)
            done = terminated or truncated

            episode_reward += reward
            state = next_state

            if done:
                break

        episode_rewards.append(episode_reward)

    env.close()

    mean_reward = np.mean(episode_rewards) if episode_rewards else 0.0

    if not frames:
        print("Warning: No frames captured")
        return str(output_path), mean_reward

    # Try different methods to save the video
    saved_path = _save_video_frames(frames, output_path, fps)
    return saved_path, mean_reward


def _save_video_frames(frames: list, output_path: Path, fps: int) -> str:
    """
    Try multiple methods to save video frames.

    Args:
        frames: List of RGB frames
        output_path: Desired output path
        fps: Frames per second

    Returns:
        Actual path where video was saved
    """
    # Try imageio with ffmpeg first
    try:
        import imageio.v2 as imageio
        try:
            # Try MP4 with ffmpeg
            imageio.mimsave(str(output_path), frames, fps=fps, codec='libx264')
            print(f"Video saved to: {output_path}")
            return str(output_path)
        except Exception:
            pass

        # Try with imageio-ffmpeg plugin
        try:
            import imageio_ffmpeg
            imageio.mimsave(str(output_path), frames, fps=fps)
            print(f"Video saved to: {output_path}")
            return str(output_path)
        except ImportError:
            pass
        except Exception:
            pass

        # Fallback to GIF
        gif_path = output_path.with_suffix('.gif')
        # Subsample frames for smaller GIF
        step = max(1, len(frames) // 100)
        subsampled = frames[::step]
        imageio.mimsave(str(gif_path), subsampled, fps=min(fps, 15), loop=0)
        print(f"Video saved as GIF to: {gif_path}")
        return str(gif_path)

    except ImportError:
        pass

    # Try OpenCV
    try:
        import cv2
        height, width = frames[0].shape[:2]

        # Try MP4
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        out = cv2.VideoWriter(str(output_path), fourcc, fps, (width, height))

        if out.isOpened():
            for frame in frames:
                bgr_frame = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
                out.write(bgr_frame)
            out.release()
            print(f"Video saved to: {output_path}")
            return str(output_path)
        else:
            # Try AVI as fallback
            avi_path = output_path.with_suffix('.avi')
            fourcc = cv2.VideoWriter_fourcc(*'XVID')
            out = cv2.VideoWriter(str(avi_path), fourcc, fps, (width, height))
            if out.isOpened():
                for frame in frames:
                    bgr_frame = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
                    out.write(bgr_frame)
                out.release()
                print(f"Video saved to: {avi_path}")
                return str(avi_path)
            out.release()
    except ImportError:
        pass

    # Last resort: save individual frames as images
    frames_dir = output_path.parent / f"{output_path.stem}_frames"
    frames_dir.mkdir(exist_ok=True)

    try:
        from PIL import Image
        for i, frame in enumerate(frames):
            img = Image.fromarray(frame)
            img.save(frames_dir / f"frame_{i:04d}.png")
        print(f"Frames saved to: {frames_dir}")
        return str(frames_dir)
    except ImportError:
        pass

    # Save as numpy array
    np_path = output_path.with_suffix('.npy')
    np.save(str(np_path), np.array(frames))
    print(f"Frames saved as numpy array to: {np_path}")
    return str(np_path)


def record_comparison_videos(
    agent: Any,
    output_dir: str,
    env_name: str = "Reacher-v5",
    n_episodes: int = 3,
    max_steps: int = 50,
    fps: int = 30,
    seed: Optional[int] = None,
    stage: str = "trained",
) -> dict:
    """
    Record video for a specific training stage (untrained/trained).

    Args:
        agent: The spiking actor-critic agent
        output_dir: Directory to save videos
        env_name: Name of the gymnasium environment
        n_episodes: Number of episodes to record
        max_steps: Maximum steps per episode
        fps: Frames per second
        seed: Random seed
        stage: Either "untrained" or "trained"

    Returns:
        Dictionary with video path and performance metrics
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    video_path = output_dir / f"agent_{stage}.mp4"

    video_file, mean_reward = record_agent_video(
        agent=agent,
        env_name=env_name,
        output_path=str(video_path),
        n_episodes=n_episodes,
        max_steps=max_steps,
        fps=fps,
        seed=seed,
        add_noise=False,  # No noise for evaluation
    )

    return {
        "stage": stage,
        "video_path": video_file,
        "mean_reward": mean_reward,
        "n_episodes": n_episodes,
    }
