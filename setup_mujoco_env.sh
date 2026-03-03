#!/bin/bash
# Setup script for creating a conda environment with MuJoCo support
# This handles the Apple Silicon ARM64 requirements automatically

set -e

ENV_NAME="spiking_mujoco"
PYTHON_VERSION="3.11"

echo "=========================================="
echo "  Spiking RL - MuJoCo Environment Setup"
echo "=========================================="
echo ""

# Detect platform
PLATFORM=$(uname -s)
ARCH=$(uname -m)

echo "Detected: $PLATFORM on $ARCH"
echo ""

# Check if conda is available
if ! command -v conda &> /dev/null; then
    echo "ERROR: conda not found. Please install Miniconda or Anaconda first."
    echo ""
    echo "For Apple Silicon Macs, install ARM64 Miniconda:"
    echo "  curl -O https://repo.anaconda.com/miniconda/Miniconda3-latest-MacOSX-arm64.sh"
    echo "  bash Miniconda3-latest-MacOSX-arm64.sh"
    echo ""
    echo "For Intel Macs/Linux:"
    echo "  Visit https://docs.conda.io/en/latest/miniconda.html"
    exit 1
fi

# Check if environment already exists
if conda env list | grep -q "^${ENV_NAME} "; then
    echo "Environment '$ENV_NAME' already exists."
    echo ""
    echo "Options:"
    echo "  [u] Update existing environment (install missing packages)"
    echo "  [r] Remove and recreate environment"
    echo "  [q] Quit"
    echo ""
    read -p "Choose option (u/r/q): " -n 1 -r
    echo

    if [[ $REPLY =~ ^[Uu]$ ]]; then
        echo ""
        echo "Updating existing environment..."
        eval "$(conda shell.bash hook)"
        conda activate $ENV_NAME

        echo ""
        echo "Installing video recording dependencies..."
        pip install imageio imageio-ffmpeg

        echo ""
        echo "Verifying installation..."
        python -c "
import gymnasium
import numpy as np
import imageio
import imageio_ffmpeg

print('Testing video recording...')
env = gymnasium.make('Reacher-v5', render_mode='rgb_array')
obs, _ = env.reset()
frame = env.render()
env.close()

if frame is not None:
    print(f'  Render frame shape: {frame.shape}')
    print(f'  ffmpeg available: {imageio_ffmpeg.get_ffmpeg_exe() is not None}')
    print('  Video recording ready!')
else:
    print('  Warning: Could not capture render frame')
print('')
print('Update complete!')
"
        echo ""
        echo "=========================================="
        echo "  Update Complete!"
        echo "=========================================="
        exit 0

    elif [[ $REPLY =~ ^[Rr]$ ]]; then
        # Check if environment is currently active
        if [[ "$CONDA_DEFAULT_ENV" == "$ENV_NAME" ]]; then
            echo ""
            echo "ERROR: Cannot remove active environment."
            echo "Please run: conda deactivate"
            echo "Then run this script again."
            exit 1
        fi
        echo "Removing existing environment..."
        conda env remove -n $ENV_NAME -y
    else
        echo "Aborting."
        exit 0
    fi
fi

echo ""
echo "Creating conda environment: $ENV_NAME"
echo ""

# Create environment with platform-specific handling
if [[ "$PLATFORM" == "Darwin" && "$ARCH" == "arm64" ]]; then
    echo "Apple Silicon detected - creating native ARM64 environment"
    echo ""

    # Create ARM64 environment
    CONDA_SUBDIR=osx-arm64 conda create -n $ENV_NAME python=$PYTHON_VERSION -y

    # Activate and configure
    eval "$(conda shell.bash hook)"
    conda activate $ENV_NAME
    conda config --env --set subdir osx-arm64

elif [[ "$PLATFORM" == "Darwin" && "$ARCH" == "x86_64" ]]; then
    echo "Intel Mac detected"
    echo ""
    conda create -n $ENV_NAME python=$PYTHON_VERSION -y
    eval "$(conda shell.bash hook)"
    conda activate $ENV_NAME

else
    echo "Linux/Windows detected"
    echo ""
    conda create -n $ENV_NAME python=$PYTHON_VERSION -y
    eval "$(conda shell.bash hook)"
    conda activate $ENV_NAME
fi

echo ""
echo "Installing packages..."
echo ""

# Install packages
pip install --upgrade pip
pip install numpy gymnasium[mujoco] matplotlib tqdm

# Install video recording dependencies
echo "Installing video recording dependencies..."
pip install imageio imageio-ffmpeg

echo ""
echo "Verifying MuJoCo installation..."
echo ""

# Verify installation
python -c "
import gymnasium
import numpy as np

print('Testing Reacher-v5...')
env = gymnasium.make('Reacher-v5')
obs, _ = env.reset()
print(f'  Observation shape: {obs.shape}')
print(f'  Action space: {env.action_space}')

# Take a random action
action = env.action_space.sample()
obs, reward, term, trunc, info = env.step(action)
print(f'  Step successful, reward: {reward:.4f}')
env.close()

print('')
print('Testing Pendulum-v1...')
env = gymnasium.make('Pendulum-v1')
obs, _ = env.reset()
print(f'  Observation shape: {obs.shape}')
print(f'  Action space: {env.action_space}')
env.close()

print('')
print('Testing video recording...')
import imageio
import imageio_ffmpeg

# Test rendering
env = gymnasium.make('Reacher-v5', render_mode='rgb_array')
obs, _ = env.reset()
frame = env.render()
env.close()

if frame is not None:
    print(f'  Render frame shape: {frame.shape}')
    print(f'  ffmpeg available: {imageio_ffmpeg.get_ffmpeg_exe() is not None}')
    print('  Video recording ready!')
else:
    print('  Warning: Could not capture render frame')

print('')
print('All environments working!')
"

echo ""
echo "=========================================="
echo "  Setup Complete!"
echo "=========================================="
echo ""
echo "To activate the environment:"
echo "  conda activate $ENV_NAME"
echo ""
echo "To train on Reacher (with video recording):"
echo "  python train_reacher.py --episodes 2000 --seed 42"
echo ""
echo "Videos will be saved to the results directory:"
echo "  - agent_untrained.mp4  (before training)"
echo "  - agent_trained.mp4    (after training)"
echo ""
