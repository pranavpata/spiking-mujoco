# Spiking Actor-Critic with R-STDP for Reacher

An implementation of reinforcement learning using spiking neural networks (SNNs) trained via reward-modulated STDP (R-STDP). This project investigates how biologically inspired models can learn efficient task representations for continuous control.

## Overview

This project implements an actor-critic architecture where both networks are composed of Leaky Integrate-and-Fire (LIF) spiking neurons. Learning is governed by a three-factor rule combining:
1. Pre-synaptic activity
2. Post-synaptic activity
3. Modulatory signal (advantage for actor, TD error for critic)

The implementation targets the MuJoCo Reacher-v5 environment, a continuous control task requiring precise arm movements to reach target positions.

### Target Environment

| Environment | State Dim | Action Space | Training Script |
|-------------|-----------|--------------|-----------------|
| Reacher-v5 | 10 | Continuous (2) | `train_reacher.py` |

## Architecture

```
              ┌─────────────────────────────────────────────────────┐
              │                                                     │
State → [Population Encoder] → Spikes → [Recurrent Pool] → [Readout]
              (sensory)                    (brain)          (motor)
              │                                                     │
              │            ┌──── Actor Pool ────→ Continuous Actions│
              └────────────┤                                        │
                           └──── Critic Pool ───→ Value Estimate    │
              │                                                     │
              └─────────────────────────────────────────────────────┘
```

This architecture mimics biological neural circuits:
- **Sensory layer (encoder)**: Population-coded input, like sensory neurons
- **Recurrent pool (brain)**: Randomly connected spiking neurons with Dale's law
- **Readout (motor)**: Converts neural activity to actions/values

### Continuous Actor Network
- Input: Population-encoded Reacher state (150 neurons for 10 state dims)
- Recurrent: Spiking LIF neurons with sparse connectivity
- Output: Raw continuous values → tanh → actions in [-1, 1]
- Exploration: Gaussian noise (decays over training)
- Learning: R-STDP with action deviation as eligibility signal

### Critic Network
- Input: Same population-encoded state
- Recurrent: Separate neuron pool (same architecture)
- Output: Scalar value estimate V(s)
- Learning: R-STDP modulated by TD error (r + γV(s') - V(s))

#### Quick Setup (Recommended)

```bash
# Run the setup script to create a conda environment with MuJoCo
./setup_mujoco_env.sh

# Activate the environment
conda activate spiking_mujoco

# Verify installation
python -c "import gymnasium; env = gymnasium.make('Reacher-v5'); print('Reacher-v5 ready!')"
```

## Quick Start

### Training Reacher

```bash
# Make sure MuJoCo environment is set up
python train_reacher.py --episodes 2000 --seed 42
```

## Core Components

### LIF Neurons (`networks/lif.py`)

Discrete-time Leaky Integrate-and-Fire neurons:

```python
V(t+1) = V(t) * decay + I(t)
spike if V >= threshold
```

**Configuration:**
- `tau_m`: Membrane time constant (ms)
- `v_threshold`: Spike threshold
- `v_reset`: Reset potential after spike
- `refractory_period`: Timesteps of refractoriness

### Population Encoding (`networks/encoding.py`)

Converts continuous state values to spike trains using Gaussian tuning curves:

```python
encoder = ReacherEncoder(neurons_per_dim=15)
spikes = encoder.generate_spikes(state)  # shape: (n_neurons,)
```

Each state dimension is encoded by a population of neurons with overlapping receptive fields.

### R-STDP Learning (`learning/rstdp.py`)

Three-factor learning rule with **episodic modulation**:

```
Δw = learning_rate × A_episode × eligibility_trace
```

Where `A_episode = mean(advantage_t)` aggregated over the episode.

**Episodic Modulation** (biologically motivated):
- Eligibility traces accumulate over the entire episode (no decay)
- Weight updates are applied ONCE at episode end
- Modulatory signal is the mean advantage over the episode
- This reduces noise and improves credit assignment

Eligibility traces are updated via STDP:
- Pre-before-post → positive eligibility (LTP)
- Post-before-pre → negative eligibility (LTD)
- Traces accumulate (no decay) until episode end

## Configuration Reference

### Command Line Options

**Training Parameters:**

| Parameter | Default | Description |
|-----------|---------|-------------|
| `--episodes` | 2000 | Number of training episodes |
| `--max-steps` | 50 | Maximum steps per episode (Reacher default) |
| `--seed` | None | Random seed for reproducibility |

**Network Architecture:**

| Parameter | Default | Description |
|-----------|---------|-------------|
| `--neurons-per-dim` | 15 | Neurons per state dimension in encoder |
| `--n-neurons` | 256 | Neurons in recurrent pool |
| `--connection-prob` | 0.15 | Connection probability between neurons |

**Learning Parameters:**

| Parameter | Default | Description |
|-----------|---------|-------------|
| `--actor-lr` | 0.0005 | Actor learning rate |
| `--critic-lr` | 0.005 | Critic learning rate |
| `--gamma` | 0.99 | Discount factor |
| `--tau-eligibility` | 200.0 | Eligibility trace time constant |

**Exploration:**

| Parameter | Default | Description |
|-----------|---------|-------------|
| `--noise-std` | 0.2 | Initial exploration noise standard deviation |
| `--noise-decay` | 0.999 | Noise decay per episode |
| `--min-noise-std` | 0.05 | Minimum noise standard deviation |

**Simulation:**

| Parameter | Default | Description |
|-----------|---------|-------------|
| `--n-steps` | 20 | SNN simulation steps per environment step |

**Output:**

| Parameter | Default | Description |
|-----------|---------|-------------|
| `--output-dir` | auto | Output directory for results |
| `--save-interval` | 200 | Episodes between checkpoints |
| `--log-interval` | 50 | Episodes between detailed logging |
| `--quiet` | false | Reduce output verbosity |

**Analysis Options:**

| Parameter | Default | Description |
|-----------|---------|-------------|
| `--no-analysis` | false | Skip automatic analysis after training |
| `--skip-tuning` | false | Skip tuning curve analysis (faster)

