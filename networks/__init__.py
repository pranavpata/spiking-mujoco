"""
Neural network components for spiking RL.

Modules:
- lif: LIF neuron model and spiking layers
- encoding: Population encoding for states
- continuous_actor: Spiking actor network for continuous control
- critic: Spiking critic network
"""

# Import only the base components that don't have cross-package dependencies
from .lif import LIFLayer, LIFConfig, ReadoutLayer
from .encoding import StateEncoder, GaussianPopulationEncoder, ReacherEncoder, PendulumEncoder

__all__ = [
    'LIFLayer',
    'LIFConfig',
    'ReadoutLayer',
    'StateEncoder',
    'GaussianPopulationEncoder',
    'ReacherEncoder',
    'PendulumEncoder',
]
