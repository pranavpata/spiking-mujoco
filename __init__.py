"""
Spiking Neural Network Reinforcement Learning

A modular implementation of spiking actor-critic with R-STDP
for solving continuous control tasks (Reacher).

Usage:
    from learning.continuous_actor_critic import SpikingActorCriticContinuous, ContinuousAgentConfig
    from networks.continuous_actor import ContinuousSpikingActor, ContinuousActorConfig
    from networks.critic import SpikingCritic, CriticConfig
    from networks.encoding import ReacherEncoder
    from networks.lif import LIFLayer, LIFConfig
    from learning.rstdp import RSTDPConfig, EligibilityTrace
"""

__version__ = '0.1.0'
