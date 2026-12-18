"""Most Python <-> gra Asteroids (Unity) dla uczenia ze wzmocnieniem.

Pakiet dostarcza tylko środowisko i agentów bazowych; algorytm uczący (PPO) jest implementowany osobno.
"""

from .connection import BridgeError, UnityConnection
from .env import (AsteroidsEnv, ObsLayout, SHOOT_VALUES, THRUST_VALUES, TURN_VALUES,
                  describe_action, discrete_action_table, make_env)
from .agents import ConstantAgent, HeuristicAgent, RandomAgent, UnityAutopilot
from .wrappers import EpisodeStats, FlatDiscreteActions
from .replay import Replay, ReplayRecorder, ReplayWriter, load_replay, play_in_unity
# viewer (matplotlib) importuj osobno: from asteroids_rl.viewer import ReplayViewer

__all__ = [
    "AsteroidsEnv", "ObsLayout", "UnityConnection", "BridgeError", "make_env",
    "TURN_VALUES", "THRUST_VALUES", "SHOOT_VALUES", "describe_action", "discrete_action_table",
    "RandomAgent", "ConstantAgent", "HeuristicAgent", "UnityAutopilot",
    "FlatDiscreteActions", "EpisodeStats",
    "Replay", "ReplayRecorder", "ReplayWriter", "load_replay", "play_in_unity",
]
