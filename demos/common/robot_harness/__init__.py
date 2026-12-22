"""A tool-calling agent shared by inference and Slime rollouts."""

from .agent import Agent, Episode
from .models import MockModel

__all__ = ["Agent", "Episode", "MockModel"]
