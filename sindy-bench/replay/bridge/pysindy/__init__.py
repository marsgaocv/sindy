"""Replay bridge, NOT PySINDy: exposes only sindy.compat.pysindy names plus visible placeholders.
See sindy-bench/replay/README.md and bridge/_replay_table.py."""
import _replay_bridge

_replay_bridge.build(__import__("sys").modules[__name__])
