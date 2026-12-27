"""Replay stub: jax is not installed in the candidate environment (missing environment).

Inert parts (documented suite shim): `jax.config.update` is a no-op because upstream
test/conftest.py calls it at import; `jax.Array` is a class nothing is an instance of, so
array-namespace probes (e.g. inside scikit-learn) answer "not a JAX array". Every other
attribute raises MissingEnvironmentStub and is logged."""
import types

import _replay_bridge

config = types.SimpleNamespace(update=lambda *a, **k: None)


class Array:
    pass


_replay_bridge.stub_module(globals(), "jax")
