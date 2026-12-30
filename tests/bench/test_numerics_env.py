"""Numerical-environment fingerprint (tests/bench/_numerics.py; M8d follow-up)."""
import json
import os
import socket
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import _numerics  # noqa: E402

REFERENCE_HOST = "rackjesh"   # the host that produced the frozen hashes and reference scales


def test_fingerprint_record_has_all_fields():
    ref = json.loads(_numerics.REFERENCE.read_text())
    assert set(ref) == set(_numerics.fingerprint()) == {"numpy", "scipy", "libm", "blas"}


def test_reference_host_is_recognised_as_reference():
    """On the reference host (or with SINDY_REQUIRE_REFERENCE_NUMERICS=1 on a machine meant to be
    reference-equivalent) the bitwise branches must run; a fingerprint drift there fails."""
    required = os.environ.get("SINDY_REQUIRE_REFERENCE_NUMERICS") == "1"
    if required or socket.gethostname() == REFERENCE_HOST:
        assert _numerics.is_reference(), _numerics.fingerprint()
    else:
        print(f"numerics: {'reference' if _numerics.is_reference() else 'cross-platform'}")
