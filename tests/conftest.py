"""Suite-wide pytest hooks.

`contract` marker (docs/contracts/CONTRACT_TESTS.md): a test whose `cap` marker names a contract
item C1-C9 of docs/contracts/CONTRACTS-v0.md also gets `contract(<ids>)`, so the contract tests
run with `pytest -m contract`. The `cap` marker stays the single place where the IDs are written.
"""
import re

import pytest

_CONTRACT = re.compile(r"C[1-9]")


def contract_ids(item):
    return sorted({str(a) for m in item.iter_markers("cap") for a in m.args
                   if _CONTRACT.fullmatch(str(a))})


def pytest_collection_modifyitems(items):
    for item in items:
        ids = contract_ids(item)
        if ids:
            item.add_marker(pytest.mark.contract(*ids))
