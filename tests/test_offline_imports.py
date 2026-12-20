"""Shared contracts must be usable by hosts that prohibit network adapters."""

import subprocess
import sys


def test_offline_imports_and_lazy_public_exports():
    subprocess.run(
        [
            sys.executable,
            "-c",
            """
import sys

class BlockHTTP:
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split(".")[0] == "httpx":
            raise AssertionError("offline import loaded HTTP")

block = BlockHTTP()
sys.meta_path.insert(0, block)
import flowproviders
from flowproviders.errors import InvalidInputError
from flowproviders import InferenceRequest, list_providers
assert list_providers()
assert "flowproviders.universal" not in sys.modules
assert "UniversalProviderClient" in dir(flowproviders)
assert not hasattr(flowproviders, "unknown")
sys.meta_path.remove(block)
from flowproviders import universal
for name in ("UniversalProviderClient", "UniversalAdapter", "JobWaitCancelled", "JobWaitTimeout"):
    assert getattr(flowproviders, name) is getattr(universal, name)
""",
        ],
        check=True,
    )
