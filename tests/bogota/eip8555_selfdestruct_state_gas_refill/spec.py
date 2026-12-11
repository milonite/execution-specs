"""
Reference spec and constants for EIP-8555: state gas refill for a
contract created and self-destructed in the same transaction.
"""

from dataclasses import dataclass


@dataclass(frozen=True)
class ReferenceSpec:
    """Defines the reference spec version and git path."""

    git_path: str
    version: str


# The EIP file is not on the EIPs master branch yet. The version is the
# blob SHA of the file in ethereum/EIPs pull request 12892.
ref_spec_8555 = ReferenceSpec(
    git_path="EIPS/eip-8555.md",
    version="96a0e4c223b5ff7079fcef52cf2189af5185bc52",
)
