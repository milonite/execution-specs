"""
Reference spec and constants for EIP-XXXX: state gas refill for a
contract created and self-destructed in the same transaction.

The number 9999 in this folder name is a placeholder until the EIP number
is assigned.
"""

from dataclasses import dataclass


@dataclass(frozen=True)
class ReferenceSpec:
    """Defines the reference spec version and git path."""

    git_path: str
    version: str


# Placeholders: the EIP file has no number and no blob on the EIPs master
# branch yet. Set the path and the blob SHA when the number is assigned.
ref_spec_9999 = ReferenceSpec(
    git_path="EIPS/eip-draft_selfdestruct_state_gas_refill.md",
    version="0000000000000000000000000000000000000000",
)
