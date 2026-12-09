"""
EIP-XXXX: state gas refill for a contract created and self-destructed in
the same transaction.

At the end of the transaction, each account that the transaction created
and marked for deletion (EIP-6780) gets back its code deposit state gas,
and its new-account state gas when it did not exist at the start of the
transaction, has no balance left, and is neither the coinbase nor the gas
refund recipient. Storage state gas is not refilled.

The number 9999 in the module and class names is a placeholder until the
EIP number is assigned.
"""

from execution_testing.vm import OpcodeBase

from ....base_fork import BaseFork
from ....gas_costs import GasCosts


class EIP9999(BaseFork):
    """EIP-XXXX class (9999 is a placeholder EIP number)."""

    @classmethod
    def _calculate_selfdestruct_state_refund(
        cls, opcode: OpcodeBase, gas_costs: GasCosts
    ) -> int:
        """
        Calculate the state gas refilled for the account that a
        SELFDESTRUCT marks for deletion at the end of the transaction.

        Refill `cpsb` per byte of deposited code, and `NEW_ACCOUNT`
        when the account did not exist at the start of the transaction,
        has a zero balance when execution ends, and is neither the
        coinbase nor the gas refund recipient. Storage is not refilled.
        Set the metadata on exactly one SELFDESTRUCT per destroyed
        account: the refill applies once per account.
        """
        metadata = opcode.metadata
        if not metadata["self_destructed_account"]:
            return 0
        state_refill = cls.code_deposit_state_gas(
            code_size=metadata["self_destructed_account_code_deposit"]
        )
        if (
            not metadata["self_destructed_account_existed"]
            and metadata["self_destructed_account_balance"] == 0
            and not metadata["self_destructed_account_fee_recipient"]
        ):
            state_refill += gas_costs.NEW_ACCOUNT
        return state_refill
