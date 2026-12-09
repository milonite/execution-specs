"""
Test that the EIP-XXXX state gas refill reads account existence at the
start of the transaction, after the earlier transactions of the block.

The number 9999 in `valid_from("EIP9999")` is a placeholder until the EIP
number is assigned.
"""

import pytest
from execution_testing import (
    Account,
    Alloc,
    Block,
    BlockchainTestFiller,
    Bytecode,
    Fork,
    Header,
    Op,
    RecipientType,
    Transaction,
    TransactionReceipt,
    compute_create_address,
)

from .spec import ref_spec_9999

REFERENCE_SPEC_GIT_PATH = ref_spec_9999.git_path
REFERENCE_SPEC_VERSION = ref_spec_9999.version

# 9999 is a placeholder EIP number until the number is assigned.
pytestmark = pytest.mark.valid_from("EIP9999")


def factory_code(initcode_size: int, *, account_new: bool) -> Bytecode:
    """
    Return factory code that runs CREATE2 with salt zero on the initcode
    in the calldata. `account_new` only sets the gas metadata.
    """
    return Op.CALLDATACOPY(
        0,
        0,
        Op.CALLDATASIZE,
        data_size=initcode_size,
        new_memory_size=initcode_size,
    ) + Op.POP(
        Op.CREATE2(
            0,
            0,
            Op.CALLDATASIZE,
            0,
            init_code_size=initcode_size,
            account_new=account_new,
        )
    )


def factory_execution_gas(
    fork: Fork, factory: Bytecode, data: Bytecode
) -> int:
    """
    Return the execution gas of a transaction that calls the factory with
    `data` as its calldata and initcode.
    """
    intrinsic = (
        fork.transaction_intrinsic_cost_calculator()(
            calldata=data, return_cost_deducted_prior_execution=True
        )
        + fork.transaction_top_frame_execution_gas()
    )
    floor = fork.transaction_data_floor_cost_calculator()(data=data)
    execution = (
        intrinsic + factory.execution_cost(fork) + data.execution_cost(fork)
    )
    assert execution > floor, "the calldata floor must not bind"
    return execution


def test_refill_leaf_funded_by_earlier_tx(
    blockchain_test: BlockchainTestFiller,
    pre: Alloc,
    fork: Fork,
) -> None:
    """
    Refill nothing for a contract created at an address that an earlier
    transaction of the block funded, and then destroyed.

    The address had no leaf at the start of the block but had one at the
    start of the transaction, so the creation paid no new-account state
    gas and none is refilled. A refill keyed on the block start would
    exceed the transaction's state gas.
    """
    beneficiary = pre.deploy_contract(code=Op.STOP)
    selfdestruct = Op.SELFDESTRUCT(
        beneficiary,
        self_destructed_account=True,
        self_destructed_account_existed=True,
    )
    # The first transaction created the leaf, so CREATE2 adds none.
    code = factory_code(len(selfdestruct), account_new=False)
    factory = pre.deploy_contract(code=code)
    target = compute_create_address(
        address=factory, salt=0, initcode=selfdestruct, opcode=Op.CREATE2
    )

    funding_execution = fork.transaction_intrinsic_cost_calculator()(
        sends_value=True,
        recipient_type=RecipientType.EMPTY_ACCOUNT,
        return_cost_deducted_prior_execution=True,
    ) + fork.transaction_top_frame_execution_gas(
        sends_value=True, recipient_type=RecipientType.EMPTY_ACCOUNT
    )
    funding_state = fork.transaction_top_frame_state_gas(
        sends_value=True, recipient_type=RecipientType.EMPTY_ACCOUNT
    )
    funding_gas_used = funding_execution + funding_state

    destroy_execution = factory_execution_gas(fork, code, selfdestruct)
    destroy_state = code.state_cost(fork) + selfdestruct.state_cost(fork)
    refill = selfdestruct.state_refund(fork)
    destroy_gas_used = destroy_execution + destroy_state - refill

    header_gas_used = max(
        funding_execution + destroy_execution,
        funding_state + destroy_state - refill,
    )
    sender = pre.fund_eoa()
    blockchain_test(
        pre=pre,
        blocks=[
            Block(
                txs=[
                    Transaction(
                        to=target,
                        value=1,
                        sender=sender,
                        expected_receipt=TransactionReceipt(
                            cumulative_gas_used=funding_gas_used
                        ),
                    ),
                    Transaction(
                        to=factory,
                        data=selfdestruct,
                        sender=sender,
                        expected_receipt=TransactionReceipt(
                            cumulative_gas_used=funding_gas_used
                            + destroy_gas_used
                        ),
                    ),
                ],
                header_verify=Header(gas_used=header_gas_used),
            )
        ],
        post={
            target: Account.NONEXISTENT,
            beneficiary: Account(balance=1),
            factory: Account(nonce=2),
        },
    )


def test_refill_leaf_removed_by_earlier_tx(
    blockchain_test: BlockchainTestFiller,
    pre: Alloc,
    fork: Fork,
) -> None:
    """
    Refill the new-account state gas of a contract created at an address
    whose leaf an earlier transaction of the block removed, and then
    destroyed.

    The address held a balance at the start of the block. The first
    transaction creates and destroys a contract there and sweeps the
    balance, which removes the leaf without a refill. The second
    transaction creates and destroys a contract at the same address from
    no leaf, and gets the new-account state gas back.
    """
    beneficiary = pre.deploy_contract(code=Op.STOP)
    sweeping_selfdestruct = Op.SELFDESTRUCT(
        beneficiary,
        self_destructed_account=True,
        self_destructed_account_existed=True,
    )
    empty_selfdestruct = Op.SELFDESTRUCT(
        beneficiary, self_destructed_account=True
    )
    initcode_size = len(sweeping_selfdestruct)
    # Same bytes; the metadata says whether the target has a leaf.
    funded_target_code = factory_code(initcode_size, account_new=False)
    new_target_code = factory_code(initcode_size, account_new=True)
    factory = pre.deploy_contract(code=funded_target_code)
    target = compute_create_address(
        address=factory,
        salt=0,
        initcode=sweeping_selfdestruct,
        opcode=Op.CREATE2,
    )
    pre.fund_address(target, 1)

    first_execution = factory_execution_gas(
        fork, funded_target_code, sweeping_selfdestruct
    )
    first_state = funded_target_code.state_cost(
        fork
    ) + sweeping_selfdestruct.state_cost(fork)
    first_refill = sweeping_selfdestruct.state_refund(fork)
    first_gas_used = first_execution + first_state - first_refill

    second_execution = factory_execution_gas(
        fork, new_target_code, empty_selfdestruct
    )
    second_state = new_target_code.state_cost(
        fork
    ) + empty_selfdestruct.state_cost(fork)
    second_refill = empty_selfdestruct.state_refund(fork)
    second_gas_used = second_execution + second_state - second_refill

    header_gas_used = max(
        first_execution + second_execution,
        first_state - first_refill + second_state - second_refill,
    )
    sender = pre.fund_eoa()
    blockchain_test(
        pre=pre,
        blocks=[
            Block(
                txs=[
                    Transaction(
                        to=factory,
                        data=sweeping_selfdestruct,
                        sender=sender,
                        expected_receipt=TransactionReceipt(
                            cumulative_gas_used=first_gas_used
                        ),
                    ),
                    Transaction(
                        to=factory,
                        data=empty_selfdestruct,
                        sender=sender,
                        expected_receipt=TransactionReceipt(
                            cumulative_gas_used=first_gas_used
                            + second_gas_used
                        ),
                    ),
                ],
                header_verify=Header(gas_used=header_gas_used),
            )
        ],
        post={
            target: Account.NONEXISTENT,
            beneficiary: Account(balance=1),
            factory: Account(nonce=3),
        },
    )
