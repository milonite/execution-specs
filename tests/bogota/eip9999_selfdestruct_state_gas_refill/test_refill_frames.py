"""
Frame transaction tests for EIP-XXXX: state gas refill for a contract
created and self-destructed in the same transaction.

In an [EIP-8141](https://eips.ethereum.org/EIPS/eip-8141) frame
transaction the refill is one amount for the whole transaction, computed
after the last frame. Settlement counts it as gas not charged, and it
leaves the transaction's state gas. No frame receipt, no frame state gas
pool and no `FRAMEPARAM` value changes: every frame receipt keeps the
gross state gas that the frame paid.

The number 9999 in `valid_from("EIP9999")` is a placeholder until the
EIP number is assigned.
"""

from dataclasses import replace
from typing import Dict

import pytest
from execution_testing import (
    EOA,
    Account,
    Address,
    Alloc,
    Block,
    BlockchainTestFiller,
    Bytecode,
    Conditional,
    Environment,
    Fork,
    Frame,
    FrameOutcome,
    FrameSettlement,
    Hash,
    Header,
    Initcode,
    Op,
    StateTestFiller,
    Transaction,
    TransactionException,
    TransactionReceipt,
    compute_create2_address,
    compute_create_address,
)

from tests.bogota.eip8141_frame_transactions.helpers import (
    BASE_FEE,
    fee_budget,
)
from tests.bogota.eip8141_frame_transactions.spec import Spec as Spec8141

from .spec import ref_spec_9999

REFERENCE_SPEC_GIT_PATH = ref_spec_9999.git_path
REFERENCE_SPEC_VERSION = ref_spec_9999.version

# 9999 is a placeholder until the EIP number is assigned.
pytestmark = pytest.mark.valid_from("EIP9999")

FRAME_GAS = 1_000_000
"""Execution budget of a frame that creates or destroys a contract."""

DEPLOY_STATE_GAS = 2_000_000
"""State budget of a frame that deploys the transaction's sender."""

SENDER_FUNDS = 10**18
"""Balance of a sender address that exists before its code is deployed."""

ENDOWMENT = 10**18
"""Value a helper sends along when it creates the transaction's sender."""

SALT = Hash(0)
"""Salt of every `CREATE2` deployment."""

CREATING_FRAME = 2
"""
Index of the frame that creates the child: the sender's proof frame and
the `VERIFY` frame come first.
"""

SLOT_CHILD = 0x00
"""Factory slot holding the address of the contract it created."""

SLOT_CALLED = 0x01
"""Slot recording the result of the call that destroys the child."""

SLOT_POOL = 0x02
"""Slot recording the executing frame's state gas pool."""

SLOT_CREATOR_USED = 0x03
"""Slot recording the creating frame's state gas, read live."""

SLOT_DESTROYER_USED = 0x04
"""Slot recording the destroying frame's state gas, read live."""

SLOT_WORKER = 0x05
"""Slot a worker contract creates in one frame and clears in another."""

SLOT_COUNT = 0x01
"""Slot of the counter that the replayed transaction increments."""

OWNER_KEY = 0x2001
"""
Key of the owner of the replayed sender account, the same key as in the
replay test of the EIP-8141 suite.
"""

APPROVE_ALL = Op.APPROVE(0, 0, Spec8141.APPROVE_EXECUTION_AND_PAYMENT)
"""Approve execution and payment, returning no data."""


def selfdestruct_refill(
    fork: Fork,
    *,
    code_size: int,
    existed: bool = False,
    balance: int = 0,
    fee_recipient: bool = False,
) -> int:
    """
    Return the refill of one account that the transaction created and
    destroyed: whether it `existed` at the start of the transaction, its
    `balance` when execution ends, and whether it is a `fee_recipient`
    (the coinbase or the gas refund recipient).
    """
    return Op.SELFDESTRUCT.with_metadata(
        self_destructed_account=True,
        self_destructed_account_code_deposit=code_size,
        self_destructed_account_existed=existed,
        self_destructed_account_balance=balance,
        self_destructed_account_fee_recipient=fee_recipient,
    ).state_refund(fork)


def expect_refill(
    tx: Transaction, fork: Fork, refill: int, *, refund: int = 0
) -> FrameSettlement:
    """
    Expect the payer's charge of the resolved transaction `tx` after
    `refill`, and return the settlement that gives it.

    The frame receipts stay as resolved, since the refill changes none
    of them. The refill leaves the state gas before the refund cap is
    taken, so it lowers the cap as well.
    """
    gross = tx.frame_settlement(fork, refund=refund)
    state_gas = gross.state_gas - refill
    # The refill never exceeds the state gas that the frames paid.
    assert state_gas >= 0
    net = replace(
        gross,
        state_gas=state_gas,
        effective_refund=min(
            refund,
            (gross.execution_gas + state_gas) // fork.max_refund_quotient(),
        ),
    )
    receipt = tx.expected_receipt
    assert receipt is not None
    tx.expected_receipt = TransactionReceipt(
        payer=receipt.payer,
        cumulative_gas_used=net.payer_gas_used(),
        frame_receipts=receipt.frame_receipts,
    )
    return net


def header(settlement: FrameSettlement) -> Header:
    """Return the header check of a block holding only this transaction."""
    return Header(gas_used=settlement.block_header_gas_used())


def calldata_create(
    initcode: Bytecode,
    *,
    opcode: Op = Op.CREATE,
    value: int = 0,
    account_new: bool = True,
) -> Bytecode:
    """
    Return code that copies `initcode` from the calldata and creates a
    contract from it with `opcode`, leaving the new address.
    """
    size = len(initcode)
    copy = Op.CALLDATACOPY(
        0, 0, Op.CALLDATASIZE, data_size=size, new_memory_size=size
    )
    if opcode == Op.CREATE:
        return copy + Op.CREATE(
            value,
            0,
            Op.CALLDATASIZE,
            init_code_size=size,
            account_new=account_new,
        )
    elif opcode == Op.CREATE2:
        return copy + Op.CREATE2(
            value,
            0,
            Op.CALLDATASIZE,
            SALT,
            init_code_size=size,
            account_new=account_new,
        )
    else:
        raise ValueError(f"not a create opcode: {opcode}")


def deterministic_deployment(
    initcode: Bytecode, *, account_new: bool
) -> Bytecode:
    """
    Return the opcodes that the deterministic factory runs when it
    deploys `initcode` successfully, with the metadata that prices them.
    """
    size = len(initcode)
    return (
        Op.ADD(Op.CALLDATASIZE, 2**256 - 32)
        + Op.PUSH1[0x0]
        + Op.CALLDATACOPY(
            dest_offset=Op.DUP3,
            offset=0x20,
            size=Op.DUP2,
            data_size=size,
            new_memory_size=size,
        )
        + Op.CREATE2(
            value=Op.CALLVALUE,
            offset=Op.DUP3,
            size=Op.DUP3,
            salt=Op.CALLDATALOAD(Op.DUP1),
            init_code_size=size,
            account_new=account_new,
        )
        + Op.JUMPI(pc=0x39, condition=Op.ISZERO(Op.ISZERO(Op.DUP1)))
        + Op.JUMPDEST
        + Op.MSTORE(offset=Op.DUP3, value=Op.DUP1)
        + Op.POP
        + Op.POP
        + Op.POP
        + Op.RETURN(offset=0xC, size=0x14)
    )


def conditional_run(
    *, condition: Bytecode, branch: Bytecode, taken: bool
) -> Bytecode:
    """
    Return the opcodes that a `Conditional` runs to enter its true
    branch (`taken`) or its false branch, followed by `branch`, which
    must end the execution. The result only prices the run.
    """
    jump = Op.JUMPI(Op.ADD(Op.PC, 1), condition)
    if taken:
        return jump + Op.JUMPDEST + branch
    return jump + branch


def test_frame_refill_cross_frame(
    state_test: StateTestFiller,
    pre: Alloc,
    fork: Fork,
) -> None:
    """
    Refill a contract created in one frame and destroyed in a later one.

    Later frames read the creating frame's state gas through
    `FRAMEPARAM` before and after the destruction. The receipts and
    these reads keep the gross state gas; only the transaction's state
    gas and the payer's charge fall by the refill.
    """
    sender = pre.fund_eoa()
    beneficiary = pre.fund_eoa(amount=1)
    runtime = Op.SELFDESTRUCT(beneficiary)
    initcode = Initcode(deploy_code=runtime)
    factory_code = Op.SSTORE(SLOT_CHILD, calldata_create(initcode)) + Op.STOP
    factory = pre.deploy_contract(code=factory_code)
    child = compute_create_address(address=factory, nonce=1)

    used = Op.FRAMEPARAM(CREATING_FRAME, Spec8141.FRAMEPARAM_STATE_GAS_USED)
    destroyer_code = (
        Op.SSTORE(1, used)
        + Op.SSTORE(6, Op.CALL(gas=Op.GAS, address=child, address_warm=True))
        + Op.SSTORE(2, Op.ADD(1, used))
        + Op.SSTORE(3, Op.ADD(1, Op.EXTCODESIZE(child, address_warm=True)))
        + Op.STOP
    )
    destroyer = pre.deploy_contract(code=destroyer_code)
    observer_code = (
        Op.SSTORE(4, Op.ADD(1, used))
        + Op.SSTORE(5, Op.ADD(1, Op.EXTCODESIZE(child, address_warm=True)))
        + Op.STOP
    )
    observer = pre.deploy_contract(code=observer_code)

    tx = Transaction(
        sender=sender,
        frames=[
            Frame.verify(),
            Frame.default(
                target=factory,
                data=bytes(initcode),
                gas_limit=FRAME_GAS,
                code=factory_code + initcode,
            ),
            Frame.default(
                target=destroyer,
                gas_limit=FRAME_GAS,
                code=destroyer_code + runtime,
            ),
            Frame.default(
                target=observer,
                gas_limit=FRAME_GAS,
                code=observer_code,
            ),
        ],
    ).resolve_frames(fork)
    assert tx.frames is not None
    creator_state_gas = tx.frames[CREATING_FRAME].code_state_gas(fork)
    # Account leaf and deposited code: the factory's slot stays charged.
    settlement = expect_refill(
        tx, fork, selfdestruct_refill(fork, code_size=len(runtime))
    )

    state_test(
        pre=pre,
        tx=tx,
        post={
            sender: Account(nonce=1),
            child: Account.NONEXISTENT,
            factory: Account(storage={SLOT_CHILD: child}),
            # The code stays readable until the transaction ends.
            destroyer: Account(
                storage={
                    1: creator_state_gas,
                    6: 1,
                    2: creator_state_gas + 1,
                    3: len(runtime) + 1,
                }
            ),
            observer: Account(
                storage={4: creator_state_gas + 1, 5: len(runtime) + 1}
            ),
        },
        blockchain_test_header_verify=header(settlement),
    )


def test_frame_refill_same_frame(
    state_test: StateTestFiller,
    pre: Alloc,
    fork: Fork,
) -> None:
    """
    Refill a contract that one frame creates, calls and destroys.

    The frame's receipt keeps the account, code and slot charges; the
    refill returns the account and code charges at settlement.
    """
    sender = pre.fund_eoa()
    beneficiary = pre.fund_eoa(amount=1)
    runtime = Op.SELFDESTRUCT(beneficiary)
    initcode = Initcode(deploy_code=runtime)
    factory_code = (
        Op.SSTORE(SLOT_CHILD, calldata_create(initcode))
        + Op.SSTORE(
            SLOT_CALLED,
            Op.CALL(
                gas=Op.GAS,
                address=Op.SLOAD(SLOT_CHILD, key_warm=True),
                address_warm=True,
            ),
        )
        + Op.STOP
    )
    factory = pre.deploy_contract(code=factory_code)
    child = compute_create_address(address=factory, nonce=1)

    tx = Transaction(
        sender=sender,
        frames=[
            Frame.verify(),
            Frame.default(
                target=factory,
                data=bytes(initcode),
                gas_limit=FRAME_GAS,
                state_gas_limit=FRAME_GAS,
                code=factory_code + initcode + runtime,
            ),
        ],
    ).resolve_frames(fork)
    settlement = expect_refill(
        tx, fork, selfdestruct_refill(fork, code_size=len(runtime))
    )

    state_test(
        pre=pre,
        tx=tx,
        post={
            sender: Account(nonce=1),
            child: Account.NONEXISTENT,
            factory: Account(storage={SLOT_CHILD: child, SLOT_CALLED: 1}),
        },
        blockchain_test_header_verify=header(settlement),
    )


def test_frame_refill_leaf_paid_earlier_frame(
    state_test: StateTestFiller,
    pre: Alloc,
    fork: Fork,
) -> None:
    """
    Refill the account charge that an earlier frame's value transfer paid.

    A frame sends value to an empty address and pays its leaf. A later
    frame deploys a contract at that address with `CREATE2`, which
    charges no account, and destroys it. The address had no leaf at
    the start of the transaction and holds no balance at the end, so
    the refill returns the account charge of the earlier frame.
    """
    sender = pre.fund_eoa()
    beneficiary = pre.fund_eoa(amount=1)
    runtime = Op.SELFDESTRUCT(beneficiary)
    initcode = Initcode(deploy_code=runtime)
    factory_code = (
        Op.SSTORE(
            SLOT_CHILD,
            calldata_create(initcode, opcode=Op.CREATE2, account_new=False),
        )
        + Op.SSTORE(
            SLOT_CALLED,
            Op.CALL(
                gas=Op.GAS,
                address=Op.SLOAD(SLOT_CHILD, key_warm=True),
                address_warm=True,
            ),
        )
        + Op.STOP
    )
    factory = pre.deploy_contract(code=factory_code)
    child = compute_create2_address(factory, SALT, initcode)
    funder_code = (
        Op.CALL(
            gas=Op.GAS,
            address=child,
            value=1,
            value_transfer=True,
            account_new=True,
        )
        + Op.STOP
    )
    funder = pre.deploy_contract(code=funder_code, balance=1)

    tx = Transaction(
        sender=sender,
        frames=[
            Frame.verify(),
            # The empty callee returns the stipend that the value
            # transfer adds, so the frame spends it less than the `CALL`
            # charges.
            Frame.default(
                target=funder,
                gas_limit=FRAME_GAS,
                code=funder_code,
                execution_gas=funder_code.execution_cost(fork)
                - fork.call_value_stipend(),
            ),
            Frame.default(
                target=factory,
                data=bytes(initcode),
                gas_limit=FRAME_GAS,
                code=factory_code + initcode + runtime,
            ),
        ],
    ).resolve_frames(fork)
    settlement = expect_refill(
        tx, fork, selfdestruct_refill(fork, code_size=len(runtime))
    )

    state_test(
        pre=pre,
        tx=tx,
        post={
            sender: Account(nonce=1),
            child: Account.NONEXISTENT,
            funder: Account(balance=0),
            beneficiary: Account(balance=2),
        },
        blockchain_test_header_verify=header(settlement),
    )


def test_frame_refill_value_swept_in_later(
    state_test: StateTestFiller,
    pre: Alloc,
    fork: Fork,
) -> None:
    """
    Refill only the code of a destroyed contract that a later frame funds.

    After the child's `SELFDESTRUCT`, a pre-existing contract sends its
    balance to the child, so the child keeps a balance-only leaf and its
    account charge stays.
    """
    sender = pre.fund_eoa()
    beneficiary = pre.fund_eoa(amount=1)
    runtime = Op.SELFDESTRUCT(beneficiary)
    initcode = Initcode(deploy_code=runtime)
    factory_code = Op.SSTORE(SLOT_CHILD, calldata_create(initcode)) + Op.STOP
    factory = pre.deploy_contract(code=factory_code)
    child = compute_create_address(address=factory, nonce=1)
    destroyer_code = (
        Op.POP(Op.CALL(gas=Op.GAS, address=child, address_warm=True)) + Op.STOP
    )
    destroyer = pre.deploy_contract(code=destroyer_code)
    # A `SELFDESTRUCT` sends the value without running the child's code.
    funder_code = Op.SELFDESTRUCT(child, address_warm=True)
    funder = pre.deploy_contract(code=funder_code, balance=1)

    tx = Transaction(
        sender=sender,
        frames=[
            Frame.verify(),
            Frame.default(
                target=factory,
                data=bytes(initcode),
                gas_limit=FRAME_GAS,
                code=factory_code + initcode,
            ),
            Frame.default(
                target=destroyer,
                gas_limit=FRAME_GAS,
                code=destroyer_code + runtime,
            ),
            Frame.default(
                target=funder, gas_limit=FRAME_GAS, code=funder_code
            ),
        ],
    ).resolve_frames(fork)
    settlement = expect_refill(
        tx,
        fork,
        selfdestruct_refill(fork, code_size=len(runtime), balance=1),
    )

    state_test(
        pre=pre,
        tx=tx,
        post={
            sender: Account(nonce=1),
            child: Account(balance=1, nonce=0, code=b"", storage={}),
            funder: Account(balance=0, code=funder_code),
        },
        blockchain_test_header_verify=header(settlement),
    )


def test_frame_refill_batch_unroll_destroying_frame(
    state_test: StateTestFiller,
    pre: Alloc,
    fork: Fork,
) -> None:
    """
    Refill nothing when the atomic batch of the destroying frame unrolls.

    The unroll removes the child from the deletion set, so the child
    keeps its code and every charge of the creating frame stays.
    """
    sender = pre.fund_eoa()
    beneficiary = pre.fund_eoa(amount=1)
    runtime = Op.SELFDESTRUCT(beneficiary)
    initcode = Initcode(deploy_code=runtime)
    factory_code = Op.SSTORE(SLOT_CHILD, calldata_create(initcode)) + Op.STOP
    factory = pre.deploy_contract(code=factory_code)
    child = compute_create_address(address=factory, nonce=1)
    destroyer_code = (
        Op.POP(Op.CALL(gas=Op.GAS, address=child, address_warm=True)) + Op.STOP
    )
    destroyer = pre.deploy_contract(code=destroyer_code)
    reverter_code = Op.REVERT(0, 0)
    reverter = pre.deploy_contract(code=reverter_code)

    tx = Transaction(
        sender=sender,
        frames=[
            Frame.verify(),
            Frame.default(
                target=factory,
                data=bytes(initcode),
                gas_limit=FRAME_GAS,
                code=factory_code + initcode,
            ),
            Frame.default(
                flags=Spec8141.ATOMIC_BATCH_FLAG,
                target=destroyer,
                gas_limit=FRAME_GAS,
                code=destroyer_code + runtime,
                outcome=FrameOutcome.UNROLLED,
            ),
            # Terminate the batch with a revert, unrolling it.
            Frame.default(
                target=reverter,
                code=reverter_code,
                outcome=FrameOutcome.REVERT,
            ),
        ],
    ).resolve_frames(fork)
    settlement = expect_refill(tx, fork, 0)

    state_test(
        pre=pre,
        tx=tx,
        post={
            sender: Account(nonce=1),
            child: Account(nonce=1, code=runtime),
            beneficiary: Account(balance=1),
        },
        blockchain_test_header_verify=header(settlement),
    )


@pytest.mark.parametrize(
    "recreated",
    [
        pytest.param(False, id="absent"),
        pytest.param(True, id="recreated_and_kept"),
    ],
)
def test_frame_refill_batch_unroll_creating_frame(
    state_test: StateTestFiller,
    pre: Alloc,
    fork: Fork,
    recreated: bool,
) -> None:
    """
    Refill nothing when the atomic batch that creates and destroys a
    contract unrolls.

    The unroll removes the creation and the mark. In `recreated_and_kept`
    a later frame creates the contract again at the same address and
    keeps it, so a stale record of the unrolled batch must not refill
    the new charges.
    """
    sender = pre.fund_eoa()
    beneficiary = pre.fund_eoa(amount=1)
    runtime = Op.SELFDESTRUCT(beneficiary)
    initcode = Initcode(deploy_code=runtime)
    factory_code = Op.SSTORE(SLOT_CHILD, calldata_create(initcode)) + Op.STOP
    factory = pre.deploy_contract(code=factory_code)
    child = compute_create_address(address=factory, nonce=1)
    destroyer_code = (
        Op.POP(Op.CALL(gas=Op.GAS, address=child, address_warm=True)) + Op.STOP
    )
    destroyer = pre.deploy_contract(code=destroyer_code)
    reverter_code = Op.REVERT(0, 0)
    reverter = pre.deploy_contract(code=reverter_code)

    frames = [
        Frame.verify(),
        Frame.default(
            flags=Spec8141.ATOMIC_BATCH_FLAG,
            target=factory,
            data=bytes(initcode),
            gas_limit=FRAME_GAS,
            code=factory_code + initcode,
            outcome=FrameOutcome.UNROLLED,
        ),
        Frame.default(
            flags=Spec8141.ATOMIC_BATCH_FLAG,
            target=destroyer,
            gas_limit=FRAME_GAS,
            code=destroyer_code + runtime,
            outcome=FrameOutcome.UNROLLED,
        ),
        # Terminate the batch with a revert, unrolling it.
        Frame.default(
            target=reverter,
            code=reverter_code,
            outcome=FrameOutcome.REVERT,
        ),
    ]
    post: Dict[Address, Account | None] = {sender: Account(nonce=1)}
    if recreated:
        # The unroll restored the factory's nonce, so the address repeats.
        frames.append(
            Frame.default(
                target=factory,
                data=bytes(initcode),
                gas_limit=FRAME_GAS,
                code=factory_code + initcode,
            )
        )
        post[child] = Account(nonce=1, code=runtime)
        post[factory] = Account(storage={SLOT_CHILD: child})
    else:
        post[child] = Account.NONEXISTENT
        post[factory] = Account(storage={})

    tx = Transaction(sender=sender, frames=frames).resolve_frames(fork)
    settlement = expect_refill(tx, fork, 0)

    state_test(
        pre=pre,
        tx=tx,
        post=post,
        blockchain_test_header_verify=header(settlement),
    )


@pytest.mark.parametrize(
    "reversion",
    [
        pytest.param("reverted_frame", id="reverted_frame"),
        pytest.param("reverted_call", id="reverted_call"),
    ],
)
def test_frame_refill_destroying_frame_reverts(
    state_test: StateTestFiller,
    pre: Alloc,
    fork: Fork,
    reversion: str,
) -> None:
    """
    Refill nothing when the `SELFDESTRUCT` is rolled back.

    The destroying frame reverts, or a call that encloses the child's
    `SELFDESTRUCT` reverts inside a frame that succeeds. The child keeps
    its code and the creating frame keeps its charges.
    """
    sender = pre.fund_eoa()
    beneficiary = pre.fund_eoa(amount=1)
    runtime = Op.SELFDESTRUCT(beneficiary)
    initcode = Initcode(deploy_code=runtime)
    factory_code = Op.SSTORE(SLOT_CHILD, calldata_create(initcode)) + Op.STOP
    factory = pre.deploy_contract(code=factory_code)
    child = compute_create_address(address=factory, nonce=1)
    destroy_and_revert = Op.POP(
        Op.CALL(gas=Op.GAS, address=child, address_warm=True)
    ) + Op.REVERT(0, 0)

    if reversion == "reverted_frame":
        destroyer_code = destroy_and_revert
        destroyer_run = destroyer_code + runtime
        outcome = FrameOutcome.REVERT
    elif reversion == "reverted_call":
        middle = pre.deploy_contract(code=destroy_and_revert)
        destroyer_code = Op.POP(Op.CALL(gas=Op.GAS, address=middle)) + Op.STOP
        destroyer_run = destroyer_code + destroy_and_revert + runtime
        outcome = FrameOutcome.SUCCESS
    else:
        raise ValueError(f"unknown reversion: {reversion}")
    destroyer = pre.deploy_contract(code=destroyer_code)

    tx = Transaction(
        sender=sender,
        frames=[
            Frame.verify(),
            Frame.default(
                target=factory,
                data=bytes(initcode),
                gas_limit=FRAME_GAS,
                code=factory_code + initcode,
            ),
            Frame.default(
                target=destroyer,
                gas_limit=FRAME_GAS,
                code=destroyer_run,
                outcome=outcome,
            ),
        ],
    ).resolve_frames(fork)
    settlement = expect_refill(tx, fork, 0)

    state_test(
        pre=pre,
        tx=tx,
        post={
            sender: Account(nonce=1),
            child: Account(nonce=1, code=runtime),
            beneficiary: Account(balance=1),
        },
        blockchain_test_header_verify=header(settlement),
    )


def test_frame_refill_payer_at_funded_address(
    state_test: StateTestFiller,
    pre: Alloc,
    fork: Fork,
) -> None:
    """
    Refill only the code of a sender deployed at a funded address that
    pays for its transaction and then destroys itself.

    The address had a leaf at the start of the transaction, so no
    account charge was paid. The sender keeps the payer refund as a
    balance-only account.
    """
    beneficiary = pre.fund_eoa(amount=1)
    destroy = Op.SELFDESTRUCT(beneficiary)
    code = Conditional(
        condition=Op.CALLDATASIZE, if_true=destroy, if_false=APPROVE_ALL
    )
    initcode = Initcode(deploy_code=code)
    factory = fork.deterministic_factory_contract_address()
    assert factory is not None
    sender = compute_create2_address(factory, SALT, initcode)
    pre.fund_address(sender, SENDER_FUNDS)

    tx = Transaction(
        sender=sender,
        nonce=0,
        frames=[
            Frame.default(
                target=factory,
                data=bytes(SALT) + bytes(initcode),
                gas_limit=FRAME_GAS,
                state_gas_limit=DEPLOY_STATE_GAS,
                code=deterministic_deployment(initcode, account_new=False)
                + initcode,
            ),
            Frame.verify(
                code=conditional_run(
                    condition=Op.CALLDATASIZE,
                    branch=APPROVE_ALL,
                    taken=False,
                )
            ),
            Frame.sender(
                target=sender,
                data=b"\x01",
                code=conditional_run(
                    condition=Op.CALLDATASIZE, branch=destroy, taken=True
                ),
            ),
        ],
    ).resolve_frames(fork)
    # The sender existed and is the payer: only its code is refilled.
    settlement = expect_refill(
        tx,
        fork,
        selfdestruct_refill(
            fork, code_size=len(code), existed=True, fee_recipient=True
        ),
    )
    assert tx.frames is not None
    max_cost = fee_budget(fork, sender, tx.frames).max_cost
    payer_refund = max_cost - settlement.payer_gas_used() * BASE_FEE

    state_test(
        env=Environment(base_fee_per_gas=BASE_FEE),
        pre=pre,
        tx=tx,
        post={
            sender: Account(
                nonce=0, code=b"", storage={}, balance=payer_refund
            ),
            beneficiary: Account(balance=1 + SENDER_FUNDS - max_cost),
        },
        blockchain_test_header_verify=header(settlement),
    )


def test_frame_refill_payer_created_without_leaf(
    state_test: StateTestFiller,
    pre: Alloc,
    fork: Fork,
) -> None:
    """
    Refill only the code of a sender created from no leaf, which pays for
    its transaction and then destroys itself.

    The payer refund arrives after the refill is computed and keeps the
    sender's leaf, so the payer gets no account refill.
    """
    beneficiary = pre.fund_eoa(amount=1)
    destroy = Op.SELFDESTRUCT(beneficiary)
    code = Conditional(
        condition=Op.CALLDATASIZE, if_true=destroy, if_false=APPROVE_ALL
    )
    initcode = Initcode(deploy_code=code)
    helper_code = (
        Op.POP(calldata_create(initcode, opcode=Op.CREATE2, value=ENDOWMENT))
        + Op.STOP
    )
    helper = pre.deploy_contract(code=helper_code, balance=2 * ENDOWMENT)
    sender = compute_create2_address(helper, SALT, initcode)

    tx = Transaction(
        sender=sender,
        nonce=0,
        frames=[
            Frame.default(
                target=helper,
                data=bytes(initcode),
                gas_limit=FRAME_GAS,
                state_gas_limit=DEPLOY_STATE_GAS,
                code=helper_code + initcode,
            ),
            Frame.verify(
                code=conditional_run(
                    condition=Op.CALLDATASIZE,
                    branch=APPROVE_ALL,
                    taken=False,
                )
            ),
            Frame.sender(
                target=sender,
                data=b"\x01",
                code=conditional_run(
                    condition=Op.CALLDATASIZE, branch=destroy, taken=True
                ),
            ),
        ],
    ).resolve_frames(fork)
    settlement = expect_refill(
        tx,
        fork,
        selfdestruct_refill(fork, code_size=len(code), fee_recipient=True),
    )
    assert tx.frames is not None
    max_cost = fee_budget(fork, sender, tx.frames).max_cost
    payer_refund = max_cost - settlement.payer_gas_used() * BASE_FEE

    state_test(
        env=Environment(base_fee_per_gas=BASE_FEE),
        pre=pre,
        tx=tx,
        post={
            sender: Account(
                nonce=0, code=b"", storage={}, balance=payer_refund
            ),
            beneficiary: Account(balance=1 + ENDOWMENT - max_cost),
        },
        blockchain_test_header_verify=header(settlement),
    )


def test_frame_refill_replay_sender(
    blockchain_test: BlockchainTestFiller,
    pre: Alloc,
    fork: Fork,
) -> None:
    """
    Refill the sender that a sponsored transaction deploys and destroys,
    in each of two blocks that include the same transaction.

    The payer is a separate account, so the sender's account charge and
    code are refilled in both blocks, and the payer receives the saving.
    """
    owner = EOA(key=OWNER_KEY)
    beneficiary = pre.fund_eoa(amount=1)
    claim = Op.HASCLAIM(
        Spec8141.SECP256K1_VERIFIER,
        int.from_bytes(bytes(owner), "big"),
        Op.TXPARAM(Spec8141.TXPARAM_SIG_HASH),
    )
    approve_execution = Op.APPROVE(0, 0, Spec8141.APPROVE_EXECUTION)
    approve = Conditional(
        condition=claim, if_true=approve_execution, if_false=Op.REVERT(0, 0)
    )
    destroy = Op.SELFDESTRUCT(beneficiary)
    code = Conditional(
        condition=Op.CALLDATASIZE, if_true=destroy, if_false=approve
    )
    initcode = Initcode(deploy_code=code)
    factory = fork.deterministic_factory_contract_address()
    assert factory is not None
    sender = compute_create2_address(factory, SALT, initcode)
    counter = pre.deploy_contract(
        Op.SSTORE(SLOT_COUNT, Op.ADD(Op.SLOAD(SLOT_COUNT), 1)) + Op.STOP
    )
    payer = pre.fund_eoa()

    def inclusion(count_before: int) -> Transaction:
        """
        Return the transaction as included when the counter holds
        `count_before`.
        """
        count = Op.SSTORE(
            SLOT_COUNT,
            Op.ADD(Op.SLOAD(SLOT_COUNT), 1),
            key_warm=True,
            original_value=count_before,
            new_value=count_before + 1,
        )
        return Transaction(
            sender=sender,
            nonce=0,
            frames=[
                Frame.proof(owner),
                Frame.proof(payer),
                Frame.default(
                    target=factory,
                    data=bytes(SALT) + bytes(initcode),
                    gas_limit=FRAME_GAS,
                    state_gas_limit=DEPLOY_STATE_GAS,
                    code=deterministic_deployment(initcode, account_new=True)
                    + initcode,
                ),
                Frame.verify(
                    flags=Spec8141.APPROVE_EXECUTION,
                    code=conditional_run(
                        condition=Op.CALLDATASIZE,
                        branch=conditional_run(
                            condition=claim,
                            branch=approve_execution,
                            taken=True,
                        ),
                        taken=False,
                    ),
                ),
                Frame.verify(flags=Spec8141.APPROVE_PAYMENT, target=payer),
                Frame.sender(target=counter, code=count + Op.STOP),
                Frame.sender(
                    target=sender,
                    data=b"\x01",
                    code=conditional_run(
                        condition=Op.CALLDATASIZE, branch=destroy, taken=True
                    ),
                ),
            ],
        ).resolve_frames(fork, payer=payer)

    refill = selfdestruct_refill(fork, code_size=len(code))
    first = inclusion(0)
    second = inclusion(1)
    first_settlement = expect_refill(first, fork, refill)
    second_settlement = expect_refill(second, fork, refill)
    gas_used = (
        first_settlement.payer_gas_used() + second_settlement.payer_gas_used()
    )

    blockchain_test(
        genesis_environment=Environment(base_fee_per_gas=BASE_FEE),
        pre=pre,
        blocks=[
            Block(txs=[first], header_verify=header(first_settlement)),
            Block(txs=[second], header_verify=header(second_settlement)),
        ],
        post={
            sender: Account.NONEXISTENT,
            counter: Account(storage={SLOT_COUNT: 2}),
            payer: Account(balance_change=-gas_used * BASE_FEE),
        },
    )


def test_frame_refill_frameparam_reads_gross(
    state_test: StateTestFiller,
    pre: Alloc,
    fork: Fork,
) -> None:
    """
    Read the state gas of the creating frame after the destruction.

    The destroying frame's pool gains nothing from the `SELFDESTRUCT`,
    and `FRAMEPARAM` returns the gross state gas of the creating and the
    destroying frames, in the destroying frame and in a later frame.
    """
    sender = pre.fund_eoa()
    beneficiary = pre.fund_eoa(amount=1)
    runtime = Op.SELFDESTRUCT(beneficiary)
    initcode = Initcode(deploy_code=runtime)
    factory_code = Op.POP(calldata_create(initcode)) + Op.STOP
    factory = pre.deploy_contract(code=factory_code)
    child = compute_create_address(address=factory, nonce=1)

    creator_used = Op.FRAMEPARAM(
        CREATING_FRAME, Spec8141.FRAMEPARAM_STATE_GAS_USED
    )
    destroyer_used = Op.FRAMEPARAM(
        CREATING_FRAME + 1, Spec8141.FRAMEPARAM_STATE_GAS_USED
    )
    destroyer_code = (
        Op.POP(Op.CALL(gas=Op.GAS, address=child, address_warm=True))
        + Op.SSTORE(SLOT_POOL, Op.TXPARAM(Spec8141.TXPARAM_STATE_GAS_LEFT))
        + Op.SSTORE(SLOT_CREATOR_USED, creator_used)
        + Op.STOP
    )
    destroyer = pre.deploy_contract(code=destroyer_code)
    observer_code = (
        Op.SSTORE(SLOT_CREATOR_USED, creator_used)
        + Op.SSTORE(SLOT_DESTROYER_USED, destroyer_used)
        + Op.STOP
    )
    observer = pre.deploy_contract(code=observer_code)

    tx = Transaction(
        sender=sender,
        frames=[
            Frame.verify(),
            Frame.default(
                target=factory,
                data=bytes(initcode),
                gas_limit=FRAME_GAS,
                code=factory_code + initcode,
            ),
            Frame.default(
                target=destroyer,
                gas_limit=FRAME_GAS,
                code=destroyer_code + runtime,
            ),
            Frame.default(
                target=observer, gas_limit=FRAME_GAS, code=observer_code
            ),
        ],
    ).resolve_frames(fork)
    assert tx.frames is not None
    creating_frame = tx.frames[CREATING_FRAME]
    destroying_frame = tx.frames[CREATING_FRAME + 1]
    refill = selfdestruct_refill(fork, code_size=len(runtime))
    # The creating frame paid exactly the account and code charges that
    # the refill returns.
    assert creating_frame.code_state_gas(fork) == refill
    settlement = expect_refill(tx, fork, refill)

    state_test(
        pre=pre,
        tx=tx,
        post={
            sender: Account(nonce=1),
            child: Account.NONEXISTENT,
            destroyer: Account(
                storage={
                    SLOT_POOL: destroying_frame.state_gas_limit,
                    SLOT_CREATOR_USED: refill,
                }
            ),
            observer: Account(
                storage={
                    SLOT_CREATOR_USED: refill,
                    SLOT_DESTROYER_USED: destroying_frame.code_state_gas(fork),
                }
            ),
        },
        blockchain_test_header_verify=header(settlement),
    )


@pytest.mark.parametrize(
    "last_frame",
    [
        pytest.param(True, id="last_frame"),
        pytest.param(False, id="frame_before_last"),
    ],
)
def test_frame_refill_creation_in_last_frame(
    state_test: StateTestFiller,
    pre: Alloc,
    fork: Fork,
    last_frame: bool,
) -> None:
    """
    Refill a contract that one frame creates and destroys, with the frame
    last or followed by another frame.

    The frame records its pool after the destruction: the pool gains
    nothing. Its receipt keeps the gross state gas in both positions, and
    the refill reaches only the settlement.
    """
    sender = pre.fund_eoa()
    beneficiary = pre.fund_eoa(amount=1)
    runtime = Op.SELFDESTRUCT(beneficiary)
    initcode = Initcode(deploy_code=runtime)
    create_and_destroy = Op.SSTORE(
        SLOT_CHILD, calldata_create(initcode)
    ) + Op.POP(
        Op.CALL(
            gas=Op.GAS,
            address=Op.SLOAD(SLOT_CHILD, key_warm=True),
            address_warm=True,
        )
    )
    factory_code = (
        create_and_destroy
        + Op.SSTORE(SLOT_POOL, Op.TXPARAM(Spec8141.TXPARAM_STATE_GAS_LEFT))
        + Op.STOP
    )
    factory = pre.deploy_contract(code=factory_code)
    child = compute_create_address(address=factory, nonce=1)
    observer_code = (
        Op.SSTORE(
            SLOT_CREATOR_USED,
            Op.FRAMEPARAM(CREATING_FRAME, Spec8141.FRAMEPARAM_STATE_GAS_USED),
        )
        + Op.STOP
    )
    observer = pre.deploy_contract(code=observer_code)

    # The pool when the frame records it: the account, code and slot
    # charges are paid, the recording write is not yet.
    paid_before_record = (create_and_destroy + initcode + runtime).state_cost(
        fork
    )
    frames = [
        Frame.verify(),
        Frame.default(
            target=factory,
            data=bytes(initcode),
            gas_limit=FRAME_GAS,
            state_gas_limit=FRAME_GAS,
            code=factory_code + initcode + runtime,
        ),
    ]
    post: Dict[Address, Account | None] = {
        sender: Account(nonce=1),
        child: Account.NONEXISTENT,
    }
    if not last_frame:
        frames.append(
            Frame.default(
                target=observer, gas_limit=FRAME_GAS, code=observer_code
            )
        )
    tx = Transaction(sender=sender, frames=frames).resolve_frames(fork)
    assert tx.frames is not None
    creating_frame = tx.frames[CREATING_FRAME]
    post[factory] = Account(
        storage={
            SLOT_CHILD: child,
            SLOT_POOL: creating_frame.state_gas_limit - paid_before_record,
        }
    )
    if not last_frame:
        post[observer] = Account(
            storage={SLOT_CREATOR_USED: creating_frame.code_state_gas(fork)}
        )
    settlement = expect_refill(
        tx, fork, selfdestruct_refill(fork, code_size=len(runtime))
    )

    state_test(
        pre=pre,
        tx=tx,
        post=post,
        blockchain_test_header_verify=header(settlement),
    )


@pytest.mark.parametrize(
    "destroy",
    [
        pytest.param(
            True, id="selfdestruct", marks=pytest.mark.exception_test
        ),
        pytest.param(False, id="balance_read"),
    ],
)
def test_frame_selfdestruct_in_verify_invalid(
    state_test: StateTestFiller,
    pre: Alloc,
    fork: Fork,
    destroy: bool,
) -> None:
    """
    Reject a transaction whose sender, created in the transaction, runs
    `SELFDESTRUCT` in a `VERIFY` frame.

    The frame runs as a static call, so `SELFDESTRUCT` halts it and the
    transaction is invalid: an account cannot enter the deletion set
    from a `VERIFY` frame. In the control case the code reads a balance
    instead, and the transaction is valid.
    """
    beneficiary = pre.fund_eoa(amount=1)
    if destroy:
        operation = Op.SELFDESTRUCT(beneficiary)
    else:
        operation = Op.POP(Op.BALANCE(beneficiary))
    # The frame supplies calldata; the self-call, which approves and
    # returns, supplies none.
    code = Conditional(
        condition=Op.CALLDATASIZE,
        if_true=Op.POP(Op.CALL(gas=Op.GAS, address=Op.ADDRESS))
        + operation
        + Op.STOP,
        if_false=APPROVE_ALL,
    )
    initcode = Initcode(deploy_code=code)
    factory = fork.deterministic_factory_contract_address()
    assert factory is not None
    sender = compute_create2_address(factory, SALT, initcode)
    pre.fund_address(sender, SENDER_FUNDS)

    tx = Transaction(
        sender=sender,
        nonce=0,
        frames=[
            Frame.default(
                target=factory,
                data=bytes(SALT) + bytes(initcode),
                gas_limit=FRAME_GAS,
                state_gas_limit=DEPLOY_STATE_GAS,
                pin_gas=False,
                state_gas_used=fork.code_deposit_state_gas(
                    code_size=len(code)
                ),
            ),
            Frame.verify(data=b"\x01", gas_limit=FRAME_GAS, pin_gas=False),
        ],
        error=(
            TransactionException.TYPE_6_INVALID_FRAME_EXECUTION
            if destroy
            else None
        ),
    ).resolve_frames(fork)

    if destroy:
        post = {
            sender: Account(nonce=0, code=b"", balance=SENDER_FUNDS),
            beneficiary: Account(balance=1),
        }
    else:
        post = {sender: Account(nonce=2, code=code)}
    state_test(pre=pre, tx=tx, post=post)


@pytest.mark.parametrize(
    "destroyed_in",
    [
        pytest.param("initcode", id="initcode_selfdestruct"),
        pytest.param("runtime", id="runtime_selfdestruct"),
    ],
)
def test_frame_refill_value_call_then_create2(
    state_test: StateTestFiller,
    pre: Alloc,
    fork: Fork,
    destroyed_in: str,
) -> None:
    """
    Refill the account charge of a value transfer in the same frame that
    deploys a contract at the funded address and destroys it.

    The value `CALL` pays the leaf, `CREATE2` at the funded address
    charges no account, and the contract sends the value on and destroys
    itself, in its initcode or from its deployed code.
    """
    sender = pre.fund_eoa()
    beneficiary = pre.fund_eoa(amount=1)
    destroy = Op.SELFDESTRUCT(beneficiary)
    initcode: Bytecode
    # The factory's call that runs the deployed code, and that code.
    call_child: Bytecode
    child_run: Bytecode
    if destroyed_in == "initcode":
        initcode = destroy
        code_size = 0
        call_child = Bytecode()
        child_run = Bytecode()
    elif destroyed_in == "runtime":
        initcode = Initcode(deploy_code=destroy)
        code_size = len(destroy)
        call_child = Op.POP(
            Op.CALL(
                gas=Op.GAS,
                address=Op.SLOAD(SLOT_CHILD, key_warm=True),
                address_warm=True,
            )
        )
        child_run = destroy
    else:
        raise ValueError(f"unknown destruction: {destroyed_in}")

    # The frame data holds the child's address, then its initcode.
    size = len(initcode)
    initcode_size = Op.SUB(Op.CALLDATASIZE, 32)
    factory_code = (
        Op.POP(
            Op.CALL(
                gas=Op.GAS,
                address=Op.CALLDATALOAD(0),
                value=1,
                value_transfer=True,
                account_new=True,
            )
        )
        + Op.CALLDATACOPY(
            0, 32, initcode_size, data_size=size, new_memory_size=size
        )
        + Op.SSTORE(
            SLOT_CHILD,
            Op.CREATE2(
                0,
                0,
                initcode_size,
                SALT,
                init_code_size=size,
                account_new=False,
            ),
        )
        + call_child
        + Op.STOP
    )
    factory = pre.deploy_contract(code=factory_code, balance=1)
    child = compute_create2_address(factory, SALT, initcode)
    frame_run = factory_code + initcode + child_run

    tx = Transaction(
        sender=sender,
        frames=[
            Frame.verify(),
            # The empty callee of the value transfer returns the stipend.
            Frame.default(
                target=factory,
                data=bytes(child).rjust(32, b"\x00") + bytes(initcode),
                gas_limit=FRAME_GAS,
                code=frame_run,
                execution_gas=frame_run.execution_cost(fork)
                - fork.call_value_stipend(),
            ),
        ],
    ).resolve_frames(fork)
    settlement = expect_refill(
        tx, fork, selfdestruct_refill(fork, code_size=code_size)
    )

    state_test(
        pre=pre,
        tx=tx,
        post={
            sender: Account(nonce=1),
            child: Account.NONEXISTENT,
            factory: Account(balance=0, storage={SLOT_CHILD: child}),
            beneficiary: Account(balance=2),
        },
        blockchain_test_header_verify=header(settlement),
    )


def test_frame_refill_with_cross_frame_sstore_refill(
    state_test: StateTestFiller,
    pre: Alloc,
    fork: Fork,
) -> None:
    """
    Refill a destroyed contract next to a cross-frame `SSTORE` refill.

    The creating frame also creates a slot in a worker contract. A later
    frame clears that slot, which lowers the creating frame's receipt by
    the slot charge, and then destroys the contract. The receipt keeps
    the account and code charges, and the refill returns them at
    settlement, so the transaction's state gas is zero.
    """
    sender = pre.fund_eoa()
    beneficiary = pre.fund_eoa(amount=1)
    runtime = Op.SELFDESTRUCT(beneficiary)
    initcode = Initcode(deploy_code=runtime)
    # The worker writes one when called without calldata, zero with.
    worker = pre.deploy_contract(
        code=Op.SSTORE(SLOT_WORKER, Op.ISZERO(Op.CALLDATASIZE)) + Op.STOP
    )
    write = Op.SSTORE(SLOT_WORKER, Op.ISZERO(Op.CALLDATASIZE)) + Op.STOP
    clear = (
        Op.SSTORE(
            SLOT_WORKER,
            Op.ISZERO(Op.CALLDATASIZE),
            key_warm=True,
            original_value=0,
            current_value=1,
            new_value=0,
        )
        + Op.STOP
    )
    factory_code = (
        Op.POP(calldata_create(initcode))
        + Op.POP(Op.CALL(gas=Op.GAS, address=worker))
        + Op.STOP
    )
    factory = pre.deploy_contract(code=factory_code)
    child = compute_create_address(address=factory, nonce=1)
    destroyer_code = (
        Op.POP(
            Op.CALL(
                gas=Op.GAS,
                address=worker,
                args_offset=0,
                args_size=1,
                address_warm=True,
                new_memory_size=1,
            )
        )
        + Op.POP(Op.CALL(gas=Op.GAS, address=child, address_warm=True))
        + Op.STOP
    )
    destroyer = pre.deploy_contract(code=destroyer_code)
    refill = selfdestruct_refill(fork, code_size=len(runtime))

    tx = Transaction(
        sender=sender,
        frames=[
            Frame.verify(),
            # The later clear returned the slot charge to this receipt;
            # the account and code charges stay in it.
            Frame.default(
                target=factory,
                data=bytes(initcode),
                gas_limit=FRAME_GAS,
                code=factory_code + initcode + write,
                state_gas_used=refill,
            ),
            # The clear credits the creating frame, not this one.
            Frame.default(
                target=destroyer,
                gas_limit=FRAME_GAS,
                code=destroyer_code + clear + runtime,
                state_gas_used=0,
            ),
        ],
    ).resolve_frames(fork)
    # The clear also earns an execution refund, which the cap may cut.
    execution_refund = clear.refund(fork) - clear.state_refund(fork)
    settlement = expect_refill(tx, fork, refill, refund=execution_refund)
    assert settlement.state_gas == 0

    state_test(
        pre=pre,
        tx=tx,
        post={
            sender: Account(nonce=1),
            child: Account.NONEXISTENT,
            worker: Account(storage={SLOT_WORKER: 0}),
        },
        blockchain_test_header_verify=header(settlement),
    )
