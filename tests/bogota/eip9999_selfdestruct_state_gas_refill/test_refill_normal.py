"""
Test the EIP-XXXX state gas refill in transactions that are not frame
transactions.

At the end of a transaction, each contract that the transaction created
and marked for deletion with SELFDESTRUCT gets back the state gas of its
code deposit. It also gets back the state gas of its account leaf when the
leaf did not exist at the start of the transaction, its balance is zero
when execution ends, and it is neither the coinbase nor the gas refund
recipient. Storage state gas is not refilled.

The number 9999 in `valid_from("EIP9999")` is a placeholder until the EIP
number is assigned.
"""

import pytest
from execution_testing import (
    Account,
    Address,
    Alloc,
    AuthorizationTuple,
    Block,
    BlockchainTestFiller,
    Bytecode,
    Environment,
    Fork,
    Hash,
    Header,
    Initcode,
    Op,
    RecipientType,
    StateTestFiller,
    Storage,
    Tip,
    Transaction,
    TransactionReceipt,
    compute_create_address,
    create_op,
)
from execution_testing import (
    Macros as Om,
)

from ...amsterdam.eip8037_state_creation_gas_cost_increase.spec import (
    init_code_at_high_bytes,
)
from ...prague.eip7702_set_code_tx.spec import Spec as Spec7702
from .spec import ref_spec_9999

REFERENCE_SPEC_GIT_PATH = ref_spec_9999.git_path
REFERENCE_SPEC_VERSION = ref_spec_9999.version

# 9999 is a placeholder EIP number until the number is assigned.
pytestmark = pytest.mark.valid_from("EIP9999")

HALTING_CALL_GAS = 300_000
"""Gas given to a call that halts; a halting call consumes all of it."""


def intrinsic_and_floor(
    fork: Fork,
    *,
    data: bytes | Bytecode = b"",
    contract_creation: bool = False,
    sends_value: bool = False,
    recipient_type: RecipientType = RecipientType.CONTRACT,
) -> tuple[int, int]:
    """
    Return the execution gas a transaction pays before its code runs, and
    its calldata floor.
    """
    intrinsic = fork.transaction_intrinsic_cost_calculator()(
        calldata=data,
        contract_creation=contract_creation,
        sends_value=sends_value,
        recipient_type=recipient_type,
        return_cost_deducted_prior_execution=True,
    ) + fork.transaction_top_frame_execution_gas(
        contract_creation=contract_creation,
        sends_value=sends_value,
        recipient_type=recipient_type,
    )
    floor = fork.transaction_data_floor_cost_calculator()(
        data=data,
        contract_creation=contract_creation,
        sends_value=sends_value,
        recipient_type=recipient_type,
    )
    return intrinsic, floor


def expected_gas_used(
    fork: Fork,
    *,
    execution: int,
    state: int,
    refill: int,
    refund_counter: int = 0,
    floor: int = 0,
) -> tuple[int, int]:
    """
    Return the header `gas_used` of a block that holds only this
    transaction, and the `cumulative_gas_used` of its receipt.

    `execution` is the execution gas before refunds, `state` the state gas
    charged and not undone during execution, and `refill` the state gas
    refilled at the end of the transaction. The refill lowers the gas used
    before refunds, and with it the refund cap. It does not change the
    block execution gas.
    """
    assert 0 <= refill <= state, "the refill never exceeds the state gas"
    gas_before_refund = execution + state - refill
    refund = min(
        gas_before_refund // fork.max_refund_quotient(), refund_counter
    )
    receipt_gas_used = max(gas_before_refund - refund, floor)
    header_gas_used = max(execution, floor, state - refill)
    return header_gas_used, receipt_gas_used


def calldata_factory_code(
    create_opcode: Op, initcode_size: int, *, call_created: bool
) -> Bytecode:
    """
    Return factory code that creates a contract from the initcode in the
    calldata and, when `call_created` is set, calls the new contract once.
    """
    create = create_op(
        create_opcode, size=Op.CALLDATASIZE, init_code_size=initcode_size
    )
    code = Op.CALLDATACOPY(
        0,
        0,
        Op.CALLDATASIZE,
        data_size=initcode_size,
        new_memory_size=initcode_size,
    )
    if call_created:
        # The created address is warm.
        return code + Op.POP(
            Op.CALL(gas=Op.GAS, address=create, address_warm=True)
        )
    return code + Op.POP(create)


@pytest.mark.parametrize("beneficiary_kind", ["self", "existing"])
@pytest.mark.with_all_create_opcodes()
def test_refill_initcode_selfdestruct(
    state_test: StateTestFiller,
    pre: Alloc,
    fork: Fork,
    create_opcode: Op,
    beneficiary_kind: str,
) -> None:
    """
    Refill the new-account state gas of a contract whose initcode runs
    SELFDESTRUCT.

    The initcode deposits no code, so the account part is the whole refill
    and the transaction ends with no state gas.
    """
    if beneficiary_kind == "self":
        initcode = Op.SELFDESTRUCT(
            Op.ADDRESS, address_warm=True, self_destructed_account=True
        )
    elif beneficiary_kind == "existing":
        initcode = Op.SELFDESTRUCT(
            pre.deploy_contract(code=Op.STOP), self_destructed_account=True
        )
    else:
        raise ValueError(f"unknown beneficiary kind: {beneficiary_kind}")
    mstore_value, size = init_code_at_high_bytes(initcode)
    factory_code = Op.MSTORE(0, mstore_value, new_memory_size=32) + Op.POP(
        create_op(create_opcode, size=size, init_code_size=size)
    )
    factory = pre.deploy_contract(code=factory_code)
    created = compute_create_address(
        address=factory, nonce=1, initcode=initcode, opcode=create_opcode
    )

    intrinsic, floor = intrinsic_and_floor(fork)
    header_gas_used, receipt_gas_used = expected_gas_used(
        fork,
        execution=intrinsic
        + factory_code.execution_cost(fork)
        + initcode.execution_cost(fork),
        state=factory_code.state_cost(fork) + initcode.state_cost(fork),
        refill=initcode.state_refund(fork),
        floor=floor,
    )
    tx = Transaction(
        to=factory,
        sender=pre.fund_eoa(),
        expected_receipt=TransactionReceipt(
            cumulative_gas_used=receipt_gas_used
        ),
    )
    state_test(
        pre=pre,
        post={created: Account.NONEXISTENT, factory: Account(nonce=2)},
        tx=tx,
        blockchain_test_header_verify=Header(gas_used=header_gas_used),
    )


@pytest.mark.parametrize("deposit", ["selfdestruct_only", "padded_to_100"])
@pytest.mark.with_all_create_opcodes()
def test_refill_code_then_destroy(
    state_test: StateTestFiller,
    pre: Alloc,
    fork: Fork,
    create_opcode: Op,
    deposit: str,
) -> None:
    """
    Refill the new-account and code-deposit state gas of a contract that
    a later call destroys.

    The refill equals all state gas the transaction charged, so the block
    state gas is zero.
    """
    beneficiary = pre.deploy_contract(code=Op.STOP)
    runtime = Op.SELFDESTRUCT(beneficiary)
    if deposit == "selfdestruct_only":
        code_size = len(runtime)
    elif deposit == "padded_to_100":
        code_size = 100
    else:
        raise ValueError(f"unknown deposit: {deposit}")
    selfdestruct = Op.SELFDESTRUCT(
        beneficiary,
        self_destructed_account=True,
        self_destructed_account_code_deposit=code_size,
    )
    initcode = Initcode(deploy_code=bytes(runtime).ljust(code_size, b"\0"))
    factory_code = calldata_factory_code(
        create_opcode, len(initcode), call_created=True
    )
    factory = pre.deploy_contract(code=factory_code)
    created = compute_create_address(
        address=factory, nonce=1, initcode=initcode, opcode=create_opcode
    )

    intrinsic, floor = intrinsic_and_floor(fork, data=initcode)
    header_gas_used, receipt_gas_used = expected_gas_used(
        fork,
        execution=intrinsic
        + factory_code.execution_cost(fork)
        + initcode.execution_cost(fork)
        + selfdestruct.execution_cost(fork),
        state=factory_code.state_cost(fork) + initcode.state_cost(fork),
        refill=selfdestruct.state_refund(fork),
        floor=floor,
    )
    tx = Transaction(
        to=factory,
        data=initcode,
        sender=pre.fund_eoa(),
        expected_receipt=TransactionReceipt(
            cumulative_gas_used=receipt_gas_used
        ),
    )
    state_test(
        pre=pre,
        post={created: Account.NONEXISTENT, factory: Account(nonce=2)},
        tx=tx,
        blockchain_test_header_verify=Header(gas_used=header_gas_used),
    )


@pytest.mark.parametrize("num_slots", [1, 5])
@pytest.mark.with_all_create_opcodes()
def test_no_refill_storage(
    state_test: StateTestFiller,
    pre: Alloc,
    fork: Fork,
    create_opcode: Op,
    num_slots: int,
) -> None:
    """
    Keep the storage state gas of a contract whose initcode writes new
    slots and then runs SELFDESTRUCT.

    The account part is refilled. The block state gas is the storage
    charge alone.
    """
    initcode = Bytecode()
    for slot in range(num_slots):
        initcode += Op.SSTORE(
            slot,
            1,
            key_warm=False,
            original_value=0,
            current_value=0,
            new_value=1,
        )
    selfdestruct = Op.SELFDESTRUCT(
        Op.ADDRESS, address_warm=True, self_destructed_account=True
    )
    initcode += selfdestruct
    mstore_value, size = init_code_at_high_bytes(initcode)
    factory_code = Op.MSTORE(0, mstore_value, new_memory_size=32) + Op.POP(
        create_op(create_opcode, size=size, init_code_size=size)
    )
    factory = pre.deploy_contract(code=factory_code)
    created = compute_create_address(
        address=factory, nonce=1, initcode=initcode, opcode=create_opcode
    )

    intrinsic, floor = intrinsic_and_floor(fork)
    state = factory_code.state_cost(fork) + initcode.state_cost(fork)
    refill = selfdestruct.state_refund(fork)
    header_gas_used, receipt_gas_used = expected_gas_used(
        fork,
        execution=intrinsic
        + factory_code.execution_cost(fork)
        + initcode.execution_cost(fork),
        state=state,
        refill=refill,
        floor=floor,
    )
    tx = Transaction(
        to=factory,
        sender=pre.fund_eoa(),
        expected_receipt=TransactionReceipt(
            cumulative_gas_used=receipt_gas_used
        ),
    )
    state_test(
        pre=pre,
        post={created: Account.NONEXISTENT, factory: Account(nonce=2)},
        tx=tx,
        blockchain_test_header_verify=Header(gas_used=header_gas_used),
    )


@pytest.mark.parametrize("value_via", ["call", "selfdestruct"])
@pytest.mark.with_all_create_opcodes()
def test_refill_value_after_selfdestruct(
    state_test: StateTestFiller,
    pre: Alloc,
    fork: Fork,
    create_opcode: Op,
    value_via: str,
) -> None:
    """
    Refill only the code deposit of a destroyed contract that receives
    value after its SELFDESTRUCT.

    The balance keeps the account leaf, so the new-account state gas stays
    charged and the account ends with the balance, nonce zero and no code.
    """
    beneficiary = pre.deploy_contract(code=Op.STOP)
    selfdestruct = Op.SELFDESTRUCT(beneficiary)
    # Self-destruct when called without value; keep the value otherwise.
    jump_size = len(Op.JUMPI(0xFF, Op.CALLVALUE))
    skip_selfdestruct = Op.JUMPI(jump_size + len(selfdestruct), Op.CALLVALUE)
    assert len(skip_selfdestruct) == jump_size
    runtime = skip_selfdestruct + selfdestruct + Op.JUMPDEST
    initcode = Initcode(deploy_code=runtime)
    marked_selfdestruct = Op.SELFDESTRUCT(
        beneficiary,
        self_destructed_account=True,
        self_destructed_account_code_deposit=len(runtime),
        self_destructed_account_balance=1,
    )

    size = len(initcode)
    factory_code = Op.CALLDATACOPY(
        0, 0, Op.CALLDATASIZE, data_size=size, new_memory_size=size
    ) + Op.TSTORE(
        0,
        create_op(create_opcode, size=Op.CALLDATASIZE, init_code_size=size),
    )
    # The created address is warm.
    factory_code += Op.POP(
        Op.CALL(gas=Op.GAS, address=Op.TLOAD(0), address_warm=True)
    )
    if value_via == "call":
        factory_code += Op.POP(
            Op.CALL(
                gas=Op.GAS,
                address=Op.TLOAD(0),
                value=1,
                value_transfer=True,
                address_warm=True,
            )
        )
        # The callee runs the skip on the stipend; the rest of the
        # stipend returns to the factory.
        value_execution = (
            skip_selfdestruct.execution_cost(fork)
            + Op.JUMPDEST.execution_cost(fork)
            - fork.call_value_stipend()
        )
    elif value_via == "selfdestruct":
        # The factory existed before the transaction, so SELFDESTRUCT
        # only moves its balance.
        factory_code += Op.SELFDESTRUCT(Op.TLOAD(0), address_warm=True)
        value_execution = 0
    else:
        raise ValueError(f"unknown value_via: {value_via}")
    factory = pre.deploy_contract(code=factory_code, balance=1)
    created = compute_create_address(
        address=factory, nonce=1, initcode=initcode, opcode=create_opcode
    )

    intrinsic, floor = intrinsic_and_floor(fork, data=initcode)
    header_gas_used, receipt_gas_used = expected_gas_used(
        fork,
        execution=intrinsic
        + factory_code.execution_cost(fork)
        + initcode.execution_cost(fork)
        + skip_selfdestruct.execution_cost(fork)
        + marked_selfdestruct.execution_cost(fork)
        + value_execution,
        state=factory_code.state_cost(fork) + initcode.state_cost(fork),
        refill=marked_selfdestruct.state_refund(fork),
        floor=floor,
    )
    tx = Transaction(
        to=factory,
        data=initcode,
        sender=pre.fund_eoa(),
        expected_receipt=TransactionReceipt(
            cumulative_gas_used=receipt_gas_used
        ),
    )
    state_test(
        pre=pre,
        post={
            created: Account(balance=1, nonce=0, code=b"", storage={}),
            factory: Account(balance=0, nonce=2),
        },
        tx=tx,
        blockchain_test_header_verify=Header(gas_used=header_gas_used),
    )


@pytest.mark.with_all_create_opcodes()
def test_refill_selfdestruct_to_self_with_value(
    state_test: StateTestFiller,
    pre: Alloc,
    fork: Fork,
    create_opcode: Op,
) -> None:
    """
    Refill nothing for a contract created with value whose initcode runs
    SELFDESTRUCT to itself.

    The endowment stays, so the leaf persists and the new-account state
    gas stays charged.
    """
    initcode = Op.SELFDESTRUCT(
        Op.ADDRESS,
        address_warm=True,
        self_destructed_account=True,
        self_destructed_account_balance=1,
    )
    mstore_value, size = init_code_at_high_bytes(initcode)
    factory_code = Op.MSTORE(0, mstore_value, new_memory_size=32) + Op.POP(
        create_op(create_opcode, value=1, size=size, init_code_size=size)
    )
    factory = pre.deploy_contract(code=factory_code, balance=1)
    created = compute_create_address(
        address=factory, nonce=1, initcode=initcode, opcode=create_opcode
    )

    intrinsic, floor = intrinsic_and_floor(fork)
    header_gas_used, receipt_gas_used = expected_gas_used(
        fork,
        execution=intrinsic
        + factory_code.execution_cost(fork)
        + initcode.execution_cost(fork),
        state=factory_code.state_cost(fork) + initcode.state_cost(fork),
        refill=initcode.state_refund(fork),
        floor=floor,
    )
    tx = Transaction(
        to=factory,
        sender=pre.fund_eoa(),
        expected_receipt=TransactionReceipt(
            cumulative_gas_used=receipt_gas_used
        ),
    )
    state_test(
        pre=pre,
        post={
            created: Account(balance=1, nonce=0, code=b"", storage={}),
            factory: Account(balance=0, nonce=2),
        },
        tx=tx,
        blockchain_test_header_verify=Header(gas_used=header_gas_used),
    )


@pytest.mark.parametrize("selfdestruct_in", ["initcode", "runtime"])
@pytest.mark.with_all_create_opcodes()
def test_refill_prefunded_address(
    state_test: StateTestFiller,
    pre: Alloc,
    fork: Fork,
    create_opcode: Op,
    selfdestruct_in: str,
) -> None:
    """
    Refill only the code deposit of a contract created at an address that
    held a balance before the transaction.

    The creation pays no new-account state gas for the funded address, so
    none is refilled, although the sweep removes the leaf.
    """
    beneficiary = pre.deploy_contract(code=Op.STOP)
    if selfdestruct_in == "initcode":
        selfdestruct = Op.SELFDESTRUCT(
            beneficiary,
            self_destructed_account=True,
            self_destructed_account_existed=True,
        )
        initcode: Bytecode = selfdestruct
        call_created = False
        runtime_execution = 0
    elif selfdestruct_in == "runtime":
        runtime = Op.SELFDESTRUCT(beneficiary)
        selfdestruct = Op.SELFDESTRUCT(
            beneficiary,
            self_destructed_account=True,
            self_destructed_account_code_deposit=len(runtime),
            self_destructed_account_existed=True,
        )
        initcode = Initcode(deploy_code=runtime)
        call_created = True
        runtime_execution = selfdestruct.execution_cost(fork)
    else:
        raise ValueError(f"unknown selfdestruct_in: {selfdestruct_in}")
    factory_code = Op.CALLDATACOPY(
        0,
        0,
        Op.CALLDATASIZE,
        data_size=len(initcode),
        new_memory_size=len(initcode),
    )
    # The address holds a balance, so the creation adds no leaf.
    create = create_op(
        create_opcode,
        size=Op.CALLDATASIZE,
        init_code_size=len(initcode),
        account_new=False,
    )
    if call_created:
        factory_code += Op.POP(
            Op.CALL(gas=Op.GAS, address=create, address_warm=True)
        )
    else:
        factory_code += Op.POP(create)
    factory = pre.deploy_contract(code=factory_code)
    created = compute_create_address(
        address=factory, nonce=1, initcode=initcode, opcode=create_opcode
    )
    pre.fund_address(created, 1)

    intrinsic, floor = intrinsic_and_floor(fork, data=initcode)
    header_gas_used, receipt_gas_used = expected_gas_used(
        fork,
        execution=intrinsic
        + factory_code.execution_cost(fork)
        + initcode.execution_cost(fork)
        + runtime_execution,
        state=factory_code.state_cost(fork) + initcode.state_cost(fork),
        refill=selfdestruct.state_refund(fork),
        floor=floor,
    )
    tx = Transaction(
        to=factory,
        data=initcode,
        sender=pre.fund_eoa(),
        expected_receipt=TransactionReceipt(
            cumulative_gas_used=receipt_gas_used
        ),
    )
    state_test(
        pre=pre,
        post={
            created: Account.NONEXISTENT,
            beneficiary: Account(balance=1),
            factory: Account(nonce=2),
        },
        tx=tx,
        blockchain_test_header_verify=Header(gas_used=header_gas_used),
    )


@pytest.mark.parametrize("balance_left", [0, 1])
def test_refill_leaf_from_earlier_value_call(
    state_test: StateTestFiller,
    pre: Alloc,
    fork: Fork,
    balance_left: int,
) -> None:
    """
    Refill the new-account state gas of a leaf that a value call paid for
    before CREATE2 deployed a contract at that address.

    The refill does not depend on which operation paid for the leaf. When
    the initcode keeps the value, the leaf persists and nothing is
    refilled.
    """
    if balance_left == 0:
        initcode = Op.SELFDESTRUCT(
            pre.deploy_contract(code=Op.STOP), self_destructed_account=True
        )
    elif balance_left == 1:
        initcode = Op.SELFDESTRUCT(
            Op.ADDRESS,
            address_warm=True,
            self_destructed_account=True,
            self_destructed_account_balance=1,
        )
    else:
        raise ValueError(f"unknown balance_left: {balance_left}")
    size = len(initcode)
    # Calldata: the 32-byte target address word, then the initcode.
    factory_code = (
        Op.POP(
            Op.CALL(
                gas=100_000,
                address=Op.CALLDATALOAD(0),
                value=1,
                value_transfer=True,
                account_new=True,
            )
        )
        + Op.CALLDATACOPY(
            0,
            32,
            Op.SUB(Op.CALLDATASIZE, 32),
            data_size=size,
            new_memory_size=size,
        )
        # The value call created the leaf, so CREATE2 adds none.
        + Op.POP(
            Op.CREATE2(
                0,
                0,
                Op.SUB(Op.CALLDATASIZE, 32),
                0,
                init_code_size=size,
                account_new=False,
            )
        )
    )
    factory = pre.deploy_contract(code=factory_code, balance=10)
    target = compute_create_address(
        address=factory, salt=0, initcode=initcode, opcode=Op.CREATE2
    )
    data = Hash(target, left_padding=True) + bytes(initcode)

    intrinsic, floor = intrinsic_and_floor(fork, data=data)
    header_gas_used, receipt_gas_used = expected_gas_used(
        fork,
        # The empty callee returns the whole stipend.
        execution=intrinsic
        + factory_code.execution_cost(fork)
        - fork.call_value_stipend()
        + initcode.execution_cost(fork),
        state=factory_code.state_cost(fork) + initcode.state_cost(fork),
        refill=initcode.state_refund(fork),
        floor=floor,
    )
    tx = Transaction(
        to=factory,
        data=data,
        sender=pre.fund_eoa(),
        expected_receipt=TransactionReceipt(
            cumulative_gas_used=receipt_gas_used
        ),
    )
    if balance_left == 0:
        target_post = Account.NONEXISTENT
    else:
        target_post = Account(balance=1, nonce=0, code=b"", storage={})
    state_test(
        pre=pre,
        post={target: target_post, factory: Account(balance=9, nonce=2)},
        tx=tx,
        blockchain_test_header_verify=Header(gas_used=header_gas_used),
    )


def test_refill_leaf_from_selfdestruct_beneficiary(
    state_test: StateTestFiller,
    pre: Alloc,
    fork: Fork,
) -> None:
    """
    Refill both leaves when a destroyed contract's SELFDESTRUCT pays the
    leaf of an address where a second contract is then created and
    destroyed.

    The beneficiary charge is refilled because the beneficiary is itself
    created and destroyed in the transaction.
    """
    final_beneficiary = pre.fund_eoa(amount=1)
    # Initcode of the second contract: sweep its value onward.
    second_initcode = Op.SELFDESTRUCT(
        final_beneficiary, self_destructed_account=True
    )
    second_size = len(second_initcode)
    # A placeholder address of full width gives the initcode length; the
    # factory code does not depend on the initcode bytes.
    first_size = len(Op.SELFDESTRUCT(Address(2**160 - 1)))
    factory_code = (
        Op.CALLDATACOPY(
            0,
            0,
            Op.CALLDATASIZE,
            data_size=first_size + second_size,
            new_memory_size=first_size + second_size,
        )
        + Op.POP(Op.CREATE2(1, 0, first_size, 1, init_code_size=first_size))
        # The first contract's SELFDESTRUCT created this leaf.
        + Op.POP(
            Op.CREATE2(
                0,
                first_size,
                second_size,
                2,
                init_code_size=second_size,
                account_new=False,
            )
        )
    )
    factory = pre.deploy_contract(code=factory_code, balance=1)
    second = compute_create_address(
        address=factory, salt=2, initcode=second_initcode, opcode=Op.CREATE2
    )
    # Initcode of the first contract: send its endowment to the address
    # of the second contract, which has no leaf yet.
    first_initcode = Op.SELFDESTRUCT(
        second, account_new=True, self_destructed_account=True
    )
    assert len(first_initcode) == first_size
    first = compute_create_address(
        address=factory, salt=1, initcode=first_initcode, opcode=Op.CREATE2
    )
    data = bytes(first_initcode) + bytes(second_initcode)

    intrinsic, floor = intrinsic_and_floor(fork, data=data)
    header_gas_used, receipt_gas_used = expected_gas_used(
        fork,
        execution=intrinsic
        + factory_code.execution_cost(fork)
        + first_initcode.execution_cost(fork)
        + second_initcode.execution_cost(fork),
        state=factory_code.state_cost(fork)
        + first_initcode.state_cost(fork)
        + second_initcode.state_cost(fork),
        refill=first_initcode.state_refund(fork)
        + second_initcode.state_refund(fork),
        floor=floor,
    )
    tx = Transaction(
        to=factory,
        data=data,
        sender=pre.fund_eoa(),
        expected_receipt=TransactionReceipt(
            cumulative_gas_used=receipt_gas_used
        ),
    )
    state_test(
        pre=pre,
        post={
            first: Account.NONEXISTENT,
            second: Account.NONEXISTENT,
            final_beneficiary: Account(balance=2),
            factory: Account(balance=0, nonce=3),
        },
        tx=tx,
        blockchain_test_header_verify=Header(gas_used=header_gas_used),
    )


@pytest.mark.parametrize("creation", ["transaction", "create", "create2"])
def test_no_refill_beneficiary_not_destroyed(
    state_test: StateTestFiller,
    pre: Alloc,
    fork: Fork,
    creation: str,
) -> None:
    """
    Keep the leaf charge of a SELFDESTRUCT beneficiary that the
    transaction does not destroy.

    The created contract sends its endowment to an address without a
    leaf and is refilled its own new-account state gas. The beneficiary
    leaf persists and stays charged.
    """
    beneficiary = pre.fund_eoa(amount=0)
    initcode = Op.SELFDESTRUCT(
        beneficiary, account_new=True, self_destructed_account=True
    )
    post: dict[Address, Account | None] = {}
    if creation == "transaction":
        sender = pre.fund_eoa()
        created = compute_create_address(address=sender, nonce=0)
        intrinsic, floor = intrinsic_and_floor(
            fork, data=initcode, contract_creation=True, sends_value=True
        )
        execution = intrinsic + initcode.execution_cost(fork)
        state = fork.transaction_top_frame_state_gas(
            contract_creation=True
        ) + initcode.state_cost(fork)
        tx = Transaction(to=None, data=initcode, value=1, sender=sender)
    elif creation in ("create", "create2"):
        create_opcode = Op.CREATE if creation == "create" else Op.CREATE2
        mstore_value, size = init_code_at_high_bytes(initcode)
        factory_code = Op.MSTORE(0, mstore_value, new_memory_size=32) + Op.POP(
            create_op(create_opcode, value=1, size=size, init_code_size=size)
        )
        factory = pre.deploy_contract(code=factory_code, balance=1)
        created = compute_create_address(
            address=factory, nonce=1, initcode=initcode, opcode=create_opcode
        )
        intrinsic, floor = intrinsic_and_floor(fork)
        execution = (
            intrinsic
            + factory_code.execution_cost(fork)
            + initcode.execution_cost(fork)
        )
        state = factory_code.state_cost(fork) + initcode.state_cost(fork)
        tx = Transaction(to=factory, sender=pre.fund_eoa())
        post[factory] = Account(balance=0, nonce=2)
    else:
        raise ValueError(f"unknown creation: {creation}")

    header_gas_used, receipt_gas_used = expected_gas_used(
        fork,
        execution=execution,
        state=state,
        refill=initcode.state_refund(fork),
        floor=floor,
    )
    tx.expected_receipt = TransactionReceipt(
        cumulative_gas_used=receipt_gas_used
    )
    post[created] = Account.NONEXISTENT
    post[beneficiary] = Account(balance=1, nonce=0, code=b"")
    state_test(
        pre=pre,
        post=post,
        tx=tx,
        blockchain_test_header_verify=Header(gas_used=header_gas_used),
    )


@pytest.mark.parametrize(
    "value,beneficiary_kind",
    [
        pytest.param(0, "self", id="value_0_to_self"),
        pytest.param(0, "existing", id="value_0_to_existing"),
        pytest.param(0, "empty", id="value_0_to_empty"),
        pytest.param(1, "self", id="value_1_to_self"),
        pytest.param(1, "existing", id="value_1_to_existing"),
    ],
)
def test_refill_create_tx_initcode_selfdestruct(
    state_test: StateTestFiller,
    pre: Alloc,
    fork: Fork,
    value: int,
    beneficiary_kind: str,
) -> None:
    """
    Refill the new-account state gas of a creation transaction whose
    initcode runs SELFDESTRUCT, unless the contract keeps its endowment.
    """
    sender = pre.fund_eoa()
    created = compute_create_address(address=sender, nonce=0)
    post: dict = {}
    if beneficiary_kind == "self":
        initcode = Op.SELFDESTRUCT(
            Op.ADDRESS,
            address_warm=True,
            self_destructed_account=True,
            self_destructed_account_balance=value,
        )
        if value:
            post[created] = Account(balance=value, nonce=0, code=b"")
        else:
            post[created] = Account.NONEXISTENT
    elif beneficiary_kind == "existing":
        beneficiary = pre.deploy_contract(code=Op.STOP)
        initcode = Op.SELFDESTRUCT(beneficiary, self_destructed_account=True)
        post[created] = Account.NONEXISTENT
        post[beneficiary] = Account(balance=value)
    elif beneficiary_kind == "empty":
        assert value == 0, "a value sweep to an empty account adds a leaf"
        beneficiary = pre.fund_eoa(amount=0)
        initcode = Op.SELFDESTRUCT(beneficiary, self_destructed_account=True)
        post[created] = Account.NONEXISTENT
        post[beneficiary] = Account.NONEXISTENT
    else:
        raise ValueError(f"unknown beneficiary kind: {beneficiary_kind}")

    intrinsic, floor = intrinsic_and_floor(
        fork, data=initcode, contract_creation=True, sends_value=value > 0
    )
    header_gas_used, receipt_gas_used = expected_gas_used(
        fork,
        execution=intrinsic + initcode.execution_cost(fork),
        state=fork.transaction_top_frame_state_gas(contract_creation=True)
        + initcode.state_cost(fork),
        refill=initcode.state_refund(fork),
        floor=floor,
    )
    tx = Transaction(
        to=None,
        data=initcode,
        value=value,
        sender=sender,
        expected_receipt=TransactionReceipt(
            cumulative_gas_used=receipt_gas_used
        ),
    )
    state_test(
        pre=pre,
        post=post,
        tx=tx,
        blockchain_test_header_verify=Header(gas_used=header_gas_used),
    )


def test_refill_nested_creates(
    state_test: StateTestFiller,
    pre: Alloc,
    fork: Fork,
) -> None:
    """
    Refill both contracts when a created contract creates a child, the
    child destroys itself, and then the parent destroys itself.

    Each contract gets back its own new-account and code-deposit state
    gas, so the block state gas is zero.
    """
    beneficiary = pre.deploy_contract(code=Op.STOP)
    child_runtime = Op.SELFDESTRUCT(beneficiary)
    child_selfdestruct = Op.SELFDESTRUCT(
        beneficiary,
        self_destructed_account=True,
        self_destructed_account_code_deposit=len(child_runtime),
    )
    child_initcode = Initcode(deploy_code=child_runtime)
    template = pre.deploy_contract(code=child_initcode)

    child_size = len(child_initcode)
    parent_body = Op.EXTCODECOPY(
        template,
        0,
        0,
        child_size,
        address_warm=False,
        data_size=child_size,
        new_memory_size=child_size,
    ) + Op.POP(
        Op.CALL(
            gas=Op.GAS,
            address=Op.CREATE(0, 0, child_size, init_code_size=child_size),
            address_warm=True,
        )
    )
    # The child's SELFDESTRUCT warmed the beneficiary.
    parent_runtime = parent_body + Op.SELFDESTRUCT(
        beneficiary, address_warm=True
    )
    parent_selfdestruct = Op.SELFDESTRUCT(
        beneficiary,
        address_warm=True,
        self_destructed_account=True,
        self_destructed_account_code_deposit=len(parent_runtime),
    )
    parent_initcode = Initcode(deploy_code=parent_runtime)
    factory_code = calldata_factory_code(
        Op.CREATE2, len(parent_initcode), call_created=True
    )
    factory = pre.deploy_contract(code=factory_code)
    parent = compute_create_address(
        address=factory, salt=0, initcode=parent_initcode, opcode=Op.CREATE2
    )
    child = compute_create_address(address=parent, nonce=1)

    intrinsic, floor = intrinsic_and_floor(fork, data=parent_initcode)
    header_gas_used, receipt_gas_used = expected_gas_used(
        fork,
        execution=intrinsic
        + factory_code.execution_cost(fork)
        + parent_initcode.execution_cost(fork)
        + parent_runtime.execution_cost(fork)
        + child_initcode.execution_cost(fork)
        + child_selfdestruct.execution_cost(fork),
        state=factory_code.state_cost(fork)
        + parent_initcode.state_cost(fork)
        + parent_runtime.state_cost(fork)
        + child_initcode.state_cost(fork),
        refill=parent_selfdestruct.state_refund(fork)
        + child_selfdestruct.state_refund(fork),
        floor=floor,
    )
    tx = Transaction(
        to=factory,
        data=parent_initcode,
        sender=pre.fund_eoa(),
        expected_receipt=TransactionReceipt(
            cumulative_gas_used=receipt_gas_used
        ),
    )
    state_test(
        pre=pre,
        post={
            parent: Account.NONEXISTENT,
            child: Account.NONEXISTENT,
            factory: Account(nonce=2),
        },
        tx=tx,
        blockchain_test_header_verify=Header(gas_used=header_gas_used),
    )


def test_no_refill_creator_reverts(
    state_test: StateTestFiller,
    pre: Alloc,
    fork: Fork,
) -> None:
    """
    Refill nothing when the call that created and destroyed a contract
    reverts.

    The revert undoes the creation, its state gas and the deletion mark,
    so the block state gas is zero.
    """
    beneficiary = pre.deploy_contract(code=Op.STOP)
    selfdestruct = Op.SELFDESTRUCT(beneficiary)
    initcode = Initcode(deploy_code=selfdestruct)
    size = len(initcode)
    creator_code = calldata_factory_code(
        Op.CREATE2, size, call_created=True
    ) + Op.REVERT(0, 0)
    creator = pre.deploy_contract(code=creator_code)
    created = compute_create_address(
        address=creator, salt=0, initcode=initcode, opcode=Op.CREATE2
    )
    outer_code = Op.CALLDATACOPY(
        0, 0, Op.CALLDATASIZE, data_size=size, new_memory_size=size
    ) + Op.POP(
        Op.CALL(
            gas=Op.GAS,
            address=creator,
            args_offset=0,
            args_size=Op.CALLDATASIZE,
        )
    )
    outer = pre.deploy_contract(code=outer_code)

    intrinsic, floor = intrinsic_and_floor(fork, data=initcode)
    header_gas_used, receipt_gas_used = expected_gas_used(
        fork,
        execution=intrinsic
        + outer_code.execution_cost(fork)
        + creator_code.execution_cost(fork)
        + initcode.execution_cost(fork)
        + selfdestruct.execution_cost(fork),
        # The revert undoes every state charge of the creator.
        state=0,
        refill=0,
        floor=floor,
    )
    tx = Transaction(
        to=outer,
        data=initcode,
        sender=pre.fund_eoa(),
        expected_receipt=TransactionReceipt(
            cumulative_gas_used=receipt_gas_used
        ),
    )
    state_test(
        pre=pre,
        post={created: Account.NONEXISTENT, creator: Account(nonce=1)},
        tx=tx,
        blockchain_test_header_verify=Header(gas_used=header_gas_used),
    )


@pytest.mark.parametrize("ending", ["revert", "exceptional_halt"])
def test_no_refill_top_level_revert_or_halt(
    state_test: StateTestFiller,
    pre: Alloc,
    fork: Fork,
    ending: str,
) -> None:
    """
    Refill nothing when the top-level call frame reverts or halts after a
    contract it created ran `SELFDESTRUCT`.

    The rollback undoes the creation, its state gas and the deletion mark,
    so the deletion set is empty and the block state gas is zero.
    """
    beneficiary = pre.deploy_contract(code=Op.STOP)
    selfdestruct = Op.SELFDESTRUCT(beneficiary)
    initcode = Initcode(deploy_code=selfdestruct)
    size = len(initcode)
    create_and_destroy = calldata_factory_code(
        Op.CREATE2, size, call_created=True
    )
    if ending == "revert":
        end = Op.REVERT(0, 0)
    elif ending == "exceptional_halt":
        end = Op.INVALID
    else:
        raise ValueError(f"unknown ending: {ending}")
    top_level = pre.deploy_contract(code=create_and_destroy + end)
    created = compute_create_address(
        address=top_level, salt=0, initcode=initcode, opcode=Op.CREATE2
    )

    intrinsic, floor = intrinsic_and_floor(fork, data=initcode)
    execution = (
        intrinsic
        + create_and_destroy.execution_cost(fork)
        + initcode.execution_cost(fork)
        + selfdestruct.execution_cost(fork)
    )
    state = create_and_destroy.state_cost(fork) + initcode.state_cost(fork)
    assert state > 0, "the creation must charge state gas"
    # Slack above what the transaction needs, so the ending under test,
    # and not a gas shortage, stops it.
    gas_limit = execution + state + HALTING_CALL_GAS
    if ending == "revert":
        header_gas_used, receipt_gas_used = expected_gas_used(
            fork,
            execution=execution + end.execution_cost(fork),
            # The revert undoes every state charge of the transaction.
            state=0,
            refill=0,
            floor=floor,
        )
    elif ending == "exceptional_halt":
        # The halt consumes the whole gas limit and undoes every state
        # charge. The receipt equals the limit only if nothing is refilled.
        header_gas_used = receipt_gas_used = gas_limit
    else:
        raise ValueError(f"unknown ending: {ending}")

    tx = Transaction(
        to=top_level,
        data=initcode,
        gas_limit=gas_limit,
        sender=pre.fund_eoa(),
        expected_receipt=TransactionReceipt(
            cumulative_gas_used=receipt_gas_used
        ),
    )
    state_test(
        pre=pre,
        post={created: Account.NONEXISTENT, top_level: Account(nonce=1)},
        tx=tx,
        blockchain_test_header_verify=Header(gas_used=header_gas_used),
    )


@pytest.mark.parametrize(
    "account,call_opcode",
    [
        pytest.param("created", Op.DELEGATECALL, id="created_delegatecall"),
        pytest.param("created", Op.CALLCODE, id="created_callcode"),
        pytest.param("pre_existing", None, id="pre_existing_direct"),
        pytest.param(
            "pre_existing", Op.DELEGATECALL, id="pre_existing_delegatecall"
        ),
        pytest.param("pre_existing", Op.CALLCODE, id="pre_existing_callcode"),
    ],
)
def test_refill_delegatecall_and_callcode(
    state_test: StateTestFiller,
    pre: Alloc,
    fork: Fork,
    account: str,
    call_opcode: Op | None,
) -> None:
    """
    Refill a contract created in the transaction that runs SELFDESTRUCT
    through DELEGATECALL or CALLCODE, and refill nothing for a contract
    that existed before the transaction.

    The refill depends on the account that is marked, not on the code that
    runs SELFDESTRUCT. Storage written by the factory stays charged.
    """
    library_code = Op.SELFDESTRUCT(Op.ADDRESS, address_warm=True)
    if call_opcode is None:
        runtime = library_code
        library_execution = 0
    else:
        library = pre.deploy_contract(code=library_code)
        runtime = Op.POP(call_opcode(gas=Op.GAS, address=library)) + Op.STOP
        library_execution = library_code.execution_cost(fork)

    if account == "created":
        assert call_opcode is not None
        initcode = Initcode(deploy_code=runtime)
        size = len(initcode)
        # The slots witness that the creation and the call succeeded.
        factory_storage = Storage()
        factory_code = (
            Op.CALLDATACOPY(
                0, 0, Op.CALLDATASIZE, data_size=size, new_memory_size=size
            )
            + Op.TSTORE(
                0,
                Op.CREATE(0, 0, Op.CALLDATASIZE, init_code_size=size),
            )
            + Op.SSTORE(
                factory_storage.store_next(1, "create_returned_nonzero"),
                Op.ISZERO(Op.ISZERO(Op.TLOAD(0))),
                key_warm=False,
                original_value=0,
                current_value=0,
                new_value=1,
            )
            + Op.SSTORE(
                factory_storage.store_next(1, "call_returned_success"),
                Op.CALL(gas=Op.GAS, address=Op.TLOAD(0), address_warm=True),
                key_warm=False,
                original_value=0,
                current_value=0,
                new_value=1,
            )
        )
        factory = pre.deploy_contract(code=factory_code)
        marked = compute_create_address(address=factory, nonce=1)
        data: bytes | Bytecode = initcode
        to = factory
        execution = (
            factory_code.execution_cost(fork)
            + initcode.execution_cost(fork)
            + runtime.execution_cost(fork)
            + library_execution
        )
        state = factory_code.state_cost(fork) + initcode.state_cost(fork)
        refill = Op.SELFDESTRUCT(
            self_destructed_account=True,
            self_destructed_account_code_deposit=len(runtime),
        ).state_refund(fork)
        post = {
            marked: Account.NONEXISTENT,
            factory: Account(storage=factory_storage),
        }
    elif account == "pre_existing":
        marked = pre.deploy_contract(code=runtime)
        caller_code = Op.POP(Op.CALL(gas=Op.GAS, address=marked))
        to = pre.deploy_contract(code=caller_code)
        data = b""
        execution = (
            caller_code.execution_cost(fork)
            + runtime.execution_cost(fork)
            + library_execution
        )
        state = 0
        refill = 0
        # EIP-6780: the account is not deleted.
        post = {marked: Account(code=runtime)}
    else:
        raise ValueError(f"unknown account: {account}")

    intrinsic, floor = intrinsic_and_floor(fork, data=data)
    header_gas_used, receipt_gas_used = expected_gas_used(
        fork,
        execution=intrinsic + execution,
        state=state,
        refill=refill,
        floor=floor,
    )
    tx = Transaction(
        to=to,
        data=data,
        sender=pre.fund_eoa(),
        expected_receipt=TransactionReceipt(
            cumulative_gas_used=receipt_gas_used
        ),
    )
    state_test(
        pre=pre,
        post=post,
        tx=tx,
        blockchain_test_header_verify=Header(gas_used=header_gas_used),
    )


@pytest.mark.parametrize("delegation", ["pre_state", "same_tx"])
def test_no_refill_delegated_eoa(
    state_test: StateTestFiller,
    pre: Alloc,
    fork: Fork,
    delegation: str,
) -> None:
    """
    Refill nothing when an EIP-7702 delegated account runs SELFDESTRUCT.

    The account is not created by the transaction, so SELFDESTRUCT does
    not mark it. When an authorization of the same transaction creates
    the account leaf, that state gas stays charged.
    """
    beneficiary = pre.deploy_contract(code=Op.STOP)
    library_code = Op.SELFDESTRUCT(beneficiary)
    library = pre.deploy_contract(code=library_code)
    authorization_list = None
    if delegation == "pre_state":
        authority = pre.fund_eoa(amount=1, delegation=library)
        beneficiary_balance = 1
        top_frame_state = 0
        top_frame_execution = 0
    elif delegation == "same_tx":
        authority = pre.fund_eoa(amount=0)
        beneficiary_balance = 0
        authorization_list = [
            AuthorizationTuple(
                address=library,
                nonce=0,
                signer=authority,
                creates_account=True,
                writes_delegation=True,
            )
        ]
        top_frame_state = fork.transaction_top_frame_state_gas(
            recipient_type=RecipientType.DELEGATION_7702,
            authorizations=authorization_list,
        )
        top_frame_execution = fork.transaction_top_frame_execution_gas(
            recipient_type=RecipientType.DELEGATION_7702,
            authorizations=authorization_list,
        ) - fork.transaction_top_frame_execution_gas(
            recipient_type=RecipientType.DELEGATION_7702
        )
    else:
        raise ValueError(f"unknown delegation: {delegation}")

    intrinsic = fork.transaction_intrinsic_cost_calculator()(
        authorization_list_or_count=authorization_list,
        recipient_type=RecipientType.DELEGATION_7702,
        return_cost_deducted_prior_execution=True,
    ) + fork.transaction_top_frame_execution_gas(
        recipient_type=RecipientType.DELEGATION_7702
    )
    floor = fork.transaction_data_floor_cost_calculator()(
        data=b"", recipient_type=RecipientType.DELEGATION_7702
    )
    header_gas_used, receipt_gas_used = expected_gas_used(
        fork,
        execution=intrinsic
        + top_frame_execution
        + library_code.execution_cost(fork),
        state=top_frame_state,
        refill=0,
        floor=floor,
    )
    tx = Transaction(
        to=authority,
        authorization_list=authorization_list,
        sender=pre.fund_eoa(),
        expected_receipt=TransactionReceipt(
            cumulative_gas_used=receipt_gas_used
        ),
    )
    state_test(
        pre=pre,
        post={
            authority: Account(
                balance=0, code=Spec7702.delegation_designation(library)
            ),
            beneficiary: Account(balance=beneficiary_balance),
        },
        tx=tx,
        blockchain_test_header_verify=Header(gas_used=header_gas_used),
    )


def test_refill_double_selfdestruct(
    state_test: StateTestFiller,
    pre: Alloc,
    fork: Fork,
) -> None:
    """
    Refill a contract once when it runs SELFDESTRUCT twice.

    The deletion set holds each account once.
    """
    beneficiary = pre.deploy_contract(code=Op.STOP)
    runtime = Op.SELFDESTRUCT(beneficiary)
    first_selfdestruct = Op.SELFDESTRUCT(
        beneficiary,
        self_destructed_account=True,
        self_destructed_account_code_deposit=len(runtime),
    )
    second_selfdestruct = Op.SELFDESTRUCT(beneficiary, address_warm=True)
    initcode = Initcode(deploy_code=runtime)
    size = len(initcode)
    call_created = Op.POP(
        Op.CALL(gas=Op.GAS, address=Op.TLOAD(0), address_warm=True)
    )
    factory_code = (
        Op.CALLDATACOPY(
            0, 0, Op.CALLDATASIZE, data_size=size, new_memory_size=size
        )
        + Op.TSTORE(
            0, Op.CREATE2(0, 0, Op.CALLDATASIZE, 0, init_code_size=size)
        )
        + call_created
        + call_created
    )
    factory = pre.deploy_contract(code=factory_code)
    created = compute_create_address(
        address=factory, salt=0, initcode=initcode, opcode=Op.CREATE2
    )

    intrinsic, floor = intrinsic_and_floor(fork, data=initcode)
    header_gas_used, receipt_gas_used = expected_gas_used(
        fork,
        execution=intrinsic
        + factory_code.execution_cost(fork)
        + initcode.execution_cost(fork)
        + first_selfdestruct.execution_cost(fork)
        + second_selfdestruct.execution_cost(fork),
        state=factory_code.state_cost(fork) + initcode.state_cost(fork),
        refill=first_selfdestruct.state_refund(fork),
        floor=floor,
    )
    tx = Transaction(
        to=factory,
        data=initcode,
        sender=pre.fund_eoa(),
        expected_receipt=TransactionReceipt(
            cumulative_gas_used=receipt_gas_used
        ),
    )
    state_test(
        pre=pre,
        post={created: Account.NONEXISTENT, factory: Account(nonce=2)},
        tx=tx,
        blockchain_test_header_verify=Header(gas_used=header_gas_used),
    )


@pytest.mark.parametrize("halt", ["invalid", "out_of_gas"])
@pytest.mark.parametrize("halting_call", ["ancestor", "sibling"])
def test_no_refill_ancestor_halt_after_selfdestruct(
    state_test: StateTestFiller,
    pre: Alloc,
    fork: Fork,
    halting_call: str,
    halt: str,
) -> None:
    """
    Refill nothing when an ancestor of the destroyed contract halts after
    the SELFDESTRUCT returned, and refill in full when a sibling call
    halts.

    The ancestor's halt drops the creation and the deletion mark. A
    sibling's halt touches neither.
    """
    ending: Bytecode
    if halt == "invalid":
        ending = Op.INVALID
    elif halt == "out_of_gas":
        ending = Om.OOG
    else:
        raise ValueError(f"unknown halt: {halt}")
    beneficiary = pre.deploy_contract(code=Op.STOP)
    runtime = Op.SELFDESTRUCT(beneficiary)
    selfdestruct = Op.SELFDESTRUCT(
        beneficiary,
        self_destructed_account=True,
        self_destructed_account_code_deposit=len(runtime),
    )
    initcode = Initcode(deploy_code=runtime)
    size = len(initcode)
    creator_code = calldata_factory_code(Op.CREATE2, size, call_created=True)
    creator_execution = (
        creator_code.execution_cost(fork)
        + initcode.execution_cost(fork)
        + selfdestruct.execution_cost(fork)
    )
    assert HALTING_CALL_GAS > creator_execution, (
        "the halting call must reach the SELFDESTRUCT before it halts"
    )
    copy_calldata = Op.CALLDATACOPY(
        0, 0, Op.CALLDATASIZE, data_size=size, new_memory_size=size
    )

    if halting_call == "ancestor":
        creator = pre.deploy_contract(code=creator_code + ending)
        outer_code = copy_calldata + Op.POP(
            Op.CALL(
                gas=HALTING_CALL_GAS,
                address=creator,
                args_offset=0,
                args_size=Op.CALLDATASIZE,
            )
        )
        # The halting call consumes all the gas it receives, and its
        # rollback undoes every state charge inside it.
        execution = outer_code.execution_cost(fork) + HALTING_CALL_GAS
        state = 0
        refill = 0
        creator_post = Account(nonce=1)
    elif halting_call == "sibling":
        creator = pre.deploy_contract(code=creator_code)
        halter = pre.deploy_contract(code=ending)
        outer_code = (
            copy_calldata
            + Op.POP(
                Op.CALL(
                    gas=Op.GAS,
                    address=creator,
                    args_offset=0,
                    args_size=Op.CALLDATASIZE,
                )
            )
            + Op.POP(Op.CALL(gas=HALTING_CALL_GAS, address=halter))
        )
        execution = (
            outer_code.execution_cost(fork)
            + creator_execution
            + HALTING_CALL_GAS
        )
        state = creator_code.state_cost(fork) + initcode.state_cost(fork)
        refill = selfdestruct.state_refund(fork)
        creator_post = Account(nonce=2)
    else:
        raise ValueError(f"unknown halting_call: {halting_call}")
    outer = pre.deploy_contract(code=outer_code)
    created = compute_create_address(
        address=creator, salt=0, initcode=initcode, opcode=Op.CREATE2
    )

    intrinsic, floor = intrinsic_and_floor(fork, data=initcode)
    header_gas_used, receipt_gas_used = expected_gas_used(
        fork,
        execution=intrinsic + execution,
        state=state,
        refill=refill,
        floor=floor,
    )
    tx = Transaction(
        to=outer,
        data=initcode,
        sender=pre.fund_eoa(),
        expected_receipt=TransactionReceipt(
            cumulative_gas_used=receipt_gas_used
        ),
    )
    state_test(
        pre=pre,
        post={created: Account.NONEXISTENT, creator: creator_post},
        tx=tx,
        blockchain_test_header_verify=Header(gas_used=header_gas_used),
    )


def test_refill_after_reverted_creation_same_address(
    state_test: StateTestFiller,
    pre: Alloc,
    fork: Fork,
) -> None:
    """
    Refill a contract once when a reverted creation at the same address
    came before its successful creation.

    The initcode reverts when it receives no value. The factory first
    creates without value and then with value at the same address.
    """
    beneficiary = pre.deploy_contract(code=Op.STOP)
    runtime = Op.SELFDESTRUCT(beneficiary)
    selfdestruct = Op.SELFDESTRUCT(
        beneficiary,
        self_destructed_account=True,
        self_destructed_account_code_deposit=len(runtime),
    )
    revert = Op.REVERT(0, 0)
    jump_size = len(Op.JUMPI(0xFF, Op.CALLVALUE))
    skip_revert = Op.JUMPI(jump_size + len(revert), Op.CALLVALUE)
    assert len(skip_revert) == jump_size
    initcode = Initcode(
        deploy_code=runtime,
        initcode_prefix=skip_revert + revert + Op.JUMPDEST,
    )
    size = len(initcode)
    reverted_create = Op.CREATE2(0, 0, Op.CALLDATASIZE, 0, init_code_size=size)
    factory_code = (
        Op.CALLDATACOPY(
            0, 0, Op.CALLDATASIZE, data_size=size, new_memory_size=size
        )
        + Op.POP(reverted_create)
        + Op.POP(
            Op.CALL(
                gas=Op.GAS,
                address=Op.CREATE2(
                    1, 0, Op.CALLDATASIZE, 0, init_code_size=size
                ),
                address_warm=True,
            )
        )
    )
    factory = pre.deploy_contract(code=factory_code, balance=1)
    created = compute_create_address(
        address=factory, salt=0, initcode=initcode, opcode=Op.CREATE2
    )

    intrinsic, floor = intrinsic_and_floor(fork, data=initcode)
    reverted_initcode_execution = skip_revert.execution_cost(
        fork
    ) + revert.execution_cost(fork)
    deploying_initcode_execution = initcode.execution_cost(
        fork
    ) - revert.execution_cost(fork)
    header_gas_used, receipt_gas_used = expected_gas_used(
        fork,
        execution=intrinsic
        + factory_code.execution_cost(fork)
        + reverted_initcode_execution
        + deploying_initcode_execution
        + selfdestruct.execution_cost(fork),
        # The revert undoes the first creation's new-account state gas.
        state=factory_code.state_cost(fork)
        - reverted_create.state_cost(fork)
        + initcode.state_cost(fork),
        refill=selfdestruct.state_refund(fork),
        floor=floor,
    )
    tx = Transaction(
        to=factory,
        data=initcode,
        sender=pre.fund_eoa(),
        expected_receipt=TransactionReceipt(
            cumulative_gas_used=receipt_gas_used
        ),
    )
    state_test(
        pre=pre,
        post={
            created: Account.NONEXISTENT,
            beneficiary: Account(balance=1),
            factory: Account(balance=0, nonce=3),
        },
        tx=tx,
        blockchain_test_header_verify=Header(gas_used=header_gas_used),
    )


@pytest.mark.parametrize("code_size", ["half_max_code_size", "max_code_size"])
def test_refill_code_deposited_after_delegatecall_selfdestruct(
    state_test: StateTestFiller,
    pre: Alloc,
    fork: Fork,
    code_size: str,
) -> None:
    """
    Refill the code deposit of a contract whose initcode marks it through
    DELEGATECALL into a library that runs SELFDESTRUCT, and then returns
    its code.

    The code is deposited after the SELFDESTRUCT, and the refill uses its
    length at the end of the transaction.
    """
    if code_size == "half_max_code_size":
        deposit_size = fork.max_code_size() // 2
    elif code_size == "max_code_size":
        deposit_size = fork.max_code_size()
    else:
        raise ValueError(f"unknown code_size: {code_size}")
    beneficiary = pre.fund_eoa(amount=1)
    library_code = Op.SELFDESTRUCT(
        beneficiary,
        self_destructed_account=True,
        self_destructed_account_code_deposit=deposit_size,
    )
    library = pre.deploy_contract(code=library_code)
    initcode = (
        Op.POP(Op.DELEGATECALL(gas=Op.GAS, address=library))
        + Op.MSTORE(0, 0x1234_5678_9ABC, new_memory_size=32)
        + Op.RETURN(
            0,
            deposit_size,
            code_deposit_size=deposit_size,
            new_memory_size=deposit_size,
            old_memory_size=32,
        )
    )
    size = len(initcode)
    factory_code = (
        Op.CALLDATACOPY(
            0, 0, Op.CALLDATASIZE, data_size=size, new_memory_size=size
        )
        + Op.POP(Op.CREATE2(0, 0, size, 7, init_code_size=size))
        + Op.STOP
    )
    factory = pre.deploy_contract(code=factory_code)
    created = compute_create_address(
        address=factory, salt=7, initcode=initcode, opcode=Op.CREATE2
    )

    intrinsic, floor = intrinsic_and_floor(fork, data=initcode)
    header_gas_used, receipt_gas_used = expected_gas_used(
        fork,
        execution=intrinsic
        + factory_code.execution_cost(fork)
        + initcode.execution_cost(fork)
        + library_code.execution_cost(fork),
        state=factory_code.state_cost(fork) + initcode.state_cost(fork),
        refill=library_code.state_refund(fork),
        floor=floor,
    )
    tx = Transaction(
        to=factory,
        data=initcode,
        sender=pre.fund_eoa(),
        expected_receipt=TransactionReceipt(
            cumulative_gas_used=receipt_gas_used
        ),
    )
    state_test(
        pre=pre,
        post={
            created: Account.NONEXISTENT,
            beneficiary: Account(balance=1),
            factory: Account(nonce=2),
        },
        tx=tx,
        blockchain_test_header_verify=Header(gas_used=header_gas_used),
    )


# The oracle is the coinbase's exact priority fee for a non-frame
# transaction; a frame variant spends different gas.
@pytest.mark.frame_tx_incompatible
@pytest.mark.parametrize("priority_fee", ["positive", "zero"])
@pytest.mark.parametrize("creation", ["transaction", "create", "create2"])
def test_refill_coinbase_code_only(
    state_test: StateTestFiller,
    pre: Alloc,
    fork: Fork,
    creation: str,
    priority_fee: str,
) -> None:
    """
    Refill only the code deposit of a destroyed contract at the coinbase
    address.

    The priority fee is paid after the refill is computed and can keep the
    leaf, so the coinbase never gets the account part. With a zero
    priority fee the leaf is removed and the new-account state gas stays
    charged.
    """
    if priority_fee == "positive":
        fee_fields: dict = {}
    elif priority_fee == "zero":
        fee_fields = {"max_priority_fee_per_gas": 0, "max_fee_per_gas": 1_000}
    else:
        raise ValueError(f"unknown priority_fee: {priority_fee}")

    sender = pre.fund_eoa()
    if creation == "transaction":
        beneficiary = pre.fund_eoa(amount=1)
        initcode: Bytecode = Op.SELFDESTRUCT(
            beneficiary,
            self_destructed_account=True,
            self_destructed_account_fee_recipient=True,
        )
        created = compute_create_address(address=sender, nonce=0)
        intrinsic, floor = intrinsic_and_floor(
            fork, data=initcode, contract_creation=True
        )
        execution = intrinsic + initcode.execution_cost(fork)
        state = fork.transaction_top_frame_state_gas(
            contract_creation=True
        ) + initcode.state_cost(fork)
        refill = initcode.state_refund(fork)
        tx = Transaction(to=None, data=initcode, sender=sender, **fee_fields)
    elif creation in ("create", "create2"):
        create_opcode = Op.CREATE if creation == "create" else Op.CREATE2
        deploy_code = Op.SELFDESTRUCT(Op.ADDRESS, address_warm=True)
        selfdestruct = Op.SELFDESTRUCT(
            Op.ADDRESS,
            address_warm=True,
            self_destructed_account=True,
            self_destructed_account_code_deposit=len(deploy_code),
            self_destructed_account_fee_recipient=True,
        )
        initcode = Initcode(deploy_code=deploy_code)
        factory_code = Op.MSTORE(
            offset=0,
            value=Hash(initcode, left_padding=True),
            new_memory_size=32,
        ) + Op.CALL(
            address=create_op(
                create_opcode,
                offset=32 - len(initcode),
                size=len(initcode),
                init_code_size=len(initcode),
            ),
            # The created address is warm.
            address_warm=True,
        )
        factory = pre.deploy_contract(code=factory_code)
        created = compute_create_address(
            address=factory, nonce=1, initcode=initcode, opcode=create_opcode
        )
        intrinsic, floor = intrinsic_and_floor(fork)
        execution = (
            intrinsic
            + factory_code.execution_cost(fork)
            + initcode.execution_cost(fork)
            + selfdestruct.execution_cost(fork)
        )
        state = factory_code.state_cost(fork) + initcode.state_cost(fork)
        refill = selfdestruct.state_refund(fork)
        tx = Transaction(to=factory, sender=sender, **fee_fields)
    else:
        raise ValueError(f"unknown creation: {creation}")

    header_gas_used, receipt_gas_used = expected_gas_used(
        fork, execution=execution, state=state, refill=refill, floor=floor
    )
    tx.expected_receipt = TransactionReceipt(
        cumulative_gas_used=receipt_gas_used
    )
    created_post: Account | None
    if priority_fee == "positive":
        created_post = Account(
            balance_change=0 + Tip(tx, gas=receipt_gas_used),
            nonce=0,
            code=b"",
            storage={},
        )
    else:
        created_post = Account.NONEXISTENT
    state_test(
        env=Environment(fee_recipient=created),
        pre=pre,
        post={created: created_post},
        tx=tx,
        blockchain_test_header_verify=Header(gas_used=header_gas_used),
    )


def test_refill_lowers_refund_cap(
    state_test: StateTestFiller,
    pre: Alloc,
    fork: Fork,
) -> None:
    """
    Apply the refill before the refund cap, so that the cap is taken from
    the gas used net of the refill.

    The initcode restores a slot to zero, which earns an execution refund,
    and then runs SELFDESTRUCT. The refill makes the refund cap bind.
    """
    selfdestruct = Op.SELFDESTRUCT(
        Op.ADDRESS, address_warm=True, self_destructed_account=True
    )
    initcode = (
        Op.SSTORE(
            0,
            1,
            key_warm=False,
            original_value=0,
            current_value=0,
            new_value=1,
        )
        + Op.SSTORE(
            0,
            0,
            key_warm=True,
            original_value=0,
            current_value=1,
            new_value=0,
        )
        + selfdestruct
    )
    mstore_value, size = init_code_at_high_bytes(initcode)
    factory_code = Op.MSTORE(0, mstore_value, new_memory_size=32) + Op.POP(
        Op.CREATE(0, 0, size, init_code_size=size)
    )
    factory = pre.deploy_contract(code=factory_code)
    created = compute_create_address(address=factory, nonce=1)

    intrinsic, floor = intrinsic_and_floor(fork)
    execution = (
        intrinsic
        + factory_code.execution_cost(fork)
        + initcode.execution_cost(fork)
    )
    # The restoration refills the slot's state gas during execution.
    state = (
        factory_code.state_cost(fork)
        + initcode.state_cost(fork)
        - (initcode.state_refund(fork) - selfdestruct.state_refund(fork))
    )
    refill = selfdestruct.state_refund(fork)
    refund_counter = initcode.refund(fork) - initcode.state_refund(fork)
    assert (
        execution + state - refill
    ) // fork.max_refund_quotient() < refund_counter, (
        "the refund cap must bind after the refill"
    )
    header_gas_used, receipt_gas_used = expected_gas_used(
        fork,
        execution=execution,
        state=state,
        refill=refill,
        refund_counter=refund_counter,
        floor=floor,
    )
    tx = Transaction(
        to=factory,
        sender=pre.fund_eoa(),
        expected_receipt=TransactionReceipt(
            cumulative_gas_used=receipt_gas_used
        ),
    )
    state_test(
        pre=pre,
        post={created: Account.NONEXISTENT, factory: Account(nonce=2)},
        tx=tx,
        blockchain_test_header_verify=Header(gas_used=header_gas_used),
    )


def test_refill_calldata_floor(
    blockchain_test: BlockchainTestFiller,
    pre: Alloc,
    fork: Fork,
) -> None:
    """
    Charge the calldata floor when the refill takes the gas used below it.

    Without the refill the floor would not bind. The block execution gas
    is the floor in both cases. A second transaction writes new slots, so
    the block state gas sets the header `gas_used` and shows the refill.
    """
    initcode = Op.SELFDESTRUCT(
        pre.deploy_contract(code=Op.STOP), self_destructed_account=True
    )
    mstore_value, size = init_code_at_high_bytes(initcode)
    factory_code = Op.MSTORE(0, mstore_value, new_memory_size=32) + Op.POP(
        Op.CREATE2(0, 0, size, 0, init_code_size=size)
    )
    factory = pre.deploy_contract(code=factory_code)
    created = compute_create_address(
        address=factory, salt=0, initcode=initcode, opcode=Op.CREATE2
    )
    state = factory_code.state_cost(fork) + initcode.state_cost(fork)
    refill = initcode.state_refund(fork)

    # Unused calldata that raises the floor halfway between the gas used
    # with the refill and the gas used without it.
    data = b""
    while True:
        intrinsic, floor = intrinsic_and_floor(fork, data=data)
        execution = (
            intrinsic
            + factory_code.execution_cost(fork)
            + initcode.execution_cost(fork)
        )
        if floor > execution + (state - refill) + refill // 2:
            break
        data += b"\x01" * 32
    assert floor < execution + state, "the floor must not bind without it"

    _, first_gas_used = expected_gas_used(
        fork, execution=execution, state=state, refill=refill, floor=floor
    )
    assert first_gas_used == floor

    # Add new slots until the block state gas exceeds the block execution
    # gas, so the header shows the first transaction's net state gas.
    storage = Storage()
    writer_code = Bytecode()
    writer_intrinsic, writer_floor = intrinsic_and_floor(fork)
    while True:
        writer_code += Op.SSTORE(
            storage.store_next(1),
            1,
            key_warm=False,
            original_value=0,
            current_value=0,
            new_value=1,
        )
        writer_execution = writer_intrinsic + writer_code.execution_cost(fork)
        writer_state = writer_code.state_cost(fork)
        block_execution = max(execution, floor) + max(
            writer_execution, writer_floor
        )
        if writer_state > block_execution:
            break
    writer = pre.deploy_contract(code=writer_code)
    _, second_gas_used = expected_gas_used(
        fork,
        execution=writer_execution,
        state=writer_state,
        refill=0,
        floor=writer_floor,
    )
    block_state = (state - refill) + writer_state
    assert block_state > block_execution, (
        "the block state gas must set the header gas used"
    )

    sender = pre.fund_eoa()
    blockchain_test(
        pre=pre,
        blocks=[
            Block(
                txs=[
                    Transaction(
                        to=factory,
                        data=data,
                        sender=sender,
                        expected_receipt=TransactionReceipt(
                            cumulative_gas_used=first_gas_used
                        ),
                    ),
                    Transaction(
                        to=writer,
                        sender=sender,
                        expected_receipt=TransactionReceipt(
                            cumulative_gas_used=first_gas_used
                            + second_gas_used
                        ),
                    ),
                ],
                header_verify=Header(gas_used=block_state),
            )
        ],
        post={
            created: Account.NONEXISTENT,
            factory: Account(nonce=2),
            writer: Account(storage=storage),
        },
    )


@pytest.mark.with_all_create_opcodes()
def test_refill_bound_equals_state_gas(
    blockchain_test: BlockchainTestFiller,
    pre: Alloc,
    fork: Fork,
    create_opcode: Op,
) -> None:
    """
    Refill exactly all state gas of a transaction whose only state charge
    is the new account of a contract its initcode destroys.

    A second transaction writes new slots, so the block state gas is the
    header `gas_used`. It equals the second transaction's state gas only
    if the first transaction ends with exactly zero state gas.
    """
    initcode = Op.SELFDESTRUCT(
        pre.deploy_contract(code=Op.STOP), self_destructed_account=True
    )
    factory_code = calldata_factory_code(
        create_opcode, len(initcode), call_created=False
    )
    factory = pre.deploy_contract(code=factory_code)
    created = compute_create_address(
        address=factory, nonce=1, initcode=initcode, opcode=create_opcode
    )
    intrinsic, floor = intrinsic_and_floor(fork, data=initcode)
    execution = (
        intrinsic
        + factory_code.execution_cost(fork)
        + initcode.execution_cost(fork)
    )
    state = factory_code.state_cost(fork) + initcode.state_cost(fork)
    refill = initcode.state_refund(fork)
    assert refill == state, "the refill must equal the whole state gas"
    _, first_gas_used = expected_gas_used(
        fork, execution=execution, state=state, refill=refill, floor=floor
    )

    storage = Storage()
    writer_code = Bytecode()
    for _ in range(2):
        writer_code += Op.SSTORE(
            storage.store_next(1),
            1,
            key_warm=False,
            original_value=0,
            current_value=0,
            new_value=1,
        )
    writer = pre.deploy_contract(code=writer_code)
    writer_intrinsic, writer_floor = intrinsic_and_floor(fork)
    writer_execution = writer_intrinsic + writer_code.execution_cost(fork)
    writer_state = writer_code.state_cost(fork)
    _, second_gas_used = expected_gas_used(
        fork,
        execution=writer_execution,
        state=writer_state,
        refill=0,
        floor=writer_floor,
    )
    block_execution = max(execution, floor) + max(
        writer_execution, writer_floor
    )
    assert writer_state > block_execution, (
        "the block state gas must set the header gas used"
    )

    sender = pre.fund_eoa()
    blockchain_test(
        pre=pre,
        blocks=[
            Block(
                txs=[
                    Transaction(
                        to=factory,
                        data=initcode,
                        sender=sender,
                        expected_receipt=TransactionReceipt(
                            cumulative_gas_used=first_gas_used
                        ),
                    ),
                    Transaction(
                        to=writer,
                        sender=sender,
                        expected_receipt=TransactionReceipt(
                            cumulative_gas_used=first_gas_used
                            + second_gas_used
                        ),
                    ),
                ],
                header_verify=Header(gas_used=writer_state),
            )
        ],
        post={
            created: Account.NONEXISTENT,
            factory: Account(nonce=2),
            writer: Account(storage=storage),
        },
    )
