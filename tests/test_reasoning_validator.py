
from domaintune.inference.reasoning_validator import (
    extract_available_numbers,
    validate_program,
)


def test_extract_context_numbers():
    values = extract_available_numbers(
        "Revenue was 3000 and expenses were 2100."
    )

    assert values == {3000.0, 2100.0}


def test_valid_program():
    errors = validate_program(
        program="subtract(3000, 2100)",
        context="Revenue was 3000 and expenses were 2100.",
    )

    assert errors == []


def test_unsupported_operand():
    errors = validate_program(
        program="subtract(5000, 2100)",
        context="Revenue was 3000 and expenses were 2100.",
    )

    assert any("not found" in error for error in errors)


def test_valid_intermediate_reference():
    errors = validate_program(
        program="subtract(3000, 2100), divide(#0, 3000)",
        context="Revenue was 3000 and expenses were 2100.",
    )

    assert errors == []


def test_invalid_intermediate_reference():
    errors = validate_program(
        program="subtract(#5, 2100)",
        context="Revenue was 3000 and expenses were 2100.",
    )

    assert errors


def test_unsupported_operation():
    errors = validate_program(
        program="execute_python(3000, 2100)",
        context="Revenue was 3000 and expenses were 2100.",
    )

    assert errors


def test_division_by_zero():
    errors = validate_program(
        program="divide(3000, 0)",
        context="Revenue was 3000 and expenses were 2100.",
    )

    assert any("division by zero" in error for error in errors)


def test_constant_is_supported():
    errors = validate_program(
        program="multiply(0.3, const_100)",
        context="Operating margin was 30%.",
    )

    assert errors == []


def test_table_operand():
    errors = validate_program(
        program="table_average(Revenue, none)",
        context="Financial table provided.",
        table=[
            ["Revenue", "100", "200", "300"],
        ],
    )

    assert errors == []

def test_extract_million_and_billion_values():
    values = extract_available_numbers(
        "Revenue was $500 million and assets were ₹2.5 billion."
    )

    assert 500_000_000.0 in values
    assert 2_500_000_000.0 in values


def test_scaled_operands_are_valid():
    errors = validate_program(
        program=(
            "subtract(500000000, 400000000), "
            "divide(#0, 400000000)"
        ),
        context=(
            "Revenue in 2024 was $500 million. "
            "Revenue in 2023 was $400 million."
        ),
    )

    assert errors == []


def test_unsupported_scaled_operand_is_rejected():
    errors = validate_program(
        program="subtract(600000000, 400000000)",
        context=(
            "Revenue in 2024 was $500 million. "
            "Revenue in 2023 was $400 million."
        ),
    )

    assert any("not found" in error for error in errors)