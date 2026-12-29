
import pytest

from domaintune.inference.financial_role_validator import (
    validate_financial_operand_roles,
)


CONTEXT = (
    "Revenue was 3000. "
    "Operating expenses were 2100. "
    "Net income was 600."
)


def test_correct_operating_profit_operands():
    errors = validate_financial_operand_roles(
        context=CONTEXT,
        question="What is the operating profit?",
        program="subtract(3000, 2100)",
    )

    assert errors == []


def test_rejects_net_income_as_expenses():
    errors = validate_financial_operand_roles(
        context=CONTEXT,
        question="What is the operating profit?",
        program="subtract(3000, 600)",
    )

    assert any("operating expenses" in error for error in errors)


def test_rejects_reversed_operating_profit_operands():
    errors = validate_financial_operand_roles(
        context=CONTEXT,
        question="What is the operating profit?",
        program="subtract(2100, 3000)",
    )

    assert any("revenue" in error for error in errors)


def test_correct_operating_profit_margin_operands():
    errors = validate_financial_operand_roles(
        context=CONTEXT,
        question="What is the operating profit margin?",
        program="subtract(3000, 2100), divide(#0, 3000)",
    )

    assert errors == []


def test_rejects_wrong_operating_expense_in_margin():
    errors = validate_financial_operand_roles(
        context=CONTEXT,
        question="What is the operating profit margin?",
        program="subtract(3000, 600), divide(#0, 3000)",
    )

    assert any("operating expenses" in error for error in errors)


def test_does_not_guess_when_revenue_is_ambiguous():
    context = (
        "Revenue was 3000. "
        "Revenue was 4000. "
        "Operating expenses were 2100."
    )

    errors = validate_financial_operand_roles(
        context=context,
        question="What is the operating profit?",
        program="subtract(4000, 2100)",
    )

    assert errors == []


def test_does_not_guess_when_expenses_are_missing():
    errors = validate_financial_operand_roles(
        context="Revenue was 3000 and net income was 600.",
        question="What is the operating profit?",
        program="subtract(3000, 600)",
    )

    assert errors == []


def test_unknown_metric_is_not_rejected():
    errors = validate_financial_operand_roles(
        context=CONTEXT,
        question="What is net income?",
        program="subtract(3000, 2100)",
    )

    assert errors == []


def test_empty_context_is_rejected():
    with pytest.raises(ValueError):
        validate_financial_operand_roles(
            context=" ",
            question="What is the operating profit?",
            program="subtract(3000, 2100)",
        )


def test_accepts_correct_revenue_growth_by_period():
    context = (
        "Revenue in 2024 was 3000. "
        "Revenue in 2025 was 4000."
    )
    question = "What was revenue growth from 2024 to 2025?"
    program = "subtract(4000,3000),divide(#0,3000)"

    assert validate_financial_operand_roles(
        context, question, program
    ) == []


def test_rejects_reversed_revenue_growth_periods():
    context = (
        "Revenue in 2024 was 3000. "
        "Revenue in 2025 was 4000."
    )
    question = "What was revenue growth from 2024 to 2025?"
    program = "subtract(3000,4000),divide(#0,4000)"

    errors = validate_financial_operand_roles(
        context, question, program
    )

    assert any("newer period" in error for error in errors)
    assert any("older period" in error for error in errors)


def test_rejects_wrong_revenue_growth_denominator():
    context = (
        "Revenue in 2024 was 3000. "
        "Revenue in 2025 was 4000."
    )
    question = "What was revenue growth from 2024 to 2025?"
    program = "subtract(4000,3000),divide(#0,4000)"

    errors = validate_financial_operand_roles(
        context, question, program
    )

    assert any("older period's revenue" in error for error in errors)


def test_accepts_revenue_growth_percentage_program():
    context = (
        "Revenue in 2024 was 3000. "
        "Revenue in 2025 was 4000."
    )
    question = "What was revenue growth percentage from 2024 to 2025?"
    program = (
        "subtract(4000,3000),"
        "divide(#0,3000),"
        "multiply(#1,const_100)"
    )

    assert validate_financial_operand_roles(
        context, question, program
    ) == []


def test_does_not_guess_when_revenue_period_is_missing():
    context = "Revenue in 2025 was 4000."
    question = "What was revenue growth from 2024 to 2025?"
    program = "subtract(4000,3000),divide(#0,3000)"

    assert validate_financial_operand_roles(
        context, question, program
    ) == []


def test_does_not_guess_when_period_has_ambiguous_revenue():
    context = (
        "Revenue in 2024 was 3000. "
        "Revenue in 2024 was 3200. "
        "Revenue in 2025 was 4000."
    )
    question = "What was revenue growth from 2024 to 2025?"
    program = "subtract(4000,3000),divide(#0,3000)"

    assert validate_financial_operand_roles(
        context, question, program
    ) == []


def test_uses_question_years_when_context_has_three_periods():
    context = (
        "Revenue in 2023 was 2000. "
        "Revenue in 2024 was 3000. "
        "Revenue in 2025 was 4000."
    )
    question = "What was revenue growth from 2024 to 2025?"
    program = "subtract(4000,3000),divide(#0,3000)"

    assert validate_financial_operand_roles(
        context, question, program
    ) == []
