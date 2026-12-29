
"""Validate financial operand roles against extracted financial facts."""

import math
import re

from domaintune.inference.financial_facts import (
    extract_financial_facts,
    facts_to_dict,
)
from domaintune.inference.semantic_validator import (
    recognize_financial_metric,
)
from domaintune.tools.finqa_interpreter import _split_arguments


def _parse_program(program: str) -> list[tuple[str, list[str]]]:
    """Parse a sequential FinQA program into operations and arguments."""

    if not isinstance(program, str) or not program.strip():
        raise ValueError("Program must be a non-empty string.")

    operations = []

    for operation in _split_arguments(program):
        match = re.fullmatch(
            r"([a-zA-Z_][a-zA-Z0-9_]*)\((.*)\)",
            operation.strip(),
        )

        if not match:
            raise ValueError(f"Invalid operation syntax: {operation}")

        name, argument_text = match.groups()
        operations.append((name, _split_arguments(argument_text)))

    return operations


def _numeric_operand(token: str) -> float | None:
    """Convert a literal numeric operand to a float."""

    token = token.strip().replace(",", "")

    if token.endswith("%"):
        token = token[:-1].strip()

        try:
            return float(token) / 100
        except ValueError:
            return None

    try:
        value = float(token)
    except ValueError:
        return None

    return value if math.isfinite(value) else None


def _get_unique_fact(
    facts: dict[str, list[float]],
    metric: str,
) -> float | None:
    """Return a fact only when exactly one value was extracted."""

    values = facts.get(metric, [])

    if len(values) != 1:
        return None

    return values[0]


def _check_subtraction_roles(
    arguments: list[str],
    revenue: float,
    expenses: float,
) -> list[str]:
    """Check that subtraction is revenue minus operating expenses."""

    if len(arguments) != 2:
        return ["Expected two operands in the profit subtraction."]

    actual_revenue = _numeric_operand(arguments[0])
    actual_expenses = _numeric_operand(arguments[1])

    errors = []

    if actual_revenue is None or not math.isclose(
        actual_revenue, revenue, rel_tol=1e-9, abs_tol=1e-9
    ):
        errors.append(
            "The first subtraction operand must be the extracted revenue."
        )

    if actual_expenses is None or not math.isclose(
        actual_expenses, expenses, rel_tol=1e-9, abs_tol=1e-9
    ):
        errors.append(
            "The second subtraction operand must be the extracted "
            "operating expenses."
        )

    return errors


def validate_financial_operand_roles(
    context: str,
    question: str,
    program: str,
) -> list[str]:
    """
    Validate operand roles for supported financial calculations.

    Checks operating profit and operating profit margin when the context
    contains exactly one unambiguous revenue value and one unambiguous
    operating-expense value.

    Returns no role errors when the metric or its facts cannot be
    determined reliably. Other validators remain responsible for
    syntax, grounding and calculation structure.
    """

    metric = recognize_financial_metric(question)

    if metric not in {
        "operating_profit",
        "operating_profit_margin",
    }:
        # Revenue growth needs period-aware fact extraction so that
        # old and new revenue cannot be confused.
        return []

    facts = facts_to_dict(extract_financial_facts(context))

    revenue = _get_unique_fact(facts, "revenue")
    expenses = _get_unique_fact(facts, "operating_expenses")

    if revenue is None or expenses is None:
        return []

    try:
        operations = _parse_program(program)
    except ValueError as exc:
        return [str(exc)]

    if metric == "operating_profit":
        if not operations:
            return ["Program contains no operations."]

        name, arguments = operations[-1]

        if name != "subtract":
            return [
                "Operating profit must finish with revenue "
                "minus operating expenses."
            ]

        return _check_subtraction_roles(
            arguments,
            revenue,
            expenses,
        )

    # For operating profit margin, identify the subtraction result
    # referenced by the final division.
    if len(operations) < 2:
        return [
            "Operating profit margin requires a profit subtraction "
            "before division."
        ]

    final_name, final_arguments = operations[-1]

    if final_name != "divide" or len(final_arguments) != 2:
        return [
            "Operating profit margin must finish with division."
        ]

    reference = final_arguments[0].strip()

    match = re.fullmatch(r"#(\d+)", reference)

    if not match:
        return [
            "Operating profit must be the numerator of the margin."
        ]

    subtraction_index = int(match.group(1))

    if subtraction_index >= len(operations) - 1:
        return ["Invalid profit result reference in margin calculation."]

    subtraction_name, subtraction_arguments = operations[subtraction_index]

    if subtraction_name != "subtract":
        return [
            "The margin numerator must reference a profit subtraction."
        ]

    return _check_subtraction_roles(
        subtraction_arguments,
        revenue,
        expenses,
    )
