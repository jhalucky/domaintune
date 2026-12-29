
"""Validate financial operand roles against extracted financial facts."""

import math
import re

from domaintune.inference.financial_facts import (
    extract_financial_facts,
    facts_to_dict,
    facts_to_period_dict,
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


def _same_number(actual: float | None, expected: float) -> bool:
    """Compare finite numeric operands safely."""

    return (
        actual is not None
        and math.isclose(actual, expected, rel_tol=1e-9, abs_tol=1e-9)
    )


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

    if not _same_number(actual_revenue, revenue):
        errors.append(
            "The first subtraction operand must be the extracted revenue."
        )

    if not _same_number(actual_expenses, expenses):
        errors.append(
            "The second subtraction operand must be the extracted "
            "operating expenses."
        )

    return errors


def _resolve_revenue_periods(
    context: str,
    question: str,
) -> tuple[float, float] | None:
    """
    Resolve old and new revenue values.

    Prefer the two years explicitly stated in the question.
    Otherwise, use the two available revenue periods in chronological order.

    Return None when facts or periods are missing or ambiguous.
    """

    facts = extract_financial_facts(context)
    period_facts = facts_to_period_dict(facts)

    revenue_periods = period_facts.get("revenue", {})

    available_years = sorted(
        year
        for year in revenue_periods
        if year is not None
    )

    question_years = re.findall(r"\b(20\d{2})\b", question)

    if len(question_years) == 2:
        old_year, new_year = question_years

        if old_year == new_year:
            return None
    elif len(question_years) == 0 and len(available_years) == 2:
        old_year, new_year = available_years
    else:
        return None

    old_values = revenue_periods.get(old_year, [])
    new_values = revenue_periods.get(new_year, [])

    # Never choose between multiple candidate values.
    if len(old_values) != 1 or len(new_values) != 1:
        return None

    return old_values[0], new_values[0]


def _check_revenue_growth_roles(
    operations: list[tuple[str, list[str]]],
    old_revenue: float,
    new_revenue: float,
) -> list[str]:
    """
    Validate revenue growth:

        subtract(new_revenue, old_revenue)
        divide(#difference, old_revenue)

    An optional final multiplication by 100 is allowed.
    """

    if not operations:
        return ["Revenue growth program contains no operations."]

    division_index = len(operations) - 1

    # Support a final percentage conversion:
    # multiply(#1, const_100)
    if operations[-1][0] == "multiply":
        division_index -= 1

    if division_index < 1:
        return ["Revenue growth requires subtraction followed by division."]

    division_name, division_arguments = operations[division_index]

    if division_name != "divide" or len(division_arguments) != 2:
        return ["Revenue growth must contain a final division operation."]

    # The numerator must reference the difference operation.
    reference_match = re.fullmatch(
        r"#(\d+)",
        division_arguments[0].strip(),
    )

    if not reference_match:
        return [
            "Revenue growth division numerator must reference "
            "the revenue difference."
        ]

    subtraction_index = int(reference_match.group(1))

    if subtraction_index >= division_index:
        return ["Invalid revenue difference reference."]

    subtraction_name, subtraction_arguments = operations[subtraction_index]

    if subtraction_name != "subtract":
        return [
            "Revenue growth numerator must reference a subtraction."
        ]

    if len(subtraction_arguments) != 2:
        return ["Revenue growth subtraction requires two operands."]

    errors = []

    actual_new_revenue = _numeric_operand(subtraction_arguments[0])
    actual_old_revenue = _numeric_operand(subtraction_arguments[1])

    if not _same_number(actual_new_revenue, new_revenue):
        errors.append(
            "The first revenue-growth subtraction operand must be "
            "the newer period's revenue."
        )

    if not _same_number(actual_old_revenue, old_revenue):
        errors.append(
            "The second revenue-growth subtraction operand must be "
            "the older period's revenue."
        )

    actual_denominator = _numeric_operand(division_arguments[1])

    if not _same_number(actual_denominator, old_revenue):
        errors.append(
            "Revenue growth must divide the revenue difference "
            "by the older period's revenue."
        )

    return errors


def validate_financial_operand_roles(
    context: str,
    question: str,
    program: str,
) -> list[str]:
    """
    Validate operand roles for supported financial calculations.

    Returns no role errors when facts or reporting periods cannot
    be determined reliably. Other validators remain responsible
    for syntax, grounding and calculation structure.
    """

    metric = recognize_financial_metric(question)

    if metric not in {
        "operating_profit",
        "operating_profit_margin",
        "revenue_growth",
    }:
        return []

    try:
        operations = _parse_program(program)
    except ValueError as exc:
        return [str(exc)]

    if metric == "revenue_growth":
        resolved = _resolve_revenue_periods(context, question)

        if resolved is None:
            return []

        old_revenue, new_revenue = resolved

        return _check_revenue_growth_roles(
            operations,
            old_revenue,
            new_revenue,
        )

    facts = facts_to_dict(extract_financial_facts(context))

    revenue = _get_unique_fact(facts, "revenue")
    expenses = _get_unique_fact(facts, "operating_expenses")

    if revenue is None or expenses is None:
        return []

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

    # Operating profit margin.
    if len(operations) < 2:
        return [
            "Operating profit margin requires a profit subtraction "
            "before division."
        ]

    final_name, final_arguments = operations[-1]

    if final_name != "divide" or len(final_arguments) != 2:
        return ["Operating profit margin must finish with division."]

    reference = final_arguments[0].strip()
    match = re.fullmatch(r"#(\d+)", reference)

    if not match:
        return ["Operating profit must be the numerator of the margin."]

    subtraction_index = int(match.group(1))

    if subtraction_index >= len(operations) - 1:
        return ["Invalid profit result reference in margin calculation."]

    subtraction_name, subtraction_arguments = operations[subtraction_index]

    if subtraction_name != "subtract":
        return ["The margin numerator must reference a profit subtraction."]

    errors = _check_subtraction_roles(
        subtraction_arguments,
        revenue,
        expenses,
    )

    # The denominator of operating profit margin must be revenue.
    actual_denominator = _numeric_operand(final_arguments[1])

    if not _same_number(actual_denominator, revenue):
        errors.append(
            "Operating profit margin must divide operating profit "
            "by revenue."
        )

    return errors
