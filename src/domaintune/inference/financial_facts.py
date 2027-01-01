
"""Extract labelled, period-aware financial facts."""

import math
import re
from dataclasses import dataclass


@dataclass(frozen=True)
class FinancialFact:
    metric: str
    value: float
    source_text: str
    period: str | None = None


METRIC_ALIASES = {
    "revenue": [
        "revenue",
        "total revenue",
        "net sales",
        "sales revenue",
    ],
    "operating_expenses": [
        "operating expenses",
        "operating expense",
        "operating costs",
    ],
    "operating_profit": [
        "operating profit",
        "operating income",
        "ebit",
    ],
    "net_income": [
        "net income",
        "net profit",
        "net earnings",
    ],
    "gross_profit": [
        "gross profit",
    ],
    "cost_of_goods_sold": [
        "cost of goods sold",
        "cost of sales",
        "cogs",
    ],
    "total_assets": [
        "total assets",
    ],
    "total_liabilities": [
        "total liabilities",
    ],
}

NUMBER = (
    r"\(?\s*[$₹£€]?\s*[-+]?"
    r"(?:\d{1,3}(?:,\d{3})+|\d+)"
    r"(?:\.\d+)?\s*\)?"
    r"(?:\s*(?:thousand|million|billion|trillion))?"
    r"\s*%?"
)

CONNECTOR = (
    r"(?:was|were|is|are|stood at|amounted to|:|=)"
)

ALIASES = sorted(
    [
        (alias, metric)
        for metric, aliases in METRIC_ALIASES.items()
        for alias in aliases
    ],
    key=lambda item: len(item[0]),
    reverse=True,
)


def _parse_value(raw_value: str) -> float:
    """Parse financial numbers, currencies, scales, negatives and percentages."""

    text = re.sub(r"[$₹£€]", "", raw_value.strip())
    text = text.replace(",", "").strip()

    is_negative = (
        text.startswith("(")
        and ")" in text
    )

    if is_negative:
        text = text[1:text.index(")")].strip()

    scale_match = re.search(
        r"\s*(thousand|million|billion|trillion)\s*$",
        text,
        flags=re.IGNORECASE,
    )

    scale_factor = 1

    if scale_match:
        scale_factors = {
            "thousand": 1_000,
            "million": 1_000_000,
            "billion": 1_000_000_000,
            "trillion": 1_000_000_000_000,
        }

        scale_factor = scale_factors[
            scale_match.group(1).lower()
        ]

        text = text[:scale_match.start()].strip()

    is_percentage = text.endswith("%")

    if is_percentage:
        text = text[:-1].strip()

    value = float(text) * scale_factor

    if is_negative:
        value = -abs(value)

    if is_percentage:
        value /= 100

    if not math.isfinite(value):
        raise ValueError("Financial value must be finite.")

    return value


def extract_financial_facts(
    context: str,
) -> list[FinancialFact]:
    """Extract explicitly labelled financial facts and their periods."""

    if not isinstance(context, str) or not context.strip():
        raise ValueError("Financial context cannot be empty.")

    facts = []
    occupied_spans = []

    for alias, metric in ALIASES:
        escaped_alias = re.escape(alias)

        pattern = re.compile(
            rf"(?<![A-Za-z0-9_])"
            rf"(?:(?P<prefix_year>20\d{{2}})\s+)?"
            rf"(?P<label>{escaped_alias})"
            rf"(?![A-Za-z0-9_])"
            rf"(?:\s+(?:in|for|during)\s+"
            rf"(?P<middle_year>20\d{{2}}))?"
            rf"\s+{CONNECTOR}\s*"
            rf"(?P<value>{NUMBER})"
            rf"(?:\s+(?:in|for|during)\s+"
            rf"(?P<suffix_year>20\d{{2}}))?",
            flags=re.IGNORECASE,
        )

        for match in pattern.finditer(context):
            if any(
                match.start() < end and match.end() > start
                for start, end in occupied_spans
            ):
                continue

            try:
                value = _parse_value(match.group("value"))
            except ValueError:
                continue

            
            period = (
                match.group("prefix_year")
                or match.group("middle_year")
                or match.group("suffix_year")
            )

            source_text = match.group(0)
            match_end = match.end()

            # Capture a reporting year following the value.
            if period is None:
                suffix_match = re.match(
                    r"\s*(?:in|for|during)\s+(20\d{2})\b",
                    context[match.end():],
                    flags=re.IGNORECASE,
                )

                if suffix_match:
                    period = suffix_match.group(1)
                    match_end = match.end() + suffix_match.end()
                    source_text = context[match.start():match_end]

            facts.append(
                FinancialFact(
                    metric=metric,
                    value=value,
                    source_text=source_text,
                    period=period,
                )
            )

            occupied_spans.append((match.start(), match_end))


    return sorted(
        facts,
        key=lambda fact: context.find(fact.source_text),
    )


def facts_to_dict(
    facts: list[FinancialFact],
) -> dict[str, list[float]]:
    """Group extracted values by financial metric."""

    grouped = {}

    for fact in facts:
        grouped.setdefault(fact.metric, []).append(fact.value)

    return grouped


def facts_to_period_dict(
    facts: list[FinancialFact],
) -> dict[str, dict[str | None, list[float]]]:
    """Group extracted values by metric and reporting period."""

    grouped = {}

    for fact in facts:
        grouped.setdefault(fact.metric, {})
        grouped[fact.metric].setdefault(fact.period, [])
        grouped[fact.metric][fact.period].append(fact.value)

    return grouped
