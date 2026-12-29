"""Parse pipe-separated financial tables from formatted FinQA context."""

from typing import Optional


TABLE_MARKER = "Financial Table:"


def extract_financial_table(
    context: str,
) -> tuple[str, Optional[list[list[str]]]]:
    """
    Extract a structured table from formatted financial context.

    Returns:
        A tuple containing:
        - Narrative context without the Financial Table section.
        - Structured table as a list of rows, or None.
    """
    if not isinstance(context, str):
        raise TypeError("Context must be a string.")

    if TABLE_MARKER not in context:
        return context.strip(), None

    narrative, table_section = context.split(TABLE_MARKER, 1)

    rows = []

    for line in table_section.splitlines():
        line = line.strip()

        if not line or line == ".":
            continue

        if line.startswith("Question:"):
            break

        if "|" not in line:
            continue

        cells = [cell.strip() for cell in line.split("|")]
        rows.append(cells)

    if len(rows) < 2:
        return narrative.strip(), None

    return narrative.strip(), rows