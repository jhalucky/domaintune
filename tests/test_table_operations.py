
import pytest

from domaintune.tools.table_operations import (
    execute_table_operation,
    get_table_row,
    parse_table_number,
)


TABLE = [
    ["", "2016", "2015", "2014"],
    ["operating income", "895.2", "808.4", "762.6"],
    ["operating margin", "26.8% ( 26.8 % )", "21.9%", "18.7%"],
    ["settlements", "-603 ( 603 )", "-67 ( 67 )", "-259 ( 259 )"],
]


def test_parse_negative_cell():
    assert parse_table_number("-603 ( 603 )") == -603


def test_parse_currency_cell():
    assert parse_table_number("$ 829") == 829


def test_parse_percentage_cell():
    assert parse_table_number("4.70% ( 4.70 % )") == pytest.approx(0.047)


def test_get_table_row():
    assert get_table_row(TABLE, "operating income") == [
        895.2, 808.4, 762.6
    ]


def test_table_average():
    result = execute_table_operation(
        "table_average", "operating income", TABLE
    )
    assert result == pytest.approx(822.06667, abs=1e-4)


def test_table_sum():
    result = execute_table_operation(
        "table_sum", "settlements", TABLE
    )
    assert result == -929


def test_table_max_negative_values():
    result = execute_table_operation(
        "table_max", "settlements", TABLE
    )
    assert result == -67


def test_table_min_negative_values():
    result = execute_table_operation(
        "table_min", "settlements", TABLE
    )
    assert result == -603


def test_missing_row():
    with pytest.raises(ValueError):
        get_table_row(TABLE, "nonexistent row")


def test_ambiguous_row():
    table = [
        ["", "2020"],
        ["total", "100"],
        ["total", "200"],
    ]

    with pytest.raises(ValueError):
        get_table_row(table, "total")


import pytest

from domaintune.tools.table_operations import parse_table_number


@pytest.mark.parametrize(
    "cell, expected",
    [
        ("1,234", 1234.0),
        ("($2,500)", -2500.0),
        ("(1,234)", -1234.0),
        ("15.5%", 0.155),
        ("(15.5%)", -0.155),
        ("-500", -500.0),
        ("$3,000", 3000.0),
    ],
)
def test_parse_financial_table_numbers(cell, expected):
    assert parse_table_number(cell) == pytest.approx(expected)



def test_normalize_row_label_whitespace_and_case():
    assert get_table_row(
        TABLE,
        "  OPERATING   INCOME  "
    ) == [895.2, 808.4, 762.6]


@pytest.mark.parametrize(
    "cell",
    [
        "1e3",
        "12.3.4",
        "abc",
        "not available",
    ],
)
def test_reject_malformed_numeric_cells(cell):
    with pytest.raises(ValueError):
        parse_table_number(cell)


def test_reject_non_string_table_cell():
    with pytest.raises(TypeError):
        parse_table_number(1234)


def test_empty_table():
    with pytest.raises(ValueError, match="non-empty"):
        get_table_row([], "revenue")


def test_table_row_with_no_numeric_values():
    table = [
        ["", "2024", "2023"],
        ["revenue", "", None],
    ]

    with pytest.raises(ValueError, match="No numeric values"):
        get_table_row(table, "revenue")


def test_currency_with_accounting_negative():
    assert parse_table_number("($2,500.75)") == pytest.approx(-2500.75)


def test_negative_percentage():
    assert parse_table_number("(12.5%)") == pytest.approx(-0.125)
