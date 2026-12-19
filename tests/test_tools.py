from __future__ import annotations

import json
import re
from datetime import date

import pytest
from conftest import COMPANY, FEES

from docs_rag_agent.tools import ToolError, build_toolbox, calculate, days_until


@pytest.fixture
def toolbox():
    return build_toolbox(lambda query: {"sources": query}, FEES, lambda: date(2026, 12, 19))


@pytest.mark.parametrize(
    ("expression", "result"),
    [("2800 * 1.4", 3920), ("-(2 + 3) * 4", -20), ("7 % 4", 3), ("2 ** 10", 1024), (" 0.1 + 0.2 ", 0.3)],
)
def test_calculator(expression, result):
    assert calculate(expression)["result"] == result


@pytest.mark.parametrize(
    "expression",
    [
        "__import__('os').system('dir')", "open('x')", "a + 1", "(1).real", "[1, 2]", "'a' * 3", "True + 1",
        "1 if 1 else 2", "1 / 0", "9 ** 9 ** 9", "10 ** 11", "1e300 * 1e300", "2 +", "", "(" * 5000, "(-8) ** 0.5",
    ],
)  # fmt: skip
def test_calculator_rejects_everything_that_is_not_arithmetic(expression):
    with pytest.raises(ToolError):
        calculate(expression)


@pytest.mark.parametrize(
    ("arguments", "total"),
    [
        ({"appliance": "washer", "zone": "A"}, 2200),
        ({"appliance": "washer", "zone": "B", "emergency": True}, 3080),
        ({"appliance": "washer", "zone": "B", "over_65": True}, 1980),
        ({"appliance": "washer", "zone": "B", "emergency": True, "over_65": True}, 2860),
        ({"appliance": "stove", "zone": "C", "service": "diagnosis"}, 1800),
        ({"appliance": "stove", "zone": "A", "service": "diagnosis", "over_65": True}, 900),
    ],
)
def test_quotes_follow_the_policy(toolbox, arguments, total):
    assert toolbox.call("repair_quote", arguments)["total"] == total


def test_zone_c_has_no_emergency_service(toolbox):
    with pytest.raises(ToolError, match="no emergency service"):
        toolbox.call("repair_quote", {"appliance": "washer", "zone": "C", "emergency": True})


def test_the_fee_table_matches_the_document():
    """The tool and the document must never give different prices."""
    fees = json.loads(FEES.read_text(encoding="utf-8"))
    text = (COMPANY / "service-areas-and-fees.md").read_text(encoding="utf-8")
    zones = dict(re.findall(r"^\| ([ABC]) \|.*\| RD\$([\d,]+) \|$", text, re.M))
    labor = dict(re.findall(r"^\| ([A-Z][a-z ]+?) \| RD\$([\d,]+) \|$", text, re.M))
    assert {zone: int(value.replace(",", "")) for zone, value in zones.items()} == fees["visit_fee"]
    assert {name.lower(): int(value.replace(",", "")) for name, value in labor.items()} == fees["labor"]
    assert f"surcharge of **{fees['emergency_surcharge'] * 100:.0f} %**" in text
    assert f"**{fees['senior_discount'] * 100:.0f} % discount on labor**" in text


def test_days_until():
    today = date(2026, 12, 19)
    assert days_until(today, "2027-01-15") == {
        "today": "2026-12-19",
        "date": "2027-01-15",
        "weekday": "Friday",
        "days": 27,
    }
    assert days_until(today, "2026-12-01")["days"] == -18
    with pytest.raises(ToolError, match="YYYY-MM-DD"):
        days_until(today, "2026-02-30")


@pytest.mark.parametrize(
    ("name", "arguments", "message"),
    [
        ("delete_documents", {}, "Unknown tool"),
        ("repair_quote", {"appliance": "television", "zone": "A"}, "television"),
        ("repair_quote", {"appliance": "washer"}, "zone"),
        ("repair_quote", {"appliance": "washer", "zone": "A", "discount": 100}, "discount"),
        ("calculator", "2 + 2", "object"),
        ("calculator", None, "object"),
        ("search_documents", {"query": "x" * 301}, "long"),
    ],
)
def test_invalid_calls_are_rejected_before_running(toolbox, name, arguments, message):
    with pytest.raises(ToolError, match=message):
        toolbox.call(name, arguments)


def test_specifications_have_the_format_of_the_model(toolbox):
    names = [spec["function"]["name"] for spec in toolbox.specs()]
    assert names == ["search_documents", "repair_quote", "calculator", "days_until"]
    assert all(spec["type"] == "function" for spec in toolbox.specs())
