"""Tools that the agent can use. They only read data: none of them changes anything."""

from __future__ import annotations

import ast
import json
import operator
from collections.abc import Callable
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Any

from jsonschema import Draft202012Validator


class ToolError(ValueError):
    """The tool could not be used; the message goes back to the model."""


@dataclass(frozen=True)
class Tool:
    name: str
    description: str
    parameters: dict[str, Any]
    run: Callable[..., dict[str, Any]]


class ToolBox:
    def __init__(self, tools: list[Tool]) -> None:
        self.tools = {tool.name: tool for tool in tools}

    def specs(self) -> list[dict[str, Any]]:
        return [
            {"type": "function", "function": {"name": t.name, "description": t.description, "parameters": t.parameters}}
            for t in self.tools.values()
        ]

    def call(self, name: str, arguments: Any) -> dict[str, Any]:
        tool = self.tools.get(name)
        if tool is None:
            raise ToolError(f"Unknown tool {name!r}. Available tools: {', '.join(self.tools)}")
        error = next(iter(Draft202012Validator(tool.parameters).iter_errors(arguments)), None)
        if error:
            raise ToolError(f"Invalid arguments for {name}: {error.message}")
        return tool.run(**arguments)


def _schema(properties: dict[str, Any], required: list[str]) -> dict[str, Any]:
    return {"type": "object", "properties": properties, "required": required, "additionalProperties": False}


OPERATORS: dict[type, Callable[..., float]] = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
    ast.USub: operator.neg,
    ast.UAdd: operator.pos,
}


def calculate(expression: str) -> dict[str, Any]:
    """Evaluate arithmetic by walking its syntax tree. Names, calls and attributes are rejected."""

    def value(node: ast.AST) -> float:
        if isinstance(node, ast.Expression):
            return value(node.body)
        if isinstance(node, ast.Constant) and type(node.value) in (int, float):
            return node.value
        if isinstance(node, ast.UnaryOp) and type(node.op) in OPERATORS:
            return OPERATORS[type(node.op)](value(node.operand))
        if isinstance(node, ast.BinOp) and type(node.op) in OPERATORS:
            left, right = value(node.left), value(node.right)
            if isinstance(node.op, ast.Pow) and (abs(right) > 10 or abs(left) > 1e6):
                raise ToolError("The power is too large")
            return OPERATORS[type(node.op)](left, right)
        raise ToolError("Only numbers and the operators + - * / % ** are allowed")

    try:
        result = value(ast.parse(expression.strip(), mode="eval"))
    except ToolError:
        raise
    except ZeroDivisionError as error:
        raise ToolError("Division by zero") from error
    except (SyntaxError, ValueError, OverflowError, RecursionError, MemoryError) as error:
        raise ToolError("The expression is not valid arithmetic") from error
    if isinstance(result, complex) or abs(result) > 1e15:
        raise ToolError("The result is out of range")
    return {"expression": expression, "result": round(result, 6)}


def repair_quote(
    fees: dict[str, Any],
    appliance: str,
    zone: str,
    emergency: bool = False,
    service: str = "repair",
    over_65: bool = False,
) -> dict[str, Any]:
    """Apply the rules of service-areas-and-fees.md."""
    if emergency and zone not in fees["emergency_zones"]:
        raise ToolError(f"Zone {zone} has no emergency service")
    visit = fees["visit_fee"][zone]
    if service == "diagnosis":
        return {
            "currency": fees["currency"],
            "visit_fee": visit,
            "total": visit,
            "note": "Diagnosis only, without a repair",
        }
    labor = fees["labor"][appliance]
    surcharge = round(labor * fees["emergency_surcharge"]) if emergency else 0
    discount = round(labor * fees["senior_discount"]) if over_65 else 0
    return {
        "currency": fees["currency"],
        "labor": labor,
        "emergency_surcharge": surcharge,
        "senior_discount": -discount,
        "visit_fee": 0,
        "total": labor + surcharge - discount,
        "note": "Parts are quoted separately. The visit fee is not charged if the repair is approved during the visit.",
    }


def days_until(today: date, day: str) -> dict[str, Any]:
    try:
        target = date.fromisoformat(day)
    except ValueError as error:
        raise ToolError("Use a real date with the format YYYY-MM-DD") from error
    return {"today": today.isoformat(), "date": day, "weekday": target.strftime("%A"), "days": (target - today).days}


def build_toolbox(
    search: Callable[[str], dict[str, Any]], fees_path: Path, today: Callable[[], date] = date.today
) -> ToolBox:
    fees = json.loads(fees_path.read_text(encoding="utf-8"))
    return ToolBox(
        [
            Tool(
                "search_documents",
                "Search the company documents again with other words, when the given sources are not enough.",
                _schema({"query": {"type": "string", "minLength": 2, "maxLength": 300}}, ["query"]),
                search,
            ),
            Tool(
                "repair_quote",
                "Calculate the price of a visit or a standard repair. Zones: A = Distrito Nacional; B = Santo Domingo "
                "Este, Norte or Oeste; C = San Cristobal, Boca Chica or Los Alcarrizos.",
                _schema(
                    {
                        "appliance": {"type": "string", "enum": sorted(fees["labor"])},
                        "zone": {"type": "string", "enum": sorted(fees["visit_fee"])},
                        "emergency": {"type": "boolean"},
                        "service": {
                            "type": "string",
                            "enum": ["repair", "diagnosis"],
                            "description": "repair, unless the customer only wants the diagnosis",
                        },
                        "over_65": {"type": "boolean"},
                    },
                    ["appliance", "zone"],
                ),
                lambda **arguments: repair_quote(fees, **arguments),
            ),
            Tool(
                "calculator",
                "Evaluate an arithmetic expression, for example 2800 * 1.4",
                _schema({"expression": {"type": "string", "minLength": 1, "maxLength": 200}}, ["expression"]),
                calculate,
            ),
            Tool(
                "days_until",
                "Count the days from today to a date. A negative number means that the date has passed.",
                _schema({"day": {"type": "string", "description": "Date as YYYY-MM-DD", "maxLength": 10}}, ["day"]),
                lambda day: days_until(today(), day),
            ),
        ]
    )
