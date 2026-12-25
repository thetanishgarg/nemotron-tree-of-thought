"""Hybrid deterministic solver with real-model fallback.

The Kaggle challenge appears to contain repeated structured reasoning
families. This module tries high-confidence symbolic solvers first and only
falls back to a real LLM when the structure is not recoverable.
"""

from __future__ import annotations

import ast
import math
import operator
import re
from dataclasses import dataclass, field
from typing import Callable

from utils import extract_boxed_answer


LLMFn = Callable[[str], str]

ROMAN_VALUES: list[tuple[int, str]] = [
    (1000, "M"),
    (900, "CM"),
    (500, "D"),
    (400, "CD"),
    (100, "C"),
    (90, "XC"),
    (50, "L"),
    (40, "XL"),
    (10, "X"),
    (9, "IX"),
    (5, "V"),
    (4, "IV"),
    (1, "I"),
]

UNIT_FACTORS = {
    "mm": 0.001,
    "millimeter": 0.001,
    "millimeters": 0.001,
    "cm": 0.01,
    "centimeter": 0.01,
    "centimeters": 0.01,
    "m": 1.0,
    "meter": 1.0,
    "meters": 1.0,
    "metre": 1.0,
    "metres": 1.0,
    "km": 1000.0,
    "kilometer": 1000.0,
    "kilometers": 1000.0,
    "in": 0.0254,
    "inch": 0.0254,
    "inches": 0.0254,
    "ft": 0.3048,
    "foot": 0.3048,
    "feet": 0.3048,
    "yd": 0.9144,
    "yard": 0.9144,
    "yards": 0.9144,
    "mi": 1609.344,
    "mile": 1609.344,
    "miles": 1609.344,
    "g": 0.001,
    "gram": 0.001,
    "grams": 0.001,
    "kg": 1.0,
    "kilogram": 1.0,
    "kilograms": 1.0,
    "lb": 0.45359237,
    "lbs": 0.45359237,
    "pound": 0.45359237,
    "pounds": 0.45359237,
    "oz": 0.028349523125,
    "ounce": 0.028349523125,
    "ounces": 0.028349523125,
}


@dataclass
class SolverResult:
    """A final answer plus traceable evidence for how it was produced."""

    answer: str
    method: str
    category: str
    confidence: float
    used_model: bool = False
    raw_model_output: str = ""
    reasoning: str = ""
    metadata: dict[str, str | float | int | bool] = field(default_factory=dict)


def normalize_answer(answer: str) -> str:
    """Normalize output for Kaggle CSV cells without changing meaning."""
    answer = str(answer).strip()
    answer = re.sub(r"^\$|,$", "", answer)
    answer = answer.strip().strip(".")
    if re.fullmatch(r"-?\d+\.0+", answer):
        return str(int(float(answer)))
    if re.fullmatch(r"-?\d+\.\d+", answer):
        return answer.rstrip("0").rstrip(".")
    if re.fullmatch(r"[ivxlcdm]+", answer, flags=re.IGNORECASE):
        return answer.upper()
    return answer


def extract_final_answer(text: str) -> str:
    """Extract boxed answers, final-answer phrases, or last non-empty line."""
    boxed = extract_boxed_answer(text)
    if boxed:
        return normalize_answer(boxed)

    patterns = [
        r"final answer\s*(?:is|:)\s*([^\n]+)",
        r"answer\s*(?:is|:)\s*([^\n]+)",
        r"therefore[, ]+([^\n]+)",
    ]
    for pattern in patterns:
        match = re.search(pattern, text, flags=re.IGNORECASE)
        if match:
            return normalize_answer(match.group(1))

    lines = [line.strip() for line in text.splitlines() if line.strip()]
    return normalize_answer(lines[-1]) if lines else ""


def classify_problem(problem: str) -> str:
    """Assign a coarse challenge family from prompt text."""
    text = problem.lower()
    if "roman" in text or re.search(r"\b[ivxlcdm]{2,}\b", problem):
        return "numeral"
    if any(unit in text for unit in UNIT_FACTORS):
        if "convert" in text or " in " in text or " to " in text:
            return "unit_conversion"
    if any(word in text for word in ("bit", "binary", "xor", " and ", " or ")):
        return "bit_manipulation"
    if any(word in text for word in ("cipher", "caesar", "encrypt", "decrypt", "shift")):
        return "cipher"
    if "gravity" in text or "planet" in text or "weight" in text:
        return "gravity"
    if "solve" in text or re.search(r"\bx\s*[+\-*/=]", text):
        return "equation_symbolic"
    if re.search(r"\d+\s*[+\-*/]\s*\d+", text):
        return "equation_numeric"
    return "unknown"


class HybridSolver:
    """Try deterministic reasoning first, then real LLM fallback."""

    def __init__(
        self,
        llm_fn: LLMFn | None = None,
        use_model_fallback: bool = True,
        model_temperature: float = 0.2,
        model_max_tokens: int = 768,
    ):
        self.llm_fn = llm_fn
        self.use_model_fallback = use_model_fallback
        self.model_temperature = model_temperature
        self.model_max_tokens = model_max_tokens

    def solve(self, problem: str) -> SolverResult:
        """Solve a problem using deterministic solvers, then the real model."""
        problem = str(problem).strip()
        category = classify_problem(problem)
        solvers = [
            solve_roman,
            solve_unit_conversion,
            solve_bit_manipulation,
            solve_caesar_cipher,
            solve_linear_equation,
            solve_arithmetic,
        ]
        for solver in solvers:
            result = solver(problem)
            if result and result.confidence >= 0.90:
                return result

        if self.use_model_fallback:
            return self._solve_with_model(problem, category)

        raise RuntimeError(
            "No deterministic solver produced a high-confidence answer and "
            "real model fallback is disabled."
        )

    def _solve_with_model(self, problem: str, category: str) -> SolverResult:
        if self.llm_fn is None:
            raise RuntimeError("Real model fallback requested but no llm_fn is configured.")

        prompt = (
            "Solve this NVIDIA Nemotron reasoning benchmark problem. "
            "Use concise reasoning. The final response must contain exactly one "
            "answer in \\boxed{...}; do not put explanations inside the box.\n\n"
            f"Problem:\n{problem}"
        )
        raw = self.llm_fn(
            prompt,
            temperature=self.model_temperature,
            max_tokens=self.model_max_tokens,
        )
        answer = extract_final_answer(raw)
        if not answer:
            raise RuntimeError("Real model produced no extractable final answer.")
        return SolverResult(
            answer=answer,
            method="real_nemotron_fallback",
            category=category,
            confidence=0.50,
            used_model=True,
            raw_model_output=raw,
            reasoning="Real Nemotron fallback was used.",
        )


def solve_roman(problem: str) -> SolverResult | None:
    text = problem.strip()
    number_match = re.search(r"\b([1-9]\d{0,3})\b", text)
    if "roman" in text.lower() and number_match:
        value = int(number_match.group(1))
        if 1 <= value <= 3999:
            return SolverResult(
                answer=int_to_roman(value),
                method="deterministic_roman_int_to_numeral",
                category="numeral",
                confidence=0.99,
            )

    roman_match = re.search(r"\b([MDCLXVI]{2,})\b", text, flags=re.IGNORECASE)
    if roman_match and any(word in text.lower() for word in ("integer", "number", "decimal")):
        value = roman_to_int(roman_match.group(1))
        if value:
            return SolverResult(
                answer=str(value),
                method="deterministic_roman_numeral_to_int",
                category="numeral",
                confidence=0.99,
            )
    return None


def int_to_roman(value: int) -> str:
    result = []
    for amount, numeral in ROMAN_VALUES:
        while value >= amount:
            result.append(numeral)
            value -= amount
    return "".join(result)


def roman_to_int(value: str) -> int:
    value = value.upper()
    index = 0
    total = 0
    lookup = dict((roman, amount) for amount, roman in ROMAN_VALUES)
    while index < len(value):
        if index + 1 < len(value) and value[index : index + 2] in lookup:
            total += lookup[value[index : index + 2]]
            index += 2
        elif value[index] in lookup:
            total += lookup[value[index]]
            index += 1
        else:
            return 0
    return total if int_to_roman(total) == value else 0


def solve_unit_conversion(problem: str) -> SolverResult | None:
    pattern = (
        r"(-?\d+(?:\.\d+)?)\s*([A-Za-z]+)\s+"
        r"(?:to|in|as)\s+([A-Za-z]+)"
    )
    match = re.search(pattern, problem, flags=re.IGNORECASE)
    if not match:
        return None
    value = float(match.group(1))
    from_unit = match.group(2).lower()
    to_unit = match.group(3).lower()
    if from_unit not in UNIT_FACTORS or to_unit not in UNIT_FACTORS:
        return None
    converted = value * UNIT_FACTORS[from_unit] / UNIT_FACTORS[to_unit]
    return SolverResult(
        answer=format_number(converted),
        method="deterministic_unit_conversion",
        category="unit_conversion",
        confidence=0.96,
        metadata={"from_unit": from_unit, "to_unit": to_unit},
    )


def solve_bit_manipulation(problem: str) -> SolverResult | None:
    text = problem.lower()
    binaries = re.findall(r"\b[01]{2,}\b", problem)
    if not binaries:
        return None

    if "not" in text and len(binaries) >= 1:
        width = len(binaries[0])
        value = int(binaries[0], 2)
        answer = value ^ ((1 << width) - 1)
        return _binary_result(answer, width, "deterministic_binary_not")

    if len(binaries) >= 2:
        a, b = int(binaries[0], 2), int(binaries[1], 2)
        width = max(len(binaries[0]), len(binaries[1]))
        if "xor" in text or "^" in problem:
            return _binary_result(a ^ b, width, "deterministic_binary_xor")
        if " and " in text or "&" in problem:
            return _binary_result(a & b, width, "deterministic_binary_and")
        if " or " in text or "|" in problem:
            return _binary_result(a | b, width, "deterministic_binary_or")
    return None


def _binary_result(value: int, width: int, method: str) -> SolverResult:
    return SolverResult(
        answer=format(value, f"0{width}b"),
        method=method,
        category="bit_manipulation",
        confidence=0.95,
    )


def solve_caesar_cipher(problem: str) -> SolverResult | None:
    text = problem.lower()
    if not any(word in text for word in ("caesar", "shift", "cipher")):
        return None
    shift_match = re.search(r"shift(?:ed)?(?: by)?\s*(-?\d+)", text)
    quoted = re.findall(r"['\"]([A-Za-z ]+)['\"]", problem)
    if not shift_match or not quoted:
        return None
    shift = int(shift_match.group(1))
    source = quoted[-1]
    decrypt = "decrypt" in text or "decode" in text
    if decrypt:
        shift = -shift
    return SolverResult(
        answer=caesar_shift(source, shift),
        method="deterministic_caesar_cipher",
        category="cipher",
        confidence=0.94,
    )


def caesar_shift(text: str, shift: int) -> str:
    chars = []
    for char in text:
        if char.isalpha():
            base = ord("A") if char.isupper() else ord("a")
            chars.append(chr(base + ((ord(char) - base + shift) % 26)))
        else:
            chars.append(char)
    return "".join(chars)


def solve_linear_equation(problem: str) -> SolverResult | None:
    text = problem.replace(" ", "")
    match = re.search(r"solve(?:forx)?:?([+-]?\d*)x([+-]\d+)?=([+-]?\d+)", text, re.I)
    if not match:
        match = re.search(r"([+-]?\d*)x([+-]\d+)?=([+-]?\d+)", text, re.I)
    if not match:
        return None
    coeff_text, offset_text, rhs_text = match.groups()
    if coeff_text in ("", "+"):
        coeff = 1
    elif coeff_text == "-":
        coeff = -1
    else:
        coeff = int(coeff_text)
    if coeff == 0:
        return None
    offset = int(offset_text or 0)
    rhs = int(rhs_text)
    x = (rhs - offset) / coeff
    return SolverResult(
        answer=format_number(x),
        method="deterministic_linear_equation",
        category="equation_symbolic",
        confidence=0.95,
    )


def solve_arithmetic(problem: str) -> SolverResult | None:
    expr = _extract_arithmetic_expression(problem)
    if not expr:
        return None
    try:
        value = safe_eval_arithmetic(expr)
    except (ValueError, ZeroDivisionError, SyntaxError):
        return None
    return SolverResult(
        answer=format_number(value),
        method="deterministic_arithmetic",
        category="equation_numeric",
        confidence=0.93,
    )


def _extract_arithmetic_expression(problem: str) -> str | None:
    candidates = re.findall(r"[-+*/().\d\s]{3,}", problem)
    candidates = [c.strip() for c in candidates if re.search(r"\d\s*[-+*/]\s*\d", c)]
    if not candidates:
        return None
    return max(candidates, key=len)


ALLOWED_BINOPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
}
ALLOWED_UNARY = {ast.UAdd: operator.pos, ast.USub: operator.neg}


def safe_eval_arithmetic(expr: str) -> float:
    tree = ast.parse(expr, mode="eval")
    return float(_eval_node(tree.body))


def _eval_node(node: ast.AST) -> float:
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return float(node.value)
    if isinstance(node, ast.BinOp) and type(node.op) in ALLOWED_BINOPS:
        return ALLOWED_BINOPS[type(node.op)](_eval_node(node.left), _eval_node(node.right))
    if isinstance(node, ast.UnaryOp) and type(node.op) in ALLOWED_UNARY:
        return ALLOWED_UNARY[type(node.op)](_eval_node(node.operand))
    raise ValueError(f"Unsupported arithmetic expression: {ast.dump(node)}")


def format_number(value: float) -> str:
    if math.isfinite(value) and abs(value - round(value)) < 1e-9:
        return str(int(round(value)))
    return f"{value:.10g}"
