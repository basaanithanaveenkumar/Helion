"""Deterministic binary ORM verifier for symbolic and numeric math answers."""

import ast
import math
import re
from fractions import Fraction

_BOXED_MARKER = r"\boxed{"
_FRAC_RE = re.compile(r"\\(?:d|t)?frac")
_WS_RE = re.compile(r"\s+")
Number = Fraction | float


def _read_braced(text: str, open_idx: int) -> tuple[str, int] | None:
    """Read a balanced ``{...}`` group starting at ``open_idx``, honoring escaped braces."""
    if open_idx >= len(text) or text[open_idx] != "{":
        return None
    depth = 1
    idx = open_idx + 1
    while idx < len(text):
        char = text[idx]
        if char == "\\":
            idx += 2
            continue
        if char == "{":
            depth += 1
        elif char == "}":
            depth -= 1
            if depth == 0:
                return text[open_idx + 1 : idx], idx + 1
        idx += 1
    return None


def _expand_latex_fracs(expr: str) -> str:
    """Convert ``\\frac{a}{b}`` (including nested fractions) into ``((a)/(b))``."""
    out: list[str] = []
    idx = 0
    while idx < len(expr):
        match = _FRAC_RE.match(expr, idx)
        if match is not None:
            num_group = _read_braced(expr, match.end())
            if num_group is not None:
                num_raw, next_idx = num_group
                den_group = _read_braced(expr, next_idx)
                if den_group is not None:
                    den_raw, end_idx = den_group
                    num_exp = _expand_latex_fracs(num_raw)
                    den_exp = _expand_latex_fracs(den_raw)
                    out.append(f"(({num_exp})/({den_exp}))")
                    idx = end_idx
                    continue
        out.append(expr[idx])
        idx += 1
    return "".join(out)


def _normalize_expr(expr: str) -> str:
    """Normalize lightweight LaTeX arithmetic into Python expression syntax."""
    cleaned = expr.strip().strip("$")
    cleaned = cleaned.replace(r"\left", "").replace(r"\right", "")
    cleaned = cleaned.replace(r"\cdot", "*").replace(r"\times", "*").replace("^", "**")
    cleaned = cleaned.replace(r"\{", "").replace(r"\}", "")
    cleaned = _expand_latex_fracs(cleaned)
    return _WS_RE.sub("", cleaned)


class MathSymbolicReward:
    """Scores math responses 1.0 iff extracted ``\\boxed{...}`` matches reference value."""

    def __init__(self, max_exponent: int = 100, rel_tol: float = 1e-9) -> None:
        """Configure safe exponent cap and float fallback tolerance."""
        self.max_exponent = max_exponent
        self.rel_tol = rel_tol

    def extract_boxed(self, text: str) -> str | None:
        """Extract the last balanced ``\\boxed{...}`` expression, or None if absent."""
        last_match: str | None = None
        cursor = 0
        while True:
            pos = text.find(_BOXED_MARKER, cursor)
            if pos == -1:
                break
            open_brace = pos + len(_BOXED_MARKER) - 1
            group = _read_braced(text, open_brace)
            if group is None:
                break
            content, next_pos = group
            last_match = content.strip()
            cursor = next_pos
        return last_match

    def _eval_node(self, node: ast.AST) -> Number:
        """Safely evaluate a restricted arithmetic AST node without ``eval()``."""
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
            if isinstance(node.value, bool):
                raise ValueError("Boolean constants are not allowed.")
            return Fraction(str(node.value))
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
            operand = self._eval_node(node.operand)
            return operand if isinstance(node.op, ast.UAdd) else -operand
        if isinstance(node, ast.BinOp):
            return self._eval_binop(node)
        raise ValueError(f"Unsupported AST node: {type(node).__name__}")

    def _eval_binop(self, node: ast.BinOp) -> Number:
        """Evaluate a safe binary arithmetic operation with exponent bounds."""
        left = self._eval_node(node.left)
        right = self._eval_node(node.right)
        if isinstance(node.op, ast.Add):
            return left + right
        if isinstance(node.op, ast.Sub):
            return left - right
        if isinstance(node.op, ast.Mult):
            return left * right
        if isinstance(node.op, ast.Div):
            if right == 0:
                raise ZeroDivisionError("Division by zero.")
            return left / right
        if isinstance(node.op, ast.Pow):
            exp_val = float(right)
            if not math.isfinite(exp_val) or abs(exp_val) > self.max_exponent:
                raise ValueError(f"Exponent exceeds safe cap {self.max_exponent}.")
            if (
                isinstance(left, Fraction)
                and isinstance(right, Fraction)
                and right.denominator == 1
            ):
                return left ** int(right.numerator)
            result = float(left) ** exp_val
            if isinstance(result, complex) or not math.isfinite(result):
                raise ValueError("Exponentiation produced a non-real or non-finite result.")
            return float(result)
        raise ValueError(f"Unsupported binary operator: {type(node.op).__name__}")

    def _parse_numeric(self, raw: str) -> Number | None:
        """Parse a normalized arithmetic expression into an exact Fraction or float."""
        expr = _normalize_expr(raw)
        if not expr:
            return None
        try:
            tree = ast.parse(expr, mode="eval")
            value = self._eval_node(tree.body)
        except (SyntaxError, ValueError, ZeroDivisionError, OverflowError):
            return None
        if isinstance(value, float) and not math.isfinite(value):
            return None
        return value

    def score(self, response: str, reference: str) -> float:
        """Return 1.0 when response's final answer equals reference mathematically, else 0.0."""
        extracted = self.extract_boxed(response)
        if extracted is None:
            return 0.0
        pred_val = self._parse_numeric(extracted)
        ref_val = self._parse_numeric(reference)
        if pred_val is not None and ref_val is not None:
            if isinstance(pred_val, Fraction) and isinstance(ref_val, Fraction):
                return 1.0 if pred_val == ref_val else 0.0
            is_equal = math.isclose(
                float(pred_val), float(ref_val), rel_tol=self.rel_tol, abs_tol=1e-12
            )
            return 1.0 if is_equal else 0.0
        return 1.0 if _normalize_expr(extracted) == _normalize_expr(reference) else 0.0

    def score_batch(self, responses: list[str], references: list[str]) -> list[float]:
        """Score aligned lists of responses and references with strict binary ORM."""
        if len(responses) != len(references):
            raise ValueError(
                f"Length mismatch: {len(responses)} responses vs {len(references)} references."
            )
        return [self.score(resp, ref) for resp, ref in zip(responses, references, strict=True)]
