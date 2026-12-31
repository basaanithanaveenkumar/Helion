"""Deterministic binary ORM verifier running Python unit tests in an isolated subprocess."""

import math
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

_CODE_BLOCK_RE = re.compile(r"```(?:python|py)?\s*\n(.*?)```", re.DOTALL | re.IGNORECASE)


class CodeExecutionReward:
    """Scores Python code 1.0 iff candidate code and assertion tests exit with code 0."""

    def __init__(self, timeout_sec: float = 2.0) -> None:
        """Configure subprocess timeout in seconds (must be positive)."""
        if isinstance(timeout_sec, bool) or not isinstance(timeout_sec, (int, float)):
            raise ValueError(f"timeout_sec must be a positive number, got {timeout_sec!r}.")
        if not math.isfinite(timeout_sec) or timeout_sec <= 0.0:
            raise ValueError(f"timeout_sec must be finite and > 0, got {timeout_sec!r}.")
        self.timeout_sec = float(timeout_sec)

    def extract_code(self, response: str) -> str:
        """Extract the first fenced Python block or return raw response text."""
        match = _CODE_BLOCK_RE.search(response)
        if match is not None:
            return match.group(1).strip()
        return response.strip()

    def score_detailed(self, response: str, test_code: str) -> dict[str, Any]:
        """Execute candidate code with test assertions and return reward, status, error_summary."""
        candidate = self.extract_code(response)
        script = f"{candidate}\n\n{test_code}\n"
        env = {"PATH": os.environ.get("PATH", "")}
        with tempfile.TemporaryDirectory() as tmpdir:
            script_path = Path(tmpdir) / "verify.py"
            script_path.write_text(script, encoding="utf-8")
            try:
                proc = subprocess.run(
                    [sys.executable, "-I", str(script_path)],
                    cwd=tmpdir,
                    env=env,
                    capture_output=True,
                    text=True,
                    timeout=self.timeout_sec,
                    check=False,
                )
            except subprocess.TimeoutExpired:
                return {
                    "reward": 0.0,
                    "status": "timeout",
                    "error_summary": f"Execution exceeded {self.timeout_sec:.2f}s timeout.",
                }
        if proc.returncode == 0:
            return {"reward": 1.0, "status": "passed", "error_summary": ""}
        stderr = (proc.stderr or "").strip()
        status = "syntax_error" if "SyntaxError" in stderr else "failed"
        summary = stderr.splitlines()[-1] if stderr else f"Non-zero exit code {proc.returncode}."
        return {"reward": 0.0, "status": status, "error_summary": summary}

    def score(self, response: str, test_code: str) -> float:
        """Return 1.0 iff isolated execution exits 0, else 0.0 (zero partial credit)."""
        return float(self.score_detailed(response, test_code)["reward"])

    def score_batch(self, responses: list[str], test_codes: list[str]) -> list[float]:
        """Score aligned lists of candidate code responses and unit test suites."""
        if len(responses) != len(test_codes):
            raise ValueError(
                f"Length mismatch: {len(responses)} responses vs {len(test_codes)} test suites."
            )
        return [self.score(resp, tests) for resp, tests in zip(responses, test_codes, strict=True)]
