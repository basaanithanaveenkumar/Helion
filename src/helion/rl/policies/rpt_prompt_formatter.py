"""Prompt templates and balanced-brace extraction for RPT next-token reasoning."""

from typing import ClassVar, Literal

PromptTemplateName = Literal["v0", "v1", "v2", "v3", "v4", "v5", "v6"]

_THINK_CLOSE_TAG = "</think>"
_BOXED_PREFIX = r"\boxed{"


def _extract_balanced_after(text: str, start_idx: int) -> tuple[str | None, int]:
    """Read balanced braces starting at ``start_idx`` right after ``\\boxed{``."""
    depth = 1
    idx = start_idx
    length = len(text)
    while idx < length and depth > 0:
        char = text[idx]
        if char == "\\" and idx + 1 < length and text[idx + 1] in ("{", "}"):
            idx += 2
            continue
        if char == "{":
            depth += 1
        elif char == "}":
            depth -= 1
        idx += 1
    if depth != 0:
        return None, length
    return text[start_idx : idx - 1], idx


class RptPromptFormatter:
    """Formats Appendix D Table 10 RPT prompts and extracts ``\\boxed{...}`` predictions."""

    TEMPLATES: ClassVar[dict[str, str]] = {
        "v0": (
            "Given the preceding context, reason step by step inside <think>...</think> "
            "tags and predict the next token(s) inside \\boxed{{}}.\n\n"
            "Context:\n{context}\n\nNext token prediction:"
        ),
        "v1": (
            "Continue the following text. First think carefully inside <think>...</think>, "
            "then place your exact next-token prediction in \\boxed{{}}.\n\n"
            "{context}"
        ),
        "v2": (
            "You are completing a document token by token. Analyze grammar, facts, and "
            "style inside <think>...</think>. Output the continuation in \\boxed{{}}.\n\n"
            "Prefix:\n{context}"
        ),
        "v3": (
            "Read the prefix carefully. Inside <think>...</think>, propose candidate "
            "continuations and select the most accurate one. Wrap the final prediction "
            "in \\boxed{{}}.\n\n{context}"
        ),
        "v4": (
            "Predict what immediately follows the text below. Explain your reasoning "
            "within <think>...</think> and give the final answer inside \\boxed{{}}.\n\n"
            "Text:\n{context}"
        ),
        "v5": (
            "Perform next-token reasoning on the given passage. Use <think>...</think> "
            "for your scratchpad, then put the predicted next token(s) in \\boxed{{}}.\n\n"
            "{context}\n"
        ),
        "v6": (
            "Complete the prefix below by reasoning explicitly inside <think>...</think> "
            "and reporting the exact predicted continuation within \\boxed{{}}.\n\n"
            "Context:\n{context}"
        ),
    }

    def __init__(self, template: PromptTemplateName = "v0") -> None:
        """Initialize the formatter with one of the Table 10 prompt templates."""
        if template not in self.TEMPLATES:
            valid = sorted(self.TEMPLATES.keys())
            raise ValueError(f"Unknown RPT prompt template {template!r}. Expected one of {valid}.")
        self.template = template

    def format_prompt(self, context: str) -> str:
        """Format a pretraining text prefix into an RPT next-token reasoning prompt."""
        return self.TEMPLATES[self.template].format(context=context)

    def extract_prediction(
        self,
        response: str,
        require_think_close: bool = True,
    ) -> tuple[str | None, bool]:
        """Extract the last balanced-brace ``\\boxed{...}`` prediction after ``</think>``.

        Returns ``(prediction, is_valid)``. When ``require_think_close`` is True and
        ``</think>`` is absent, returns ``(None, False)``. Nested braces such as
        ``\\boxed{\\frac{1}{2}}`` are preserved intact.
        """
        close_idx = response.rfind(_THINK_CLOSE_TAG)
        if close_idx == -1:
            if require_think_close:
                return None, False
            search_text = response
        else:
            search_text = response[close_idx + len(_THINK_CLOSE_TAG) :]

        last_prediction: str | None = None
        cursor = 0
        prefix_len = len(_BOXED_PREFIX)
        while True:
            found = search_text.find(_BOXED_PREFIX, cursor)
            if found == -1:
                break
            content, next_cursor = _extract_balanced_after(search_text, found + prefix_len)
            if content is not None:
                last_prediction = content
                cursor = next_cursor
            else:
                cursor = found + prefix_len
        if last_prediction is None:
            return None, False
        return last_prediction, True
