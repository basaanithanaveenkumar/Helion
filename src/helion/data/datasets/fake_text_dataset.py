"""Local offline text/JSONL dataset for deterministic testing and local runs."""

import json
from collections.abc import Iterator
from pathlib import Path
from typing import Any

from helion.core.registry import DATASETS
from helion.data.licensing.license_filter import LicenseFilter
from helion.data.licensing.license_policy import LicensePolicy


@DATASETS.register("local_text")
class FakeTextDataset:
    """Reads text documents from local ``.txt`` or ``.jsonl`` files without network access."""

    def __init__(
        self,
        name: str,
        path: str | Path,
        domain: str = "english",
        license: str = "mit",
        text_field: str = "text",
        license_field: str | None = None,
        policy: LicensePolicy | None = None,
        max_bytes: int | None = None,
    ) -> None:
        """Validate license and path for offline deterministic reading."""
        self.policy = policy if policy is not None else LicensePolicy.from_yaml()
        self.policy.assert_allowed([license], source_name=name)
        self.path = Path(path)
        if not self.path.is_file():
            raise FileNotFoundError(f"Local text dataset file not found: {self.path}")
        self.name = name
        self.domain = domain
        self.license = license
        self.text_field = text_field
        self.max_bytes = max_bytes
        self._record_filter = (
            LicenseFilter(policy=self.policy, license_field=license_field)
            if license_field
            else None
        )

    def __iter__(self) -> Iterator[dict[str, Any]]:
        """Yield ``{"text": str, "domain": str, "source": str, "num_bytes": int}``."""
        bytes_yielded = 0
        is_jsonl = self.path.suffix.lower() == ".jsonl"
        with self.path.open("r", encoding="utf-8") as handle:
            for line in handle:
                stripped = line.strip()
                if not stripped:
                    continue
                if is_jsonl:
                    record = json.loads(stripped)
                    if self._record_filter is not None and not self._record_filter(record):
                        continue
                    text = str(record.get(self.text_field, ""))
                    domain = str(record.get("domain", self.domain))
                else:
                    text = stripped
                    domain = self.domain
                if not text:
                    continue
                num_bytes = len(text.encode("utf-8"))
                if self.max_bytes is not None and bytes_yielded >= self.max_bytes:
                    break
                bytes_yielded += num_bytes
                yield {
                    "text": text,
                    "domain": domain,
                    "source": self.name,
                    "num_bytes": num_bytes,
                }
