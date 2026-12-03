"""Shared helpers for the data scripts (download, manifests, EDA, LM corpus).

Stdlib + numpy only. Nothing here prints dataset content: callers must keep
console output and reports to aggregate statistics (counts, rates, histograms).
"""

from __future__ import annotations

import json
import os
import sys
from dataclasses import fields
from pathlib import Path

from .textnorm import OrthographyOptions

REPO_ROOT = Path(__file__).resolve().parents[2]


def ensure_utf8_stdout() -> None:
    """Windows consoles default to cp1252; avoid UnicodeEncodeError on char tables."""
    for s in (sys.stdout, sys.stderr):
        try:
            s.reconfigure(encoding="utf-8", errors="replace")  # type: ignore[attr-defined]
        except Exception:
            pass


def load_registry(path: Path | str | None = None) -> dict[str, dict]:
    path = Path(path) if path else REPO_ROOT / "configs" / "datasets.json"
    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    return data.get("datasets", data)


def load_orthography(path: Path | str | None = None) -> tuple[OrthographyOptions, bool]:
    """Return (OrthographyOptions, lowercase) from configs/orthography.json."""
    path = Path(path) if path else REPO_ROOT / "configs" / "orthography.json"
    if not Path(path).exists():
        return OrthographyOptions(), True
    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    known = {f.name for f in fields(OrthographyOptions)}
    kwargs = {k: v for k, v in data.items() if k in known}
    return OrthographyOptions(**kwargs), bool(data.get("lowercase", True))


def load_dotenv_key(name: str = "MDC_API_KEY", search: list[Path] | None = None) -> tuple[str | None, str]:
    """Return (value, origin) for ``name`` from the environment or a .env file.

    Never log the value. ``origin`` is 'env', '.env' or 'missing'.
    """
    v = os.environ.get(name)
    if v:
        return v, "env"
    for d in search or [Path.cwd(), REPO_ROOT]:
        p = Path(d) / ".env"
        if not p.is_file():
            continue
        try:
            for line in p.read_text(encoding="utf-8").splitlines():
                line = line.strip()
                if not line or line.startswith("#") or "=" not in line:
                    continue
                k, _, val = line.partition("=")
                k = k.strip().removeprefix("export ").strip()
                if k == name:
                    val = val.strip().strip('"').strip("'")
                    if val:
                        return val, ".env"
        except OSError:
            continue
    return None, "missing"


def percentiles(values, qs=(5, 25, 50, 75, 95)) -> dict[str, float]:
    import numpy as np

    a = np.asarray([v for v in values if v is not None], dtype=float)
    if a.size == 0:
        return {f"p{q}": float("nan") for q in qs} | {"mean": float("nan"), "max": float("nan"), "n": 0}
    out = {f"p{q}": float(np.percentile(a, q)) for q in qs}
    out["mean"] = float(a.mean())
    out["max"] = float(a.max())
    out["n"] = int(a.size)
    return out


# Language labels: the dev metadata may carry ISO codes or names. Map names to codes
# with conservative keyword rules; unknown labels pass through lowercased.
_LANG_KEYWORDS = [
    ("huasteca", "nhw"),
    ("western sierra", "nhi"),
    ("zacatl", "nhi"),
    ("tetelancingo", "nhi"),
    ("highland puebla", "azz"),
    ("sierra norte", "azz"),
    ("cuetzalan", "azz"),
    ("orizaba", "nlv"),
    ("zongolica", "nlv"),
    ("central puebla", "ncx"),
]


def canon_lang(label: str, lang_map: dict[str, str] | None = None) -> str:
    raw = (label or "").strip()
    if lang_map and raw in lang_map:
        return lang_map[raw]
    low = raw.lower()
    if lang_map and low in lang_map:
        return lang_map[low]
    for kw, code in _LANG_KEYWORDS:
        if kw in low:
            return code
    return low or "unk"


def parse_kv_list(items: list[str] | None) -> dict[str, str]:
    out: dict[str, str] = {}
    for it in items or []:
        for part in it.split(","):
            if "=" in part:
                k, v = part.split("=", 1)
                out[k.strip()] = v.strip()
    return out
