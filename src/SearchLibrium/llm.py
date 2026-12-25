"""LLM-assisted experiment setup for SearchLibrium.

The idea is deliberately simple:

1. you point the assistant at a data file and tell it the response column;
2. it profiles the file, infers the long-format choice roles (choice / alt /
   choice id / individual id), classifies variables as alternative-specific or
   individual-specific, and prunes unusable columns;
3. it proposes model classes, variables, a constraint hierarchy and objectives;
4. it builds the normal :class:`~SearchLibrium.search.Parameters` object and
   runs the ordinary SearchLibrium search;
5. after a run it diagnoses common failures (non-convergence, singular design,
   class collapse, all-insignificant specifications) and proposes constraint
   or search-budget updates for the next round.

The LLM is **optional**.  If no provider is configured, an offline deterministic
planner performs the same steps with heuristics.  If a provider *is*
configured, the LLM receives only the data schema / summary statistics by
default - never the rows - and returns a JSON plan which is validated against
the actual columns before it is used.  Nothing about the core search depends on
network access.

Supported providers
-------------------
``openai`` (or any OpenAI-compatible endpoint via ``base_url``), ``anthropic``,
``ollama`` and ``offline``.  Configuration comes from ``LLMConfig`` arguments
or the standard environment variables (``OPENAI_API_KEY``,
``ANTHROPIC_API_KEY``, ``OLLAMA_HOST``, ``SEARCHLIBRIUM_LLM_PROVIDER``,
``SEARCHLIBRIUM_LLM_MODEL``).

Quick start
-----------
>>> from SearchLibrium import ExperimentAssistant
>>> exp = ExperimentAssistant(
...     data=r"C:\\data\\mode_choice.csv",
...     response="choice",
... )
>>> plan = exp.plan()                 # uses the LLM if configured
>>> best = exp.run(plan)              # ordinary SearchLibrium search
>>> issues = exp.diagnose(best)       # machine-readable problem list
>>> plan = exp.revise(issues)         # apply suggested constraint updates
>>> best = exp.run(plan)              # retry with the revised plan

Interactive setup
-----------------
>>> exp.chat()                        # asks for path, response, models, ...
"""

from __future__ import annotations

import json
import logging
import os
import re
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

__all__ = [
    "DataProfile",
    "DataRoles",
    "ExperimentAssistant",
    "ExperimentPlan",
    "Issue",
    "LLMClient",
    "LLMConfig",
    "LLMUnavailable",
    "infer_data_roles",
    "profile_frame",
    "read_table",
    "find_local_models",
]


def find_local_models(
    *directories: str | os.PathLike,
    recursive: bool = True,
) -> list[Path]:
    """Find downloaded ``.gguf`` models in common local locations.

    Useful for choosing a ``model_path`` without remembering where LM Studio,
    Ollama, Hugging Face or a manual download put the file.  Pass extra
    directories if your models live elsewhere.  No network access is used.
    """
    candidates = [Path(d) for d in directories if d]
    if not candidates:
        env_dir = os.environ.get("SEARCHLIBRIUM_LLM_MODEL_DIR")
        candidates = [
            Path(env_dir) if env_dir else None,
            Path.cwd() / "models",
            Path.home() / "models",
            Path.home() / ".cache" / "lm-studio" / "models",
            Path.home() / ".cache" / "huggingface" / "hub",
            Path("C:/models"),
        ]
    found: list[Path] = []
    for root in candidates:
        if root is None or not root.exists():
            continue
        try:
            pattern = "**/*.gguf" if recursive else "*.gguf"
            found.extend(sorted(root.glob(pattern)))
        except (OSError, PermissionError):
            continue
    # de-duplicate while preserving sorted order
    return sorted(set(found), key=lambda p: str(p).lower())


def _json_default(value: Any):
    """Make numpy/pandas scalars JSON-safe for provider payloads."""
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, (pd.Timestamp, pd.Timedelta)):
        return str(value)
    if isinstance(value, Path):
        return str(value)
    raise TypeError(f"Object of type {type(value).__name__} is not JSON serializable")


# ---------------------------------------------------------------------------
# LLM plumbing
# ---------------------------------------------------------------------------

class LLMUnavailable(RuntimeError):
    """Raised when an LLM call is requested but no provider is configured."""


@dataclass
class LLMConfig:
    """Connection settings for an optional LLM provider.

    Parameters
    ----------
    provider : {"offline", "local", "openai", "anthropic", "ollama", "custom"}
        ``"offline"`` uses the deterministic planner and never makes a network
        call.  ``"local"`` runs a downloaded GGUF model through
        ``llama-cpp-python``.  ``"custom"`` is an OpenAI-compatible endpoint at
        ``base_url``.
    model : str, optional
        Provider model name.  Defaults are chosen per provider.
    model_path : str, optional
        Path to a local ``.gguf`` model for ``provider="local"``.  Can also be
        supplied through ``SEARCHLIBRIUM_LLM_MODEL_PATH``.
    api_key : str, optional
        Key.  Defaults to the usual environment variable for the provider.
    base_url : str, optional
        Override the endpoint (useful for Azure/OpenRouter/vLLM/Ollama).
    n_ctx, n_gpu_layers, n_threads : int
        llama.cpp runtime settings for a local model.  ``n_gpu_layers=-1``
        offloads all layers to a GPU when the build supports it.
    send_data : bool
        If True, include a tiny raw sample in the prompt.  Default False:
        only column names, dtypes and summary statistics leave the machine.
    """

    provider: str = "offline"
    model: str | None = None
    model_path: str | None = None
    api_key: str | None = None
    base_url: str | None = None
    temperature: float = 0.1
    max_tokens: int = 2500
    timeout: float = 45.0
    send_data: bool = False
    n_ctx: int = 4096
    n_gpu_layers: int = 0
    n_threads: int | None = None
    chat_format: str | None = None
    seed: int | None = None
    extra_headers: dict[str, str] = field(default_factory=dict)

    def __post_init__(self):
        self.provider = str(self.provider or "offline").strip().lower()
        if self.provider in ("none", "disabled", "heuristic", "rules"):
            self.provider = "offline"
        if self.provider in ("llama_cpp", "llama-cpp", "llamacpp", "gguf",
                             "local_gguf", "local-gguf"):
            self.provider = "local"
        if self.model_path is None:
            self.model_path = os.environ.get("SEARCHLIBRIUM_LLM_MODEL_PATH")
        # A .gguf model passed as ``model`` is an unambiguous local request.
        if (self.provider == "offline" and self.model
                and str(self.model).lower().endswith(".gguf")):
            self.provider = "local"
            self.model_path = self.model_path or self.model
        if self.provider == "local" and self.model_path is None and self.model:
            if str(self.model).lower().endswith(".gguf"):
                self.model_path = self.model
        if self.provider not in ("offline", "local", "openai", "anthropic",
                                 "ollama", "custom"):
            raise ValueError(
                f"Unknown LLM provider {self.provider!r}. Use offline, local, "
                "openai, anthropic, ollama or custom.")
        if self.model is None:
            if self.provider == "local" and self.model_path:
                self.model = Path(self.model_path).name
            else:
                self.model = {
                    "openai": "gpt-4o-mini",
                    "custom": "gpt-4o-mini",
                    "anthropic": "claude-3-5-sonnet-latest",
                    "ollama": "llama3.1",
                    "local": "local-gguf",
                }.get(self.provider)
        if self.api_key is None:
            self.api_key = {
                "openai": os.environ.get("OPENAI_API_KEY"),
                "custom": os.environ.get("OPENAI_API_KEY"),
                "anthropic": os.environ.get("ANTHROPIC_API_KEY"),
                "ollama": os.environ.get("OLLAMA_API_KEY"),
            }.get(self.provider)
        if self.base_url is None:
            self.base_url = {
                "openai": "https://api.openai.com/v1/chat/completions",
                "anthropic": "https://api.anthropic.com/v1/messages",
                "ollama": os.environ.get("OLLAMA_HOST",
                                         "http://localhost:11434").rstrip("/")
                          + "/api/chat",
                "custom": os.environ.get("SEARCHLIBRIUM_LLM_BASE_URL"),
            }.get(self.provider)

    @classmethod
    def from_env(cls) -> "LLMConfig":
        """Build a config from the environment, preferring explicit keys."""
        provider = os.environ.get("SEARCHLIBRIUM_LLM_PROVIDER")
        model_path = os.environ.get("SEARCHLIBRIUM_LLM_MODEL_PATH")
        if not provider:
            if model_path:
                provider = "local"
            elif os.environ.get("OPENAI_API_KEY"):
                provider = "openai"
            elif os.environ.get("ANTHROPIC_API_KEY"):
                provider = "anthropic"
            elif os.environ.get("OLLAMA_HOST"):
                provider = "ollama"
            else:
                provider = "offline"
        return cls(
            provider=provider,
            model=os.environ.get("SEARCHLIBRIUM_LLM_MODEL"),
            model_path=model_path,
            base_url=os.environ.get("SEARCHLIBRIUM_LLM_BASE_URL"),
        )

    @property
    def configured(self) -> bool:
        if self.provider == "offline":
            return False
        if self.provider == "local":
            return bool(self.model_path and Path(self.model_path).exists())
        if self.provider == "ollama":
            return bool(self.base_url)
        if self.provider == "custom":
            return bool(self.base_url and self.api_key)
        return bool(self.api_key)


class LLMClient:
    """Small provider-agnostic chat client using only the standard library."""

    def __init__(self, config: LLMConfig | None = None):
        self.config = config or LLMConfig.from_env()
        self._local_model = None

    @property
    def available(self) -> bool:
        return bool(self.config.configured)

    def chat(
        self,
        messages: Sequence[Mapping[str, str]],
        *,
        response_format: Mapping[str, Any] | None = None,
        timeout: float | None = None,
    ) -> str:
        """Return the assistant text for ``messages``.

        Raises :class:`LLMUnavailable` for the offline provider.  Network and
        protocol errors are surfaced as ``RuntimeError`` so the caller can fall
        back to the deterministic planner.
        """
        if not self.available:
            raise LLMUnavailable(
                "No LLM provider configured. Set SEARCHLIBRIUM_LLM_MODEL_PATH "
                "for a local GGUF model, OPENAI_API_KEY / ANTHROPIC_API_KEY / "
                "OLLAMA_HOST, pass LLMConfig(...), or use the offline planner.")
        provider = self.config.provider
        if provider == "local":
            return self._local_chat(messages, response_format=response_format)
        if provider == "openai" or provider == "custom":
            return self._openai_chat(messages, response_format=response_format,
                                     timeout=timeout)
        if provider == "anthropic":
            return self._anthropic_chat(messages, timeout=timeout)
        if provider == "ollama":
            return self._ollama_chat(messages, response_format=response_format,
                                     timeout=timeout)
        raise LLMUnavailable(f"Unsupported provider {provider!r}")

    # -- HTTP -----------------------------------------------------------
    def _post_json(self, url: str, payload: Mapping[str, Any],
                   headers: Mapping[str, str], timeout: float) -> dict:
        body = json.dumps(payload, default=_json_default).encode("utf-8")
        req = urllib.request.Request(url, data=body, method="POST")
        req.add_header("Content-Type", "application/json")
        for key, value in headers.items():
            req.add_header(key, value)
        try:
            with urllib.request.urlopen(req, timeout=timeout) as response:
                raw = response.read().decode("utf-8")
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="replace")[:1000]
            raise RuntimeError(
                f"LLM request failed ({exc.code}): {detail}") from exc
        except urllib.error.URLError as exc:
            raise RuntimeError(f"LLM request failed: {exc}") from exc
        try:
            return json.loads(raw)
        except json.JSONDecodeError as exc:
            raise RuntimeError(
                f"LLM returned non-JSON response: {raw[:500]}") from exc

    def _local_chat(self, messages, *, response_format=None) -> str:
        """Run a downloaded GGUF model with llama-cpp-python."""
        try:
            from llama_cpp import Llama
        except ImportError as exc:
            raise LLMUnavailable(
                "Local GGUF models require llama-cpp-python. Install it with "
                "`pip install llama-cpp-python` (CPU) or a CUDA/Metal build, "
                "then pass LLMConfig(provider='local', model_path='...gguf')."
            ) from exc
        if not self.config.model_path:
            raise LLMUnavailable(
                "provider='local' needs model_path=... or "
                "SEARCHLIBRIUM_LLM_MODEL_PATH.")
        if self._local_model is None:
            kwargs = {
                "model_path": str(self.config.model_path),
                "n_ctx": int(self.config.n_ctx),
                "n_gpu_layers": int(self.config.n_gpu_layers),
                "verbose": False,
            }
            if self.config.n_threads is not None:
                kwargs["n_threads"] = int(self.config.n_threads)
            if self.config.chat_format:
                kwargs["chat_format"] = str(self.config.chat_format)
            self._local_model = Llama(**kwargs)
        payload = {
            "messages": list(messages),
            "temperature": float(self.config.temperature),
            "max_tokens": int(self.config.max_tokens),
        }
        if self.config.seed is not None:
            payload["seed"] = int(self.config.seed)
        if response_format is not None:
            payload["response_format"] = dict(response_format)
        try:
            try:
                data = self._local_model.create_chat_completion(**payload)
            except TypeError:
                # Older llama-cpp-python builds do not accept response_format.
                payload.pop("response_format", None)
                data = self._local_model.create_chat_completion(**payload)
            return str(data["choices"][0]["message"]["content"])
        except Exception as exc:
            raise RuntimeError(f"Local model call failed: {exc}") from exc

    def _openai_chat(self, messages, *, response_format=None,
                     timeout=None) -> str:
        url = self.config.base_url or "https://api.openai.com/v1/chat/completions"
        if url.rstrip("/").endswith("/v1"):
            url = url.rstrip("/") + "/chat/completions"
        payload = {
            "model": self.config.model,
            "messages": list(messages),
            "temperature": float(self.config.temperature),
            "max_tokens": int(self.config.max_tokens),
        }
        if response_format is not None:
            payload["response_format"] = dict(response_format)
        headers = {"Authorization": f"Bearer {self.config.api_key}"}
        headers.update(self.config.extra_headers)
        data = self._post_json(url, payload, headers,
                               timeout or self.config.timeout)
        try:
            return str(data["choices"][0]["message"]["content"])
        except (KeyError, IndexError, TypeError) as exc:
            raise RuntimeError(f"Unexpected OpenAI response: {data}") from exc

    def _anthropic_chat(self, messages, *, timeout=None) -> str:
        url = self.config.base_url or "https://api.anthropic.com/v1/messages"
        system_parts = [m["content"] for m in messages
                        if m.get("role") == "system"]
        chat_messages = [m for m in messages if m.get("role") != "system"]
        payload = {
            "model": self.config.model,
            "max_tokens": int(self.config.max_tokens),
            "temperature": float(self.config.temperature),
            "messages": chat_messages,
        }
        if system_parts:
            payload["system"] = "\n\n".join(system_parts)
        headers = {
            "x-api-key": str(self.config.api_key),
            "anthropic-version": "2023-06-01",
        }
        headers.update(self.config.extra_headers)
        data = self._post_json(url, payload, headers,
                               timeout or self.config.timeout)
        try:
            return "".join(
                block.get("text", "") for block in data["content"]
                if isinstance(block, dict))
        except (KeyError, TypeError) as exc:
            raise RuntimeError(f"Unexpected Anthropic response: {data}") from exc

    def _ollama_chat(self, messages, *, response_format=None,
                     timeout=None) -> str:
        url = self.config.base_url or "http://localhost:11434/api/chat"
        payload = {
            "model": self.config.model,
            "messages": list(messages),
            "stream": False,
            "options": {"temperature": float(self.config.temperature)},
        }
        if response_format is not None:
            payload["format"] = "json"
        headers = dict(self.config.extra_headers)
        if self.config.api_key:
            headers["Authorization"] = f"Bearer {self.config.api_key}"
        data = self._post_json(url, payload, headers,
                               timeout or self.config.timeout)
        try:
            return str(data["message"]["content"])
        except (KeyError, TypeError) as exc:
            raise RuntimeError(f"Unexpected Ollama response: {data}") from exc


# ---------------------------------------------------------------------------
# Data loading / profiling
# ---------------------------------------------------------------------------

def read_table(path: str | os.PathLike, **kwargs) -> pd.DataFrame:
    """Read a tabular data source from an exact path.

    CSV/TSV, Parquet, pickle, JSON, Excel and Stata are supported.  Unsupported
    extensions fall back to CSV so an unknown text file is still usable.
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Data source not found: {path}")
    if path.is_dir():
        candidates = (sorted(path.glob("*.csv")) + sorted(path.glob("*.parquet"))
                      + sorted(path.glob("*.pkl")) + sorted(path.glob("*.json")))
        if not candidates:
            raise ValueError(f"No supported data file in directory: {path}")
        path = candidates[0]
        logger.info("read_table: using first file in directory: %s", path)

    suffix = path.suffix.lower()
    if suffix in (".csv", ".txt"):
        try:
            return pd.read_csv(path, **kwargs)
        except Exception:
            return pd.read_csv(path, sep=None, engine="python", **kwargs)
    if suffix in (".tsv", ".tab"):
        return pd.read_csv(path, sep="\t", **kwargs)
    if suffix == ".parquet":
        try:
            return pd.read_parquet(path, **kwargs)
        except ImportError as exc:
            raise ImportError(
                "Reading Parquet requires pyarrow or fastparquet. Install one "
                "with `pip install pyarrow`.") from exc
    if suffix in (".pkl", ".pickle"):
        return pd.read_pickle(path, **kwargs)
    if suffix == ".json":
        try:
            return pd.read_json(path, **kwargs)
        except Exception:
            return pd.read_json(path, lines=True, **kwargs)
    if suffix in (".xlsx", ".xls"):
        try:
            return pd.read_excel(path, **kwargs)
        except ImportError as exc:
            raise ImportError(
                "Reading Excel requires openpyxl. Install it with "
                "`pip install openpyxl`.") from exc
    if suffix == ".dta":
        return pd.read_stata(path, **kwargs)
    if suffix == ".feather":
        return pd.read_feather(path, **kwargs)
    logger.warning("Unknown data extension %s; trying CSV", suffix)
    return pd.read_csv(path, **kwargs)


@dataclass
class DataProfile:
    """A compact, JSON-safe summary of a table."""

    path: str | None
    shape: tuple[int, int]
    columns: list[str]
    dtypes: dict[str, str]
    missing: dict[str, float]
    nunique: dict[str, int]
    numeric_summary: dict[str, dict[str, float]]
    sample: list[dict[str, Any]] = field(default_factory=list)

    def to_dict(self, include_sample: bool = False,
                include_path: bool = True) -> dict:
        out = {
            "path": self.path if include_path else None,
            "shape": list(self.shape),
            "columns": list(self.columns),
            "dtypes": dict(self.dtypes),
            "missing": dict(self.missing),
            "nunique": dict(self.nunique),
            "numeric_summary": dict(self.numeric_summary),
        }
        if include_sample:
            out["sample"] = list(self.sample)
        return out

    def summary(self, max_columns: int = 30) -> str:
        lines = [
            f"Data: {self.path or '<in-memory>'}",
            f"Shape: {self.shape[0]:,} rows x {self.shape[1]:,} columns",
            "",
            f"{'column':<28} {'dtype':<12} {'missing':>8} {'unique':>8}",
            "-" * 60,
        ]
        for col in self.columns[:max_columns]:
            lines.append(
                f"{col[:28]:<28} {self.dtypes[col]:<12} "
                f"{self.missing[col]:>7.1%} {self.nunique[col]:>8}")
        if len(self.columns) > max_columns:
            lines.append(f"... {len(self.columns) - max_columns} more columns")
        return "\n".join(lines)


def profile_frame(
    df: pd.DataFrame,
    *,
    path: str | None = None,
    sample_rows: int = 100_000,
    include_sample: bool = False,
) -> DataProfile:
    """Profile a DataFrame without copying the full data into the summary."""
    if not isinstance(df, pd.DataFrame):
        raise TypeError("profile_frame expects a pandas DataFrame")
    head = df.head(int(sample_rows))
    dtypes = {str(c): str(df[c].dtype) for c in df.columns}
    missing = {str(c): float(df[c].isna().mean()) for c in df.columns}
    nunique = {str(c): int(df[c].nunique(dropna=True)) for c in df.columns}
    numeric_summary = {}
    for c in df.columns:
        if pd.api.types.is_numeric_dtype(df[c]):
            vals = pd.to_numeric(df[c], errors="coerce")
            if vals.notna().any():
                numeric_summary[str(c)] = {
                    "mean": float(vals.mean()),
                    "std": float(vals.std()),
                    "min": float(vals.min()),
                    "max": float(vals.max()),
                }
    sample = head.head(5).to_dict(orient="records") if include_sample else []
    return DataProfile(
        path=str(path) if path is not None else None,
        shape=(int(df.shape[0]), int(df.shape[1])),
        columns=[str(c) for c in df.columns],
        dtypes=dtypes,
        missing=missing,
        nunique=nunique,
        numeric_summary=numeric_summary,
        sample=sample,
    )


# ---------------------------------------------------------------------------
# Role inference
# ---------------------------------------------------------------------------

_RESPONSE_CANDIDATES = [
    "choice", "chosen", "selected", "selection", "y", "response",
    "outcome", "decision",
]
_ALT_CANDIDATES = [
    "alt", "alternative", "alternative_id", "alt_id", "mode", "choice_alt",
    "option", "product", "brand",
]
_CHOICE_ID_CANDIDATES = [
    "choice_id", "choiceid", "case_id", "caseid", "case", "task_id",
    "task", "obs_id", "observation_id", "situation_id", "scenario_id",
]
_IND_ID_CANDIDATES = [
    "ind_id", "indid", "individual_id", "individual", "person_id",
    "person", "panel_id", "panel", "respondent_id", "respondent",
    "household_id", "id",
]


def _find_column(df: pd.DataFrame, candidates: Sequence[str],
                 explicit: str | None = None) -> str | None:
    if explicit is not None:
        if explicit in df.columns:
            return explicit
        raise KeyError(f"Column {explicit!r} not found in data")
    lower = {str(c).lower(): str(c) for c in df.columns}
    for name in candidates:
        if name.lower() in lower:
            return lower[name.lower()]
    for name in candidates:
        token = name.lower()
        if len(token) < 3:
            continue
        for col_lower, col in lower.items():
            if token in col_lower:
                return col
    return None


def _coerce_binary_response(series: pd.Series) -> tuple[pd.Series, str]:
    if pd.api.types.is_bool_dtype(series):
        return series.astype(int), "choice"
    values = series.dropna()
    unique = set(values.unique().tolist())
    if unique.issubset({0, 1, 0.0, 1.0}):
        return pd.to_numeric(series, errors="coerce").fillna(0).astype(int), "choice"
    lowered = {str(v).strip().lower() for v in unique}
    if lowered.issubset({"yes", "no", "true", "false", "1", "0"}):
        mapping = {"yes": 1, "true": 1, "1": 1,
                   "no": 0, "false": 0, "0": 0}
        return series.astype(str).str.strip().str.lower().map(mapping).fillna(0).astype(int), "choice"
    if pd.api.types.is_numeric_dtype(series) and series.nunique(dropna=True) > 2:
        return series, "ordinal_or_count"
    if pd.api.types.is_numeric_dtype(series) and series.nunique(dropna=True) == 2:
        vals = sorted(pd.unique(series.dropna()).tolist())
        mapping = {vals[0]: 0, vals[1]: 1}
        return pd.to_numeric(series, errors="coerce").map(mapping).fillna(0).astype(int), "choice"
    return series, "unknown"


def _derive_choice_id(df: pd.DataFrame, alt_col: str,
                      ind_id: str | None) -> pd.Series:
    """Derive a balanced long-format choice id when none is supplied."""
    alts = df[alt_col].astype(str)
    first_alt = alts.iloc[0] if len(alts) else None
    if first_alt is None:
        raise ValueError("Cannot derive choice ids from an empty frame")
    # Assumes the file is already in choice-task blocks, each starting with
    # the same alternative.  Validate that every block has unique alts.
    starts = (alts == first_alt)
    group = starts.cumsum()
    if group.nunique() == 0:
        raise ValueError("Cannot derive choice ids: no repeated first alternative")
    check = pd.DataFrame({"_g": group, "_alt": alts}).groupby("_g")["_alt"]
    if (check.nunique() == check.size()).all():
        counts = check.size()
        if counts.nunique() == 1:
            return group.rename("_choice_id")
    # Fallback: one choice per individual if each individual has a unique alt set.
    if ind_id is not None and ind_id in df.columns:
        counts = df.groupby(ind_id)[alt_col].transform("nunique")
        sizes = df.groupby(ind_id)[alt_col].transform("size")
        if (counts == sizes).all():
            return df[ind_id].rename("_choice_id")
    raise ValueError(
        "Could not derive a balanced choice id. Pass choice_id=... (a column "
        "that identifies each choice task) explicitly.")


@dataclass
class DataRoles:
    """Inferred roles and the encoded modelling frame."""

    response_col: str
    response_kind: str
    alt_col: str | None
    choice_id: str
    ind_id: str
    base_alt: Any
    choice_set: list[Any]
    asvars: list[str]
    isvars: list[str]
    dropped: list[str]
    encoded_frame: pd.DataFrame
    paneled: bool = False
    notes: list[str] = field(default_factory=list)
    counts: dict[str, int] = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {
            "response_col": self.response_col,
            "response_kind": self.response_kind,
            "alt_col": self.alt_col,
            "choice_id": self.choice_id,
            "ind_id": self.ind_id,
            "base_alt": self.base_alt,
            "choice_set": list(self.choice_set),
            "asvars": list(self.asvars),
            "isvars": list(self.isvars),
            "dropped": list(self.dropped),
            "paneled": bool(self.paneled),
            "notes": list(self.notes),
            "counts": dict(self.counts),
        }

    def summary(self) -> str:
        lines = [
            "Inferred data roles",
            "--------------------",
            f"response          : {self.response_col} ({self.response_kind})",
            f"alternative       : {self.alt_col}",
            f"choice id         : {self.choice_id}",
            f"individual id     : {self.ind_id}",
            f"base alternative  : {self.base_alt}",
            f"choice set        : {self.choice_set}",
            f"paneled           : {self.paneled}",
            f"AS candidates     : {', '.join(self.asvars) or '(none)'}",
            f"IS candidates     : {', '.join(self.isvars) or '(none)'}",
            f"dropped           : {', '.join(self.dropped) or '(none)'}",
        ]
        if self.notes:
            lines.append("notes:")
            lines.extend(f"  - {n}" for n in self.notes)
        return "\n".join(lines)


def infer_data_roles(
    df: pd.DataFrame,
    *,
    response: str | None = None,
    response_kind: str | None = None,
    alt_col: str | None = None,
    choice_id: str | None = None,
    ind_id: str | None = None,
    base_alt: Any = None,
    max_categories: int = 20,
    drop_missing_above: float = 0.5,
) -> DataRoles:
    """Infer long-format choice roles and encode usable covariates.

    The original frame is not modified; categorical covariates with at most
    ``max_categories`` levels are one-hot encoded in ``encoded_frame``.
    """
    if not isinstance(df, pd.DataFrame):
        raise TypeError("infer_data_roles expects a pandas DataFrame")
    if df.empty:
        raise ValueError("The data frame is empty")
    frame = df.copy()
    notes: list[str] = []

    resp = _find_column(frame, _RESPONSE_CANDIDATES, response)
    if resp is None:
        raise ValueError(
            "No response/choice column detected. Pass response='column_name'.")
    resp_values, detected_kind = _coerce_binary_response(frame[resp])
    kind = str(response_kind or detected_kind).lower()
    if kind in ("choice", "binary", "selected"):
        kind = "choice"
    elif kind in ("ordinal", "count", "ordinal_or_count"):
        kind = "ordinal"
    frame[resp] = resp_values
    if kind == "choice" and not set(pd.Series(resp_values).dropna().unique()).issubset({0, 1}):
        raise ValueError(
            f"Response column {resp!r} is not 0/1 for a choice model. "
            "Pass response_kind='ordinal' for an ordered response.")

    alt = _find_column(frame, _ALT_CANDIDATES, alt_col)
    cid = _find_column(frame, _CHOICE_ID_CANDIDATES, choice_id)
    iid = _find_column(frame, _IND_ID_CANDIDATES, ind_id)

    if kind != "choice":
        raise ValueError(
            "This assistant currently builds the long-format choice workflow. "
            "For count/ordinal responses use SearchLibrium's ordered_logit / "
            "zero_inflated_ordered_probit or MDCEV modules directly, or provide "
            "a long-format "
            "choice frame.")

    if alt is None:
        raise ValueError(
            "No alternative column detected. Pass alt_col='column_name'.")
    if cid is None:
        cid = "_choice_id"
        frame[cid] = _derive_choice_id(frame, alt, iid)
        notes.append("choice_id was derived from the alternative blocks")
    if iid is None:
        iid = cid
        notes.append("ind_id defaulted to choice_id (cross-sectional data)")

    alt_values = frame[alt]
    choice_set = list(pd.unique(alt_values.dropna()))
    try:
        choice_set = sorted(choice_set)
    except TypeError:
        choice_set = [str(v) for v in choice_set]
    if base_alt is None:
        base_alt = choice_set[0]

    # Balanced long format check.
    counts = frame.groupby(cid)[alt].agg(["size", "nunique"])
    j = int(counts["size"].mode().iloc[0])
    bad = counts[(counts["size"] != j) | (counts["nunique"] != len(choice_set))]
    if len(bad):
        raise ValueError(
            "The data are not balanced long format: every choice id must "
            f"contain all {len(choice_set)} alternatives exactly once. "
            f"{len(bad)} choice id(s) violate this. Pass choice_id=... if the "
            "choice-task column was not detected.")
    paneled = (frame[iid].astype(str) != frame[cid].astype(str)).any()
    counts_dict = {
        "rows": int(len(frame)),
        "choice_tasks": int(frame[cid].nunique()),
        "individuals": int(frame[iid].nunique()),
        "alternatives": int(len(choice_set)),
    }

    roles = {resp, alt, cid, iid}
    candidate_cols = [c for c in frame.columns if c not in roles]
    asvars, isvars, dropped = [], [], []
    base_cols = list(dict.fromkeys([cid, alt, iid, resp]))
    encoded_parts = [frame[base_cols].copy()]
    for col in candidate_cols:
        s = frame[col]
        if s.isna().mean() > drop_missing_above:
            dropped.append(str(col))
            continue
        if s.nunique(dropna=True) <= 1:
            dropped.append(str(col))
            continue
        if pd.api.types.is_bool_dtype(s):
            encoded_parts.append(s.astype(int).rename(col))
        elif pd.api.types.is_numeric_dtype(s):
            encoded_parts.append(pd.to_numeric(s, errors="coerce").rename(col))
        else:
            if s.nunique(dropna=True) > max_categories:
                dropped.append(str(col))
                continue
            dummies = pd.get_dummies(s, prefix=str(col), dtype=float)
            encoded_parts.append(dummies)
            notes.append(f"{col} one-hot encoded ({dummies.shape[1]} columns)")

    encoded = pd.concat(encoded_parts, axis=1)
    candidate_cols = [c for c in encoded.columns
                      if c not in (cid, alt, iid, resp)]
    # AS vs IS: within-choice variation.
    grouped = encoded.groupby(cid)
    asvars, isvars, dropped2 = [], [], list(dropped)
    for col in candidate_cols:
        try:
            nun = grouped[col].nunique(dropna=False)
        except Exception:
            dropped2.append(str(col))
            continue
        if int(nun.max()) > 1:
            asvars.append(str(col))
        elif int(nun.max()) == 1:
            isvars.append(str(col))
        else:
            dropped2.append(str(col))
    dropped2 = sorted(set(dropped2) - set(asvars) - set(isvars))
    return DataRoles(
        response_col=str(resp),
        response_kind="choice",
        alt_col=str(alt),
        choice_id=str(cid),
        ind_id=str(iid),
        base_alt=base_alt,
        choice_set=choice_set,
        asvars=asvars,
        isvars=isvars,
        dropped=dropped2,
        encoded_frame=encoded,
        paneled=bool(paneled),
        notes=notes,
        counts=counts_dict,
    )


# ---------------------------------------------------------------------------
# Plans and diagnostics
# ---------------------------------------------------------------------------

@dataclass
class ExperimentPlan:
    """A validated experiment specification produced by the assistant."""

    roles: dict
    models: list[str]
    variables: dict
    constraints: dict
    objectives: list[list]
    search: dict
    latent_class: dict = field(default_factory=dict)
    questions: list[str] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)
    source: str = "heuristic"

    def to_dict(self) -> dict:
        return {
            "roles": dict(self.roles),
            "models": list(self.models),
            "variables": dict(self.variables),
            "constraints": dict(self.constraints),
            "objectives": [list(o) for o in self.objectives],
            "search": dict(self.search),
            "latent_class": dict(self.latent_class),
            "questions": list(self.questions),
            "notes": list(self.notes),
            "source": self.source,
        }

    def summary(self) -> str:
        lines = [
            "Experiment plan",
            "---------------",
            f"source            : {self.source}",
            f"model classes     : {', '.join(self.models) or '(none)'}",
            f"AS variables      : {', '.join(self.variables.get('asvars', [])) or '(none)'}",
            f"IS variables      : {', '.join(self.variables.get('isvars', [])) or '(none)'}",
            f"objectives        : {self.objectives}",
            f"algorithm         : {self.search.get('algorithm', 'sa')}",
            f"p-value           : {self.search.get('p_val', 0.05)}",
        ]
        if self.latent_class:
            lines.append(f"latent class      : {self.latent_class}")
        if self.questions:
            lines.append("open questions:")
            lines.extend(f"  - {q}" for q in self.questions)
        if self.notes:
            lines.append("notes:")
            lines.extend(f"  - {n}" for n in self.notes)
        return "\n".join(lines)


@dataclass
class Issue:
    """A diagnosed problem and a machine-applicable suggestion."""

    code: str
    severity: str
    message: str
    suggestion: str = ""
    patch: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {
            "code": self.code,
            "severity": self.severity,
            "message": self.message,
            "suggestion": self.suggestion,
            "patch": self.patch,
        }

    def __str__(self) -> str:
        return f"[{self.severity}] {self.code}: {self.message}"


_SUPPORTED_MODELS = [
    "multinomial", "mixed_logit", "mixed_logit_gse", "random_regret",
    "mixed_random_regret", "nested_logit", "mixed_nested", "ordered_logit",
    "larch_mnl", "larch_nested", "larch_mixed", "larch_latent_class",
    "hybrid_choice",
]


def _collinear_pairs(df: pd.DataFrame, varnames: Sequence[str],
                     threshold: float = 0.95,
                     max_pairs: int = 8) -> list[list[str]]:
    """Return highly correlated variable pairs, strongest first."""
    cols = [v for v in varnames if v in df.columns
            and pd.api.types.is_numeric_dtype(df[v])]
    if len(cols) < 2:
        return []
    try:
        corr = df[cols].corr(numeric_only=True).abs()
    except Exception:
        return []
    pairs = []
    for i, a in enumerate(cols):
        for b in cols[i + 1:]:
            try:
                r = float(corr.loc[a, b])
            except Exception:
                continue
            if np.isfinite(r) and r >= threshold:
                pairs.append((r, [a, b]))
    pairs.sort(key=lambda item: item[0], reverse=True)
    return [pair for _, pair in pairs[:max_pairs]]


def _default_models(roles: DataRoles, answers: Mapping[str, Any]) -> list[str]:
    user = answers.get("models")
    if user:
        if isinstance(user, str):
            user = [m.strip() for m in user.split(",") if m.strip()]
        return [str(m) for m in user if str(m) in _SUPPORTED_MODELS]
    models = ["multinomial"]
    if roles.paneled and answers.get("allow_random", True):
        models.append("mixed_logit")
    return models


def _heuristic_plan(profile: DataProfile, roles: DataRoles,
                    answers: Mapping[str, Any]) -> ExperimentPlan:
    models = _default_models(roles, answers)
    objectives = answers.get("objectives") or [["bic", -1]]
    if isinstance(objectives, (list, tuple)) and objectives and isinstance(
            objectives[0], str):
        objectives = [[str(objectives[0]), -1]]
    objectives = [[str(name), 1 if str(name).lower() == "loglik"
                   else int(sign)] for name, sign in objectives]
    p_val = float(answers.get("p_val", 0.05))
    search = {
        "algorithm": str(answers.get("algorithm", "sa")),
        "p_val": p_val,
        "ctrl": answers.get("ctrl"),
        "allow_random": bool(answers.get("allow_random", True)),
        "allow_bcvars": bool(answers.get("allow_bcvars", False)),
        "allow_corvars": bool(answers.get("allow_corvars", False)),
        "n_draws": int(answers.get("n_draws", 500)),
        "maxiter": int(answers.get("maxiter", 2000)),
        "val_share": float(answers.get("val_share", 0.25)),
    }
    force_include = list(answers.get("force_include", []))
    force_exclude = list(answers.get("force_exclude", []))
    for col in roles.dropped:
        if col not in force_exclude:
            force_exclude.append(col)
    mutually_exclusive = list(answers.get("mutually_exclusive", []))
    min_behavioral = list(answers.get("min_behavioral", []))
    constraints = {
        "force_include": force_include,
        "force_exclude": force_exclude,
        "mutually_exclusive": mutually_exclusive,
        "min_behavioral": min_behavioral,
        "force_random": dict(answers.get("force_random", {})),
        "never_random": list(answers.get("never_random", [])),
    }
    variables = {
        "asvars": list(roles.asvars),
        "isvars": list(roles.isvars),
        "prune": list(answers.get("prune", [])),
    }
    latent_class = {}
    if answers.get("latent_class"):
        latent_class = {
            "enabled": True,
            "num_classes": int(answers.get("num_classes", 2)),
            "member_vars": list(answers.get("member_vars", roles.isvars)),
        }
    questions = []
    if not answers.get("models"):
        questions.append(
            "Which model classes should be searched? Suggested: "
            + ", ".join(models))
    if not answers.get("objectives"):
        questions.append(
            "Which objective should rank models? Suggested: BIC (lower is better).")
    if len(roles.asvars) + len(roles.isvars) > 30:
        questions.append(
            "There are many candidate variables; confirm which should be pruned "
            "or forced into every specification.")
    if roles.paneled and not answers.get("allow_random"):
        questions.append(
            "Repeated choices per person detected: should mixed logit / random "
            "parameters be allowed?")
    if answers.get("count_response"):
        questions.append(
            "Count responses need the ordered/MDCEV workflow, not the generic "
            "choice search. Confirm the response type.")
    notes = [
        f"{len(roles.asvars)} AS and {len(roles.isvars)} IS candidate variables",
        f"{roles.counts.get('choice_tasks', 0):,} choice tasks / "
        f"{roles.counts.get('individuals', 0):,} individuals",
    ]
    if roles.dropped:
        notes.append(f"pruned {len(roles.dropped)} constant/ID/high-missing columns")
    return ExperimentPlan(
        roles=roles.to_dict(),
        models=models,
        variables=variables,
        constraints=constraints,
        objectives=objectives,
        search=search,
        latent_class=latent_class,
        questions=questions,
        notes=notes,
        source="heuristic",
    )


_PLAN_SCHEMA = {
    "models": ["multinomial", "mixed_logit", "..."],
    "variables": {"asvars": ["..."], "isvars": ["..."], "prune": ["..."]},
    "constraints": {
        "force_include": ["..."],
        "force_exclude": ["..."],
        "mutually_exclusive": [["var_a", "var_b"]],
        "min_behavioral": [{"min": 2, "pool": ["..."]}],
        "force_random": {"var": "n"},
        "never_random": ["..."],
    },
    "objectives": [["bic", -1]],
    "search": {"algorithm": "sa", "p_val": 0.05, "ctrl": None,
               "allow_random": True, "allow_bcvars": False,
               "allow_corvars": False, "n_draws": 500, "maxiter": 2000},
    "latent_class": {"enabled": False, "num_classes": 2, "member_vars": []},
    "questions": ["..."],
}


def _llm_plan(client: LLMClient, profile: DataProfile, roles: DataRoles,
              answers: Mapping[str, Any]) -> ExperimentPlan | None:
    system = (
        "You are SearchLibrium's experiment planner. Return ONLY a JSON object "
        "matching the requested schema. Never invent column names: use only "
        "columns in the provided profile/roles. Prefer strong defaults over "
        "questions; ask a question only when a choice would be unsafe. "
        "BIC/AIC/loglik/MAE objectives use sign -1 for minimise (loglik uses "
        "+1). SearchLibrium variable roles: asvars vary across alternatives "
        "within a choice task; isvars are constant within a task."
    )
    payload = {
        "data_profile": profile.to_dict(include_sample=client.config.send_data,
                                        include_path=False),
        "inferred_roles": roles.to_dict(),
        "user_answers": dict(answers),
        "requested_schema": _PLAN_SCHEMA,
    }
    try:
        text = client.chat(
            [{"role": "system", "content": system},
             {"role": "user", "content": json.dumps(
                 payload, indent=2, default=_json_default)}],
            response_format={"type": "json_object"})
        raw = json.loads(text)
    except Exception as exc:
        logger.warning("LLM planner unavailable; using heuristics: %s", exc)
        return None
    if not isinstance(raw, dict):
        return None
    heuristic = _heuristic_plan(profile, roles, answers)
    plan = heuristic
    plan.source = f"llm:{client.config.provider}"
    # Merge only valid, known fields.
    if isinstance(raw.get("models"), list):
        valid = [str(m) for m in raw["models"] if str(m) in _SUPPORTED_MODELS]
        if valid:
            plan.models = valid
    if isinstance(raw.get("variables"), dict):
        for key in ("asvars", "isvars", "prune"):
            if isinstance(raw["variables"].get(key), list):
                allowed = set(roles.asvars) | set(roles.isvars) | set(roles.dropped)
                vals = [str(v) for v in raw["variables"][key] if str(v) in allowed]
                if vals:
                    plan.variables[key] = vals
    if isinstance(raw.get("constraints"), dict):
        for key in ("force_include", "force_exclude", "never_random"):
            if isinstance(raw["constraints"].get(key), list):
                allowed = set(roles.asvars) | set(roles.isvars) | set(roles.dropped)
                plan.constraints[key] = [str(v) for v in raw["constraints"][key]
                                         if str(v) in allowed]
        if isinstance(raw["constraints"].get("mutually_exclusive"), list):
            groups = []
            allowed = set(roles.asvars) | set(roles.isvars)
            for group in raw["constraints"]["mutually_exclusive"]:
                if isinstance(group, list):
                    valid = [str(v) for v in group if str(v) in allowed]
                    if len(valid) >= 2:
                        groups.append(valid)
            if groups:
                plan.constraints["mutually_exclusive"] = groups
        if isinstance(raw["constraints"].get("min_behavioral"), list):
            rules = []
            for rule in raw["constraints"]["min_behavioral"]:
                if isinstance(rule, dict) and isinstance(rule.get("pool"), list):
                    pool = [str(v) for v in rule["pool"]
                            if str(v) in set(roles.asvars) | set(roles.isvars)]
                    if pool:
                        rules.append({"min": int(rule.get("min", 1)), "pool": pool})
            if rules:
                plan.constraints["min_behavioral"] = rules
        if isinstance(raw["constraints"].get("force_random"), dict):
            allowed = set(roles.asvars)
            plan.constraints["force_random"] = {
                str(k): str(v) for k, v in raw["constraints"]["force_random"].items()
                if str(k) in allowed}
    if isinstance(raw.get("objectives"), list):
        valid_names = {"bic", "aic", "loglik", "mae", "cust_bic"}
        objs = []
        for obj in raw["objectives"]:
            if isinstance(obj, (list, tuple)) and len(obj) >= 1:
                name = str(obj[0]).lower()
                if name in valid_names:
                    sign = 1 if name == "loglik" else int(
                        obj[1] if len(obj) > 1 else -1)
                    objs.append([name, sign])
        if objs:
            plan.objectives = objs
    if isinstance(raw.get("search"), dict):
        for key in ("algorithm", "ctrl", "allow_random", "allow_bcvars",
                    "allow_corvars", "n_draws", "maxiter", "val_share"):
            if key in raw["search"]:
                plan.search[key] = raw["search"][key]
        if "p_val" in raw["search"]:
            try:
                plan.search["p_val"] = float(raw["search"]["p_val"])
            except Exception:
                pass
    if isinstance(raw.get("latent_class"), dict):
        lc = raw["latent_class"]
        if lc.get("enabled"):
            plan.latent_class = {
                "enabled": True,
                "num_classes": int(lc.get("num_classes", 2)),
                "member_vars": [str(v) for v in lc.get("member_vars", [])
                                if str(v) in set(roles.isvars) | set(roles.asvars)],
            }
    if isinstance(raw.get("questions"), list):
        plan.questions = [str(q) for q in raw["questions"]][:8]
    return plan


# ---------------------------------------------------------------------------
# The assistant
# ---------------------------------------------------------------------------

class ExperimentAssistant:
    """Conversation-driven experiment setup around SearchLibrium.

    Parameters
    ----------
    data : path-like or DataFrame, optional
        Exact data source.  If omitted, call :meth:`load_data` or :meth:`chat`.
    response : str, optional
        Name of the choice/response column.  If omitted, it is detected.
    config : LLMConfig, optional
        LLM provider settings.  Defaults to ``LLMConfig.from_env()``.
    client : LLMClient, optional
        Pre-built client (useful for tests / custom transports).
    interactive : bool
        If True, missing decisions are asked through ``input()``; otherwise
        sensible defaults are used and surfaced in ``plan.questions``.
    """

    def __init__(
        self,
        data: str | os.PathLike | pd.DataFrame | None = None,
        response: str | None = None,
        *,
        config: LLMConfig | None = None,
        client: LLMClient | None = None,
        interactive: bool = False,
        response_kind: str | None = None,
        **role_kwargs: Any,
    ):
        self.config = config or LLMConfig.from_env()
        self.client = client or LLMClient(self.config)
        self.interactive = bool(interactive)
        self.response = response
        self.response_kind = response_kind
        self.role_kwargs = dict(role_kwargs)
        self.raw_df: pd.DataFrame | None = None
        self.profile_: DataProfile | None = None
        self.roles_: DataRoles | None = None
        self.plan_: ExperimentPlan | None = None
        self.parameters = None
        self.solution = None
        self.issues_: list[Issue] = []
        self.answers: dict[str, Any] = {}
        self.history: list[dict] = []
        if data is not None:
            if isinstance(data, pd.DataFrame):
                self.set_data(data)
            else:
                self.load_data(data)

    # -- data ----------------------------------------------------------
    def load_data(self, path: str | os.PathLike, **read_kwargs: Any):
        df = read_table(path, **read_kwargs)
        self.set_data(df, path=str(path))
        return self

    def set_data(self, df: pd.DataFrame, *, path: str | None = None):
        self.raw_df = df.copy()
        self.profile_ = profile_frame(df, path=path, include_sample=True)
        self.roles_ = None
        self.plan_ = None
        return self

    def profile(self) -> DataProfile:
        if self.profile_ is None:
            raise RuntimeError("No data loaded. Call load_data(path) first.")
        return self.profile_

    def roles(self, **overrides: Any) -> DataRoles:
        if self.raw_df is None:
            raise RuntimeError("No data loaded. Call load_data(path) first.")
        kwargs = dict(self.role_kwargs)
        kwargs.update(overrides)
        if self.response is not None:
            kwargs.setdefault("response", self.response)
        if self.response_kind is not None:
            kwargs.setdefault("response_kind", self.response_kind)
        self.roles_ = infer_data_roles(self.raw_df, **kwargs)
        return self.roles_

    # -- planning ------------------------------------------------------
    def plan(self, answers: Mapping[str, Any] | None = None,
             *, use_llm: bool = True) -> ExperimentPlan:
        if self.raw_df is None:
            raise RuntimeError("No data loaded. Call load_data(path) first.")
        if answers:
            self.answers.update(dict(answers))
        roles = self.roles_ or self.roles()
        profile = self.profile()
        plan = _heuristic_plan(profile, roles, self.answers)
        if use_llm and self.client.available:
            llm_plan = _llm_plan(self.client, profile, roles, self.answers)
            if llm_plan is not None:
                plan = llm_plan
        self.plan_ = plan
        if self.interactive and plan.questions:
            for question in list(plan.questions):
                answer = self._ask(question)
                if not answer:
                    continue
                low = question.lower()
                if "model classes" in low:
                    self.answers["models"] = [
                        m.strip() for m in str(answer).split(",") if m.strip()]
                elif "objective" in low:
                    self.answers["objectives"] = [[
                        str(answer).split(",")[0].strip(), -1]]
                elif "mixed logit" in low or "random parameters" in low:
                    self.answers["allow_random"] = str(answer).lower().startswith(
                        ("y", "true", "1"))
                elif "prun" in low or "variables" in low:
                    self.answers["prune"] = [
                        v.strip() for v in str(answer).split(",") if v.strip()]
            plan = _heuristic_plan(profile, roles, self.answers)
            if use_llm and self.client.available:
                llm_plan = _llm_plan(self.client, profile, roles, self.answers)
                if llm_plan is not None:
                    plan = llm_plan
        self.plan_ = plan
        return plan

    def ask(self, question: str, *, default: Any = None,
            choices: Sequence[Any] | None = None) -> Any:
        """Ask a question (interactive) or return ``default``."""
        if not self.interactive:
            return default
        prompt = question
        if choices:
            prompt += f" [{'/'.join(map(str, choices))}]"
        if default is not None:
            prompt += f" (default: {default})"
        try:
            raw = input(prompt.strip() + " ").strip()
        except EOFError:
            return default
        if not raw:
            return default
        if choices:
            for choice in choices:
                if raw.lower() == str(choice).lower():
                    return choice
        return raw

    # -- parameters / search -------------------------------------------
    def build_parameters(self, plan: ExperimentPlan | None = None):
        from .search import Parameters

        plan = plan or self.plan_ or self.plan()
        roles = self.roles_ or self.roles()
        df = roles.encoded_frame.copy()
        asvars = [v for v in plan.variables.get("asvars", [])
                  if v in df.columns]
        isvars = [v for v in plan.variables.get("isvars", [])
                  if v in df.columns]
        prune = set(plan.variables.get("prune", []))
        asvars = [v for v in asvars if v not in prune]
        isvars = [v for v in isvars if v not in prune]
        if not asvars and not isvars:
            raise ValueError("No usable candidate variables after pruning.")
        varnames = list(dict.fromkeys(asvars + isvars))
        known = set(df.columns) | set(varnames)

        def _keep(values):
            return [str(v) for v in values if str(v) in known]

        pre_spec = {
            "force_include": _keep(plan.constraints.get("force_include", [])),
            "force_exclude": _keep(plan.constraints.get("force_exclude", [])),
            "mutually_exclusive": [
                group for group in (
                    _keep(g) for g in plan.constraints.get(
                        "mutually_exclusive", []))
                if len(group) >= 2],
            "min_behavioral": [
                {"min": int(rule.get("min", 1)),
                 "pool": _keep(rule.get("pool", []))}
                for rule in plan.constraints.get("min_behavioral", [])
                if _keep(rule.get("pool", []))],
            "force_random": {
                str(k): str(v)
                for k, v in dict(
                    plan.constraints.get("force_random", {})).items()
                if str(k) in known},
            "never_random": _keep(plan.constraints.get("never_random", [])),
        }
        search = plan.search
        kwargs = dict(
            criterions=[tuple(o) for o in plan.objectives],
            df=df,
            varnames=varnames,
            asvarnames=asvars,
            isvarnames=isvars,
            choice_set=list(roles.choice_set),
            choices=df[roles.response_col].to_numpy(),
            alt_var=df[roles.alt_col].to_numpy(),
            choice_id=df[roles.choice_id].to_numpy(),
            ind_id=df[roles.ind_id].to_numpy(),
            base_alt=roles.base_alt,
            models=list(plan.models),
            p_val=float(search.get("p_val", 0.05)),
            allow_random=bool(search.get("allow_random", True)),
            allow_bcvars=bool(search.get("allow_bcvars", False)),
            allow_corvars=bool(search.get("allow_corvars", False)),
            n_draws=int(search.get("n_draws", 500)),
            maxiter=int(search.get("maxiter", 2000)),
            val_share=float(search.get("val_share", 0.25)),
            pre_spec_constraints=pre_spec,
        )
        if plan.latent_class.get("enabled"):
            kwargs["latent_class"] = True
            kwargs["num_classes"] = int(plan.latent_class.get("num_classes", 2))
            member_vars = [v for v in plan.latent_class.get("member_vars", [])
                           if v in df.columns]
            if member_vars:
                kwargs["latent_class_constraints"] = {
                    "n_classes": int(plan.latent_class.get("num_classes", 2)),
                    "membership_vars": {v: "all" for v in member_vars},
                }
                pre_spec["latent_class_constraints"] = kwargs.pop(
                    "latent_class_constraints")
                kwargs["pre_spec_constraints"] = pre_spec
        # MAE requires a test frame or an internal split; Parameters handles
        # the internal split automatically when df_test is omitted.
        self.parameters = Parameters(**kwargs)
        return self.parameters

    def run(
        self,
        plan: ExperimentPlan | None = None,
        *,
        algorithm: str | None = None,
        ctrl: Sequence[Any] | None = None,
        output_dir: str | os.PathLike | None = None,
        id_num: str | None = None,
    ):
        from .call_meta import call_search

        plan = plan or self.plan_ or self.plan()
        params = self.build_parameters(plan)
        algorithm = algorithm or plan.search.get("algorithm", "sa")
        ctrl = ctrl if ctrl is not None else plan.search.get("ctrl")
        if isinstance(ctrl, str):
            parts = [p.strip() for p in ctrl.split(",") if p.strip()]
            ctrl = tuple(float(p) for p in parts) if parts else None
        elif ctrl is not None:
            ctrl = tuple(ctrl)
        output_dir = output_dir or "sa_runs"
        out = Path(output_dir)
        out.mkdir(parents=True, exist_ok=True)
        best = call_search(
            params, algorithm=algorithm, ctrl=ctrl,
            output_dir=str(out), id_num=id_num or "llm_assistant")
        self.solution = best
        self.history.append({
            "kind": "search",
            "algorithm": algorithm,
            "bic": float(best.get("bic", np.nan)),
            "model_n": best.get("model_n"),
        })
        return best

    # -- diagnostics / revision ----------------------------------------
    def diagnose(self, solution: Any | None = None) -> list[Issue]:
        sol = solution if solution is not None else self.solution
        issues: list[Issue] = []
        if sol is None:
            issues.append(Issue(
                "no_solution", "error", "No fitted solution to diagnose.",
                "Run the search first."))
            self.issues_ = issues
            return issues
        model = sol.get("model") if hasattr(sol, "get") else None
        converged = bool(sol.get("converged", False))
        bic = sol.get("bic", np.nan)
        if not converged:
            issues.append(Issue(
                "not_converged", "error",
                "The selected specification did not converge.",
                "Increase maxiter or loosen gtol; remove very collinear terms.",
                {"search": {"maxiter": max(4000, int(self.parameters.maxiter
                                                  if self.parameters else 4000))}}))
        try:
            if not np.isfinite(float(bic)):
                issues.append(Issue(
                    "infinite_objective", "error",
                    "The selected specification has a non-finite BIC.",
                    "Drop variables that repeatedly fail, increase maxiter, "
                    "or simplify the model class.",
                    {"variables": {"prune": []}}))
        except Exception:
            pass
        if not sol.get("asvars") and not sol.get("isvars"):
            issues.append(Issue(
                "empty_specification", "error",
                "The solution contains no behavioural variables.",
                "Relax force_exclude / mutual-exclusion constraints or add "
                "candidate variables.", {"constraints": {"force_exclude": []}}))
        if model is not None:
            stderr = getattr(model, "stderr", None)
            if stderr is not None:
                try:
                    stderr = np.asarray(stderr, dtype=float)
                    if stderr.size and np.all(np.abs(stderr) < 1e-8):
                        pairs = []
                        if self.parameters is not None:
                            pairs = _collinear_pairs(
                                self.parameters.df,
                                list(self.parameters.asvarnames)
                                + list(self.parameters.isvarnames))
                        issues.append(Issue(
                            "singular_design", "warning",
                            "All standard errors are ~0: the design matrix is "
                            "singular (collinear or over-specified).",
                            "Add a mutual-exclusion constraint for the "
                            "collinear pair(s) or reduce the candidate pool.",
                            {"constraints": {"mutually_exclusive": pairs}}))
                except Exception:
                    pass
            pvalues = getattr(model, "pvalues", None)
            if pvalues is not None:
                try:
                    pv = np.asarray(pvalues, dtype=float)
                    if pv.size and np.all(pv > self.parameters.p_val):
                        issues.append(Issue(
                            "no_significant_terms", "warning",
                            "No coefficient is significant at the chosen "
                            "p-value; the search may be too aggressive.",
                            "Force-include key attributes, raise p_val, or add "
                            "behavioural variables.",
                            {"search": {"p_val": min(
                                0.2, float(self.parameters.p_val) * 2)}}))
                except Exception:
                    pass
            class_probs = getattr(model, "class_probs", None)
            if class_probs is not None:
                try:
                    shares = np.asarray(class_probs, dtype=float).ravel()
                    if shares.size > 1 and shares.min() < 0.05:
                        issues.append(Issue(
                            "class_collapse", "warning",
                            "At least one latent class has collapsed "
                            f"(min share {shares.min():.3f}).",
                            "Reduce the number of classes or raise the "
                            "minimum-share floor.",
                            {"latent_class": {"num_classes": max(
                                2, int(shares.size) - 1)},
                             "search": {"lc_min_share": 0.10}}))
                except Exception:
                    pass
            if getattr(model, "_singularity_penalised", False):
                issues.append(Issue(
                    "singularity_penalty", "warning",
                    "The estimator applied a singularity BIC penalty.",
                    "Remove/replace collinear variables and refit; check the "
                    "availability/constant-column encoding.",
                    {"doctor_penalty": True}))
        if not issues:
            issues.append(Issue(
                "ok", "info",
                "No diagnostic problems detected for the selected solution."))
        self.issues_ = issues
        return issues

    def revise(self, issues: Sequence[Issue] | None = None,
               plan: ExperimentPlan | None = None) -> ExperimentPlan:
        issues = list(issues if issues is not None else self.issues_)
        plan = plan or self.plan_ or self.plan()
        changed = False
        for issue in issues:
            patch = issue.patch or {}
            for key in ("force_exclude", "force_include", "never_random"):
                if key in patch.get("constraints", {}):
                    vals = list(patch["constraints"][key])
                    current = list(plan.constraints.get(key, []))
                    merged = list(dict.fromkeys(current + vals))
                    if merged != current:
                        plan.constraints[key] = merged
                        changed = True
            if "mutually_exclusive" in patch.get("constraints", {}):
                groups = plan.constraints.get("mutually_exclusive", [])
                for group in patch["constraints"]["mutually_exclusive"]:
                    if group not in groups:
                        groups.append(list(group))
                        changed = True
                plan.constraints["mutually_exclusive"] = groups
            for key, value in patch.get("search", {}).items():
                if plan.search.get(key) != value:
                    plan.search[key] = value
                    changed = True
            for key, value in patch.get("latent_class", {}).items():
                if plan.latent_class.get(key) != value:
                    plan.latent_class[key] = value
                    changed = True
            if "variables" in patch and isinstance(patch["variables"], dict):
                for key, values in patch["variables"].items():
                    if isinstance(values, list):
                        current = plan.variables.get(key, [])
                        plan.variables[key] = list(dict.fromkeys(
                            list(current) + list(values)))
                        changed = True
        if changed:
            plan.notes.append(
                f"revised after {sum(i.severity != 'info' for i in issues)} "
                "diagnostic issue(s)")
        self.plan_ = plan
        return plan

    def run_loop(self, max_rounds: int = 3, **run_kwargs: Any):
        """Run, diagnose, revise and re-run until clean or ``max_rounds``."""
        last = None
        for _ in range(max(1, int(max_rounds))):
            last = self.run(**run_kwargs)
            issues = self.diagnose(last)
            actionable = [i for i in issues if i.severity in ("error", "warning")]
            if not actionable:
                break
            self.revise(issues)
        return last

    # -- interactive ---------------------------------------------------
    def chat(self):
        """Interactive setup conversation, then optionally run the search."""
        self.interactive = True
        print("SearchLibrium experiment assistant")
        print("---------------------------------")
        if self.raw_df is None:
            path = self.ask("Data path", default=None)
            if not path:
                return None
            self.load_data(str(path).strip().strip('"'))
        print(self.profile().summary())
        if self.response is None:
            detected = None
            try:
                detected = infer_data_roles(
                    self.raw_df, **self.role_kwargs).response_col
            except Exception:
                pass
            self.response = self.ask(
                "Response / choice column", default=detected)
        self.response_kind = self.ask(
            "Response kind", default="choice", choices=["choice", "ordinal"])
        try:
            roles = self.roles()
            print("\n" + roles.summary())
        except Exception as exc:
            print(f"[assistant] role inference needs input: {exc}")
            self.role_kwargs["alt_col"] = self.ask(
                "Alternative column", default=None) or self.role_kwargs.get("alt_col")
            self.role_kwargs["choice_id"] = self.ask(
                "Choice-task id column", default=None) or self.role_kwargs.get("choice_id")
            self.role_kwargs["ind_id"] = self.ask(
                "Individual id column", default=None) or self.role_kwargs.get("ind_id")
            roles = self.roles()
            print("\n" + roles.summary())

        models = self.ask(
            "Model classes (comma separated)", default="multinomial")
        objectives = self.ask(
            "Objective (bic/aic/loglik/mae)", default="bic")
        objective_name = str(objectives).split(",")[0].strip()
        self.answers.update({
            "models": [m.strip() for m in str(models).split(",") if m.strip()],
            "objectives": [[objective_name,
                            1 if objective_name.lower() == "loglik" else -1]],
            "p_val": float(self.ask("Significance p-value", default=0.05)),
            "allow_random": str(self.ask("Allow random parameters?",
                                         default="n")).lower().startswith("y"),
        })
        force_include = self.ask(
            "Always include variables (comma separated)", default="")
        force_exclude = self.ask(
            "Never include variables (comma separated)", default="")
        if force_include:
            self.answers["force_include"] = [
                v.strip() for v in str(force_include).split(",") if v.strip()]
        if force_exclude:
            self.answers["force_exclude"] = [
                v.strip() for v in str(force_exclude).split(",") if v.strip()]
        mutex = self.ask(
            "Mutually exclusive groups (e.g. TIME,LOG_TIME;INCOME,LOG_INCOME)",
            default="")
        if mutex:
            groups = []
            for group in str(mutex).split(";"):
                members = [v.strip() for v in group.split(",") if v.strip()]
                if len(members) >= 2:
                    groups.append(members)
            if groups:
                self.answers["mutually_exclusive"] = groups
        min_beh = self.ask(
            "Minimum behavioural variables (e.g. 2:PRICE,BIKELANE,DIST6)",
            default="")
        if min_beh:
            try:
                count, pool = str(min_beh).split(":", 1)
                self.answers["min_behavioral"] = [{
                    "min": int(float(count)),
                    "pool": [v.strip() for v in pool.split(",") if v.strip()],
                }]
            except Exception:
                print("[assistant] could not parse minimum-behavioural rule")
        self.answers["allow_bcvars"] = str(self.ask(
            "Allow Box-Cox transforms?", default="n")).lower().startswith("y")
        self.answers["allow_corvars"] = str(self.ask(
            "Allow correlated random parameters?", default="n")).lower().startswith("y")

        plan = self.plan(self.answers, use_llm=True)
        print("\n" + plan.summary())
        if plan.questions:
            print("\nThe planner has a few open questions:")
            for q in plan.questions:
                answer = self.ask(q, default="")
                if answer:
                    self.answers.setdefault("clarifications", {})[q] = answer
            plan = self.plan(self.answers, use_llm=True)
        if not str(self.ask("Run the search now?", default="y")).lower().startswith("y"):
            return plan
        best = self.run(plan)
        issues = self.diagnose(best)
        print("\nDiagnostics:")
        for issue in issues:
            print(f"  {issue}")
            if issue.suggestion:
                print(f"      -> {issue.suggestion}")
        if any(i.severity in ("error", "warning") for i in issues):
            if str(self.ask("Apply suggestions and re-run?", default="y")).lower().startswith("y"):
                best = self.run(self.revise(issues))
                print("\nRe-run complete.")
        return best

    # -- reporting -----------------------------------------------------
    def summary(self) -> str:
        lines = []
        if self.profile_ is not None:
            lines.append(self.profile_.summary())
        if self.roles_ is not None:
            lines.extend(["", self.roles_.summary()])
        if self.plan_ is not None:
            lines.extend(["", self.plan_.summary()])
        if self.solution is not None:
            lines.extend([
                "",
                "Last solution",
                "-------------",
                f"model       : {self.solution.get('model_n')}",
                f"BIC         : {getattr(self.solution.get('model'), 'bic', None) or self.solution.get('bic')}",
                f"converged   : {self.solution.get('converged')}",
                f"AS variables: {self.solution.get('asvars')}",
                f"IS variables: {self.solution.get('isvars')}",
            ])
        if self.issues_:
            lines.extend(["", "Diagnostics:"])
            lines.extend(f"  {i}" for i in self.issues_)
        return "\n".join(lines)
