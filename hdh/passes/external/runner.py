"""Cutter registry and isolated-environment subprocess runner."""

from __future__ import annotations

from dataclasses import dataclass
import json
import os
from pathlib import Path
import subprocess
import tempfile
import time
from typing import Any, Callable, Dict, List, Optional, Tuple

from hdh.hdh import HDH
from .schema import ComparisonResult, HardwareSpec, ensure_circuit_hdh, hdh_to_qasm2


@dataclass(frozen=True)
class CutterSpec:
    """Metadata and execution entrypoint for a registered cutter."""

    name: str
    display_name: str
    category: str
    ran_on_hdh: bool
    isolated_env: bool
    description: str
    runner: Callable[[HDH, HardwareSpec], ComparisonResult]
    availability: Callable[[], Tuple[bool, str]]


_REGISTRY: Dict[str, CutterSpec] = {}


def register_cutter(spec: CutterSpec) -> CutterSpec:
    """Register a cutter backend by its canonical name."""
    _REGISTRY[spec.name] = spec
    return spec


def get_cutter(name: str) -> CutterSpec:
    """Return a registered ``CutterSpec`` or raise ``KeyError``."""
    if name not in _REGISTRY:
        known = ", ".join(sorted(_REGISTRY))
        raise KeyError(f"Unknown cutter '{name}'. Registered cutters: {known}")
    return _REGISTRY[name]


def list_cutters(
    *,
    category: Optional[str] = None,
    only_available: bool = False,
) -> List[CutterSpec]:
    """List registered cutters, optionally filtered by category or availability."""
    specs = [_REGISTRY[k] for k in sorted(_REGISTRY)]
    if category is not None:
        specs = [s for s in specs if s.category == category]
    if only_available:
        specs = [s for s in specs if s.availability()[0]]
    return specs


def cutter_status() -> Dict[str, Dict[str, Any]]:
    """Return availability status and metadata for every registered cutter."""
    out: Dict[str, Dict[str, Any]] = {}
    for spec in list_cutters():
        ok, reason = spec.availability()
        out[spec.name] = {
            "display_name": spec.display_name,
            "category": spec.category,
            "ran_on_hdh": spec.ran_on_hdh,
            "isolated_env": spec.isolated_env,
            "available": ok,
            "reason": reason,
            "description": spec.description,
        }
    return out


def run_cutter(name: str, hdh: HDH, spec: HardwareSpec) -> ComparisonResult:
    """Invoke a registered cutter on ``hdh`` under ``spec``."""
    cutter = get_cutter(name)
    if not cutter.ran_on_hdh:
        ensure_circuit_hdh(hdh, cutter.name)
    return cutter.runner(hdh, spec)


def repo_root() -> Path:
    """Best-effort path to the HDH repository root (contains ``benchmarks/``)."""
    return Path(__file__).resolve().parents[3]


def resolve_isolated_env_python(env_name: str) -> Optional[Path]:
    """Locate the Python executable for an isolated Tier 2 environment.

    Checks ``HDH_EXT_ENV_<UPPER_NAME>`` first, then
    ``<repo_root>/benchmarks/external/<env_name>/.venv/bin/python``.
    """
    env_var = f"HDH_EXT_ENV_{env_name.upper().replace('-', '_')}"
    override = os.environ.get(env_var)
    if override:
        p = Path(override)
        if p.is_file():
            return p
        candidate = p / "bin" / "python"
        if candidate.is_file():
            return candidate
        return None

    default_py = repo_root() / "benchmarks" / "external" / env_name / ".venv" / "bin" / "python"
    return default_py if default_py.is_file() else None


def resolve_worker_script(env_name: str, script_name: str = "worker.py") -> Path:
    """Return the path to a Tier 2 worker script under ``benchmarks/external/``."""
    return repo_root() / "benchmarks" / "external" / env_name / script_name


def run_isolated_worker(
    *,
    python_exe: Path,
    worker_script: Path,
    payload: Dict[str, Any],
    timeout_s: float = 120.0,
) -> ComparisonResult:
    """Execute an isolated-environment worker script via JSON files.

    The worker receives ``[python_exe, worker_script, input_json, output_json]``
    and must write a JSON object matching ``ComparisonResult``.
    """
    if not python_exe.is_file():
        raise FileNotFoundError(f"Isolated environment Python not found: {python_exe}")
    if not worker_script.is_file():
        raise FileNotFoundError(f"Isolated worker script not found: {worker_script}")

    with tempfile.TemporaryDirectory(prefix="hdh_ext_worker_") as tmpdir:
        tmp = Path(tmpdir)
        in_path = tmp / "input.json"
        out_path = tmp / "output.json"
        in_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

        t0 = time.perf_counter()
        worker_env = dict(os.environ)
        worker_env.setdefault("MPLCONFIGDIR", str(tmp / "mpl"))
        worker_env.setdefault("XDG_CONFIG_HOME", str(tmp / "xdg"))
        proc = subprocess.run(
            [str(python_exe), str(worker_script), str(in_path), str(out_path)],
            capture_output=True,
            text=True,
            timeout=timeout_s,
            check=False,
            env=worker_env,
        )
        wall_s = time.perf_counter() - t0

        if proc.returncode != 0:
            raise RuntimeError(
                f"Isolated worker {worker_script.name} exited with code {proc.returncode}.\n"
                f"STDOUT:\n{proc.stdout[-2000:]}\nSTDERR:\n{proc.stderr[-2000:]}"
            )
        if not out_path.is_file():
            raise RuntimeError(
                f"Isolated worker {worker_script.name} succeeded but wrote no output JSON.\n"
                f"STDOUT:\n{proc.stdout[-2000:]}\nSTDERR:\n{proc.stderr[-2000:]}"
            )

        data = json.loads(out_path.read_text(encoding="utf-8"))
        result = ComparisonResult.from_dict(data)
        result.metadata.setdefault("subprocess_wall_s", round(wall_s, 6))
        return result


def build_circuit_worker_payload(
    hdh: HDH,
    spec: HardwareSpec,
    *,
    variant: str = "default",
    basis_gates: Optional[List[str]] = None,
    strip_measurements: bool = True,
) -> Tuple[Dict[str, Any], List[str]]:
    """Serialize a circuit HDH + ``HardwareSpec`` into a Tier 2 worker JSON payload."""
    qasm2, caveats = hdh_to_qasm2(
        hdh,
        basis_gates=basis_gates,
        strip_measurements=strip_measurements,
    )
    payload: Dict[str, Any] = {
        "qasm2": qasm2,
        "hardware": spec.to_dict(),
        "variant": variant,
        "prep_caveats": caveats,
    }
    return payload, caveats
