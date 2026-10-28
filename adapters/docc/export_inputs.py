"""Export a kernel's tuning inputs for DOCC.

DOCC's tuning pipeline needs the kernel's real arguments, but it runs under its own
interpreter and cannot import ``hpcagent_bench`` -- a kernel's ``initialize()`` pulls in
``hpcagent_bench.support.distributions``, and the two environments pin different torch
builds. So this runs here and leaves a self-contained directory behind:

    <out>/<kernel>/inputs.npz   arrays, by parameter name
    <out>/<kernel>/meta.json    parameter order, scalar values and dtypes

Scalars are recorded separately from arrays on purpose: DOCC infers an argument's SDFG
type from its Python type, so an extent handed over as a 0-d array would be traced as a
pointer rather than a symbol.
"""

from __future__ import annotations

import argparse
import importlib.util
import inspect
import json
import pathlib
import sys
from typing import TYPE_CHECKING, Any

import numpy as np

from hpcagent_bench.categories import Preset
from hpcagent_bench.harness.docc_bridge import numpy_module
from hpcagent_bench.harness.grading import data_seeded
from hpcagent_bench.spec import BenchSpec

if TYPE_CHECKING:
    from collections.abc import Callable


def entry_function(spec: BenchSpec) -> Callable[..., Any]:
    """The reference's entry, imported by path (its name is the manifest's, not ``kernel``)."""
    path = numpy_module(spec)
    module_spec = importlib.util.spec_from_file_location(path.stem, path)
    if module_spec is None or module_spec.loader is None:
        raise RuntimeError(f"cannot import a module from {path}")
    module = importlib.util.module_from_spec(module_spec)
    sys.modules[module_spec.name] = module
    module_spec.loader.exec_module(module)
    function = getattr(module, spec.func_name, None)
    if function is None:
        raise RuntimeError(f"{path} defines no {spec.func_name!r} function")
    return function


def scalar_entry(value: object) -> dict[str, Any]:
    """A non-array argument as DOCC must rebuild it: integers stay integers."""
    if isinstance(value, (bool, np.bool_)):
        return {"value": bool(value), "dtype": "bool"}
    if isinstance(value, (int, np.integer)):
        return {"value": int(value), "dtype": "int"}
    return {"value": float(value), "dtype": str(np.asarray(value).dtype)}


def extent_collisions(spec: BenchSpec, arrays: dict[str, np.ndarray]) -> list[str]:
    """Distinct declared extents that happen to share a value at these sizes.

    DOCC keys its shape symbols by value, so two different extents that coincide here
    would collapse into one symbol and bake that equality into the generated code --
    which then only holds at the size it was tuned at. The same extent repeated (a
    declared ``(N, N)``) is fine; two different ones are not.
    """
    from hpcagent_bench.harness.docc_bridge import binding_of

    tokens_by_value: dict[int, set[str]] = {}
    shapes = {arg.name: tuple(arg.shape or ()) for arg in binding_of(spec).pointers}
    for name, value in arrays.items():
        for token, extent in zip(shapes.get(name, ()), value.shape, strict=False):
            tokens_by_value.setdefault(int(extent), set()).add(token)
    return [
        f"{sorted(tokens)} all equal {extent}" for extent, tokens in sorted(tokens_by_value.items()) if len(tokens) > 1
    ]


def export(
    kernel: str,
    preset: Preset,
    datatype: str,
    seed: int,
    out: pathlib.Path,
    params_override: dict[str, int] | None = None,
) -> dict[str, Any]:
    spec = BenchSpec.load(kernel)
    function = entry_function(spec)
    params = list(inspect.signature(function).parameters)
    # get_data replaces the preset's parameters wholesale, so overrides must carry the rest.
    resolved = {**dict((spec.parameters or {}).get(preset.text, {})), **params_override} if params_override else None
    data = data_seeded(kernel, preset, datatype, seed, params_override=resolved)

    missing = [name for name in params if name not in data]
    if missing:
        raise RuntimeError(f"{kernel}: no data for parameter(s) {missing}")

    arrays: dict[str, np.ndarray] = {}
    scalars: dict[str, dict[str, Any]] = {}
    for name in params:
        value = data[name]
        if isinstance(value, np.ndarray) and value.ndim > 0:
            arrays[name] = np.ascontiguousarray(value)
        else:
            scalars[name] = scalar_entry(value)

    collisions = extent_collisions(spec, arrays)
    if collisions:
        raise RuntimeError(
            f"{kernel}: extents collide at preset {preset.text} ({'; '.join(collisions)}). "
            "DOCC would merge them into one shape symbol and bake the equality into the "
            "tuned code; re-export with --params to keep them distinct."
        )

    meta = {
        "kernel": kernel,
        "entry": spec.func_name,
        "module": str(numpy_module(spec)),
        "preset": preset.text,
        "datatype": datatype,
        "seed": seed,
        "params_override": resolved or {},
        "params": params,
        "arrays": {name: {"shape": list(value.shape), "dtype": str(value.dtype)} for name, value in arrays.items()},
        "scalars": scalars,
    }

    target = out / kernel
    target.mkdir(parents=True, exist_ok=True)
    np.savez(target / "inputs.npz", **arrays)
    (target / "meta.json").write_text(json.dumps(meta, indent=1))
    return meta


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="export_inputs")
    parser.add_argument("--kernels", required=True, help="comma-separated kernel names")
    parser.add_argument("--preset", default="S")
    parser.add_argument("--datatype", default="float64")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--params",
        default="",
        help="comma-separated NAME=INT overrides, to separate extents the preset makes equal",
    )
    parser.add_argument("--out", required=True, help="directory to write <kernel>/ into")
    args = parser.parse_args(argv)

    overrides = {}
    for item in (part.strip() for part in args.params.split(",") if part.strip()):
        name, _, value = item.partition("=")
        overrides[name.strip()] = int(value)

    out = pathlib.Path(args.out)
    preset = Preset.validate(args.preset)
    for kernel in (name.strip() for name in args.kernels.split(",") if name.strip()):
        meta = export(kernel, preset, args.datatype, args.seed, out, overrides or None)
        shapes = ", ".join(f"{n}{tuple(v['shape'])}" for n, v in meta["arrays"].items())
        print(f"{kernel}: {len(meta['params'])} args [{shapes}] -> {out / kernel}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
