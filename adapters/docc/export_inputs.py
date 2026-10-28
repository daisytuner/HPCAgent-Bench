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


def export(kernel: str, preset: Preset, datatype: str, seed: int, out: pathlib.Path) -> dict[str, Any]:
    spec = BenchSpec.load(kernel)
    function = entry_function(spec)
    params = list(inspect.signature(function).parameters)
    data = data_seeded(kernel, preset, datatype, seed)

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

    meta = {
        "kernel": kernel,
        "entry": spec.func_name,
        "module": str(numpy_module(spec)),
        "preset": preset.text,
        "datatype": datatype,
        "seed": seed,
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
    parser.add_argument("--out", required=True, help="directory to write <kernel>/ into")
    args = parser.parse_args(argv)

    out = pathlib.Path(args.out)
    preset = Preset.validate(args.preset)
    for kernel in (name.strip() for name in args.kernels.split(",") if name.strip()):
        meta = export(kernel, preset, args.datatype, args.seed, out)
        shapes = ", ".join(f"{n}{tuple(v['shape'])}" for n, v in meta["arrays"].items())
        print(f"{kernel}: {len(meta['params'])} args [{shapes}] -> {out / kernel}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
