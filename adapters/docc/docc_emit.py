"""Emit C++ for one HPCAgent-Bench kernel by tracing its NumPy reference through DOCC.

Runs under DOCC's interpreter, not HPCAgent-Bench's: the two environments pin
different torch builds, so the optimizer in ``harness/optimizers.py`` invokes this
as a subprocess and reads the JSON on stdout.

Imports nothing from ``hpcagent_bench`` -- the caller passes the parts of the C-ABI
binding that matter (pointer shapes, symbol names, scalar values) as JSON.

The kernel is traced with ``symbolic_shapes``, so array extents become ``_sN``
int64 entry parameters and the emitted code is valid at any size. ``shape_sources``
maps each ``_sN`` back to the (argument, dimension) it came from, which is what lets
the caller bind them to the ABI's size arguments.
"""

from __future__ import annotations

import argparse
import importlib.util
import inspect
import json
import sys
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

if TYPE_CHECKING:
    from collections.abc import Callable


def load_kernel(module_path: str, entry: str) -> Callable[..., Any]:
    """Import ``<kernel>_numpy.py`` directly and return its ``entry`` function.

    The entry is named per kernel (``kernel``, ``conv_2d``, ``row_reduce``, ...),
    so the caller passes the manifest's ``func_name`` rather than guessing.
    """
    path = Path(module_path)
    spec = importlib.util.spec_from_file_location(path.stem, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot import a module from {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    function = getattr(module, entry, None)
    if function is None:
        raise RuntimeError(f"{path} defines no {entry!r} function")
    return function


def build_inputs(
    kernel: Callable[..., Any],
    sizes: dict[str, int],
    pointers: dict[str, list[str]],
    scalars: dict[str, float],
    dtype: str,
) -> tuple[tuple[Any, ...], list[str]]:
    """Trace arguments in the NumPy kernel's own parameter order.

    Arrays are filled with a fixed-seed draw: the values never reach the emitted
    code, only the shapes and dtypes do.
    """
    params = list(inspect.signature(kernel).parameters)
    rng = np.random.default_rng(0)
    args: list[Any] = []
    for name in params:
        if name in pointers:
            shape = tuple(sizes[symbol] for symbol in pointers[name])
            args.append(rng.random(shape).astype(dtype))
        elif name in sizes:
            # Some kernels take their extents explicitly (``for i in range(M)``).
            args.append(int(sizes[name]))
        elif name in scalars:
            args.append(np.dtype(dtype).type(scalars[name]))
        else:
            raise RuntimeError(f"parameter {name!r} is neither a pointer, extent nor scalar")
    return tuple(args), params


def symbol_bindings(
    shape_sources: list[tuple[int, int]],
    params: list[str],
    pointers: dict[str, list[str]],
) -> dict[str, str]:
    """Map each ``_sN`` entry parameter to the ABI size symbol it stands for.

    ``shape_sources[n] == (arg_index, dim_index)`` names the traced argument and
    dimension DOCC derived ``_sn`` from; the pointer's declared shape turns that
    into an ABI symbol.
    """
    bindings: dict[str, str] = {}
    for index, (arg_index, dim_index) in enumerate(shape_sources):
        name = params[arg_index]
        shape = pointers.get(name)
        if shape is None:
            raise RuntimeError(f"_s{index} came from non-pointer argument {name!r}")
        bindings[f"_s{index}"] = shape[dim_index]
    return bindings


def emit(
    module_path: str,
    entry: str,
    sizes: dict[str, int],
    pointers: dict[str, list[str]],
    scalars: dict[str, float],
    dtype: str,
) -> dict[str, Any]:
    """Trace the kernel and return its generated C++ plus the call metadata."""
    from docc.python import native
    from docc.sdfg import AnalysisManager

    kernel = load_kernel(module_path, entry)
    args, params = build_inputs(kernel, sizes, pointers, scalars, dtype)

    program = native(
        kernel,
        target="none",
        einsum=False,
        **{
            "symbolic_shapes": True,
            "library_node_expansion.force_expand": True,
        },
    )
    compiled = program.compile(*args)
    sdfg = compiled.sdfg

    loop_analysis = AnalysisManager(sdfg).loop_analysis()
    return {
        "cpp": sdfg.to_cpp(),
        "entry": sdfg.name,
        "arguments": list(sdfg.arguments),
        "params": params,
        "symbol_bindings": symbol_bindings([tuple(pair) for pair in compiled.shape_sources], params, pointers),
        "outermost_nests": len(loop_analysis.outermost_loops()),
        "trace_sizes": sizes,
    }


def emit_tuned(artifact_dir: str, pointers: dict[str, list[str]]) -> dict[str, Any]:
    """Emit from an already-tuned SDFG instead of building one.

    The artifact carries DOCC's trace facts (``params``, ``shape_sources``); the ABI
    mapping is still done here, so the manifest's extents stay on HPCAgent-Bench's side.
    """
    from docc.sdfg import AnalysisManager, StructuredSDFG

    directory = Path(artifact_dir)
    artifact = json.loads((directory / "artifact.json").read_text())
    sdfg = StructuredSDFG.from_file(str(directory / "tuned.sdfg.json"))

    arguments = list(sdfg.arguments)
    if arguments != artifact["arguments"]:
        raise RuntimeError(
            f"{directory}: tuned.sdfg.json takes {arguments}, but artifact.json records "
            f"{artifact['arguments']}; the artifact is stale"
        )

    loop_analysis = AnalysisManager(sdfg).loop_analysis()
    return {
        "cpp": sdfg.to_cpp(),
        "entry": sdfg.name,
        "arguments": arguments,
        "params": artifact["params"],
        "symbol_bindings": symbol_bindings(
            [tuple(pair) for pair in artifact["shape_sources"]], artifact["params"], pointers
        ),
        "outermost_nests": len(loop_analysis.outermost_loops()),
        "tuned_nests": artifact.get("tuned_nests", []),
        "docc_version": artifact.get("docc_version", "unknown"),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="docc_emit")
    parser.add_argument("--numpy-module")
    parser.add_argument("--entry", help="the reference's entry function name")
    parser.add_argument("--sizes", help="JSON {symbol: int}")
    parser.add_argument("--pointers", required=True, help="JSON {name: [symbol, ...]}")
    parser.add_argument("--scalars", help="JSON {name: value}")
    parser.add_argument("--dtype", default="float64")
    parser.add_argument("--tuned-artifact", help="a tuned artifact directory; skips tracing")
    parser.add_argument("--out", required=True, help="where to write the result JSON")
    args = parser.parse_args(argv)

    pointers = json.loads(args.pointers)
    if args.tuned_artifact:
        result = emit_tuned(args.tuned_artifact, pointers)
    else:
        missing = [
            name
            for name, value in (
                ("--numpy-module", args.numpy_module),
                ("--entry", args.entry),
                ("--sizes", args.sizes),
                ("--scalars", args.scalars),
            )
            if value is None
        ]
        if missing:
            parser.error(f"{', '.join(missing)} are required without --tuned-artifact")
        result = emit(
            args.numpy_module,
            args.entry,
            json.loads(args.sizes),
            pointers,
            json.loads(args.scalars),
            args.dtype,
        )
    Path(args.out).write_text(json.dumps(result))
    return 0


if __name__ == "__main__":
    sys.exit(main())
