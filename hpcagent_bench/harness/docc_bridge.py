"""Generate a C++ submission by tracing a kernel's NumPy reference through DOCC.

DOCC and HPCAgent-Bench pin different torch builds, so DOCC never runs in this
interpreter: :func:`emit_metadata` drives ``adapters/docc/docc_emit.py`` under
DOCC's own Python and reads back the generated translation unit plus the metadata
needed to call it.

DOCC's entry takes its arguments in the NumPy kernel's parameter order followed by
one ``int64_t`` per distinct array extent; the C-ABI orders them differently and
adds a workspace pair. :func:`build_shim` bridges the two, so the submission is the
generated code plus a thin forwarding function.
"""

from __future__ import annotations

import ast
import json
import operator
import os
import pathlib
import re
import shutil
import subprocess
import tempfile
from typing import TYPE_CHECKING

from hpcagent_bench import paths
from hpcagent_bench.spec import BenchSpec
from hpcagent_bench.support.bindings.stubs import gen_call_stub

if TYPE_CHECKING:
    from collections.abc import Mapping

    from hpcagent_bench.categories import Language
    from hpcagent_bench.support.bindings.contract import Binding

__all__ = [
    "C_DTYPE",
    "DOCC_PYTHON_ENV",
    "build_shim",
    "docc_python",
    "emit_metadata",
    "emitter_path",
    "fixed_parameters",
    "generate_source",
    "include_flags",
    "resolve_extent",
    "shape_expression",
    "trace_environment",
    "trace_sizes",
]

#: Interpreter that can import ``docc``; the adapter has no other way to find it.
DOCC_PYTHON_ENV = "HPCAGENT_BENCH_DOCC_PYTHON"

#: Root of the tuned-artifact store: ``<root>/<kernel>/{tuned.sdfg.json,artifact.json}``.
DOCC_ARTIFACTS_ENV = "HPCAGENT_BENCH_DOCC_ARTIFACTS"

#: Distinct primes, so no two extents share a value at trace time. DOCC keys its
#: shape symbols by value, so equal extents would collapse into one symbol and bake
#: that equality into the generated code.
TRACE_PRIMES = (37, 41, 43, 47, 53, 59, 61, 67, 71, 73, 79, 83)

#: Binding dtype spelling -> the C spelling DOCC emits for it.
C_DTYPE = {
    "float64": "double",
    "float32": "float",
    "int64": "int64_t",
    "int32": "int32_t",
}

#: Arithmetic a declared extent may use (``2 * R + 1``). Deliberately not ``eval``:
#: extents are manifest data, and integer arithmetic is all they ever need.
EXTENT_OPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
}

#: An identifier inside a declared extent.
EXTENT_NAME = re.compile(r"[A-Za-z_]\w*")


def docc_python() -> str:
    """The interpreter to run the emitter with, from the environment."""
    interpreter = os.environ.get(DOCC_PYTHON_ENV)
    if not interpreter:
        raise NotImplementedError(
            f"set {DOCC_PYTHON_ENV} to a python that can import 'docc' "
            "(DOCC cannot share this environment: the two pin different torch builds)"
        )
    if not pathlib.Path(interpreter).exists():
        raise NotImplementedError(f"{DOCC_PYTHON_ENV}={interpreter!r} does not exist")
    return interpreter


def emitter_path() -> pathlib.Path:
    """Location of the out-of-tree emitter script."""
    return paths.ROOT / "adapters" / "docc" / "docc_emit.py"


def artifact_dir(kernel: str) -> pathlib.Path | None:
    """The tuned artifact for ``kernel``, or ``None`` when the store has no entry."""
    root = os.environ.get(DOCC_ARTIFACTS_ENV)
    if not root:
        return None
    candidate = pathlib.Path(root) / kernel.rsplit("/", 1)[-1]
    return candidate if (candidate / "artifact.json").exists() else None


def numpy_module(spec: BenchSpec) -> pathlib.Path:
    """The kernel's canonical NumPy reference."""
    return paths.BENCHMARKS / spec.relative_path / f"{spec.module_name}_numpy.py"


def fixed_parameters(spec: BenchSpec) -> dict[str, int]:
    """Manifest parameters that every preset pins to the same integer.

    Only these can be baked into the generated code; one the presets disagree on
    (or that fuzzing varies) is left out, so an extent needing it is declined
    rather than silently compiled at one preset's value.
    """
    candidates: dict[str, int | None] = {}
    for preset in (spec.parameters or {}).values():
        for name, value in preset.items():
            if not isinstance(value, int) or isinstance(value, bool):
                candidates[name] = None
            elif name not in candidates:
                candidates[name] = value
            elif candidates[name] != value:
                candidates[name] = None
    return {name: value for name, value in candidates.items() if value is not None}


def trace_environment(spec: BenchSpec, binding: Binding) -> dict[str, int]:
    """Trace value for every name a declared extent may mention.

    Size symbols get a distinct prime; constants and preset-invariant manifest
    parameters get their real value, since the generated code bakes them in.
    """
    symbols = [arg.name for arg in binding.scalars if arg.role == "symbol"]
    if len(symbols) > len(TRACE_PRIMES):
        raise NotImplementedError(f"{len(symbols)} size symbols exceeds the {len(TRACE_PRIMES)} trace primes")
    environment = dict(zip(symbols, TRACE_PRIMES, strict=False))
    for name, value in {**fixed_parameters(spec), **dict(binding.constants)}.items():
        environment.setdefault(name, int(value))
    return environment


def resolve_extent(extent: str, environment: Mapping[str, int]) -> int:
    """Evaluate a declared extent (``N``, ``9``, ``2 * R + 1``) to its trace value."""
    try:
        tree = ast.parse(extent, mode="eval").body
    except SyntaxError:
        raise NotImplementedError(f"cannot parse extent {extent!r}") from None

    def evaluate(node: ast.expr) -> int:
        if isinstance(node, ast.Constant) and isinstance(node.value, int):
            return node.value
        if isinstance(node, ast.Name):
            if node.id not in environment:
                raise NotImplementedError(f"extent {extent!r} needs {node.id!r}, which no preset pins")
            return environment[node.id]
        if isinstance(node, ast.BinOp) and type(node.op) in EXTENT_OPS:
            return EXTENT_OPS[type(node.op)](evaluate(node.left), evaluate(node.right))
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
            return -evaluate(node.operand)
        raise NotImplementedError(f"unsupported extent expression {extent!r}")

    return evaluate(tree)


def trace_sizes(spec: BenchSpec, binding: Binding) -> dict[str, int]:
    """Trace value for every name and every declared extent of the kernel."""
    environment = trace_environment(spec, binding)
    extents = {extent: resolve_extent(extent, environment) for arg in binding.pointers for extent in (arg.shape or ())}
    seen: dict[int, str] = {}
    for extent, value in extents.items():
        if value in seen:
            raise NotImplementedError(
                f"extents {seen[value]!r} and {extent!r} both trace to {value}; DOCC keys its "
                "shape symbols by value and would bake that accidental equality into the code"
            )
        seen[value] = extent
    return {**environment, **extents}


def shape_expression(extent: str, binding: Binding, environment: Mapping[str, int]) -> str:
    """A declared extent rewritten as C++ that is valid in the ABI's scope.

    Names the ABI passes stay symbolic; the rest are pinned values, so they are
    substituted -- the generated code could not refer to them otherwise.
    """
    abi = {arg.name for arg in binding.args}

    def substitute(match: re.Match[str]) -> str:
        name = match.group(0)
        if name in abi:
            return name
        if name in environment:
            return str(environment[name])
        raise NotImplementedError(f"extent {extent!r} needs {name!r}, which the ABI does not pass")

    return EXTENT_NAME.sub(substitute, extent)


def emit_metadata(spec: BenchSpec, binding: Binding, dtype: str = "float64", tuned: pathlib.Path | None = None) -> dict:
    """Emit ``spec``'s C++ under DOCC and return it with the call metadata.

    With ``tuned`` the emitter reads an already-tuned SDFG instead of building one; the
    ABI mapping is unchanged either way.
    """
    pointers = {arg.name: list(arg.shape or ()) for arg in binding.pointers}
    # Values never reach the generated code; only shapes and dtypes do.
    scalars = {arg.name: 1.5 for arg in binding.scalars if arg.role != "symbol"}
    work = pathlib.Path(tempfile.mkdtemp(prefix=f"docc_{spec.module_name}_"))
    try:
        out = work / "emit.json"
        command = [docc_python(), str(emitter_path()), "--pointers", json.dumps(pointers)]
        if tuned is not None:
            command += ["--tuned-artifact", str(tuned)]
        else:
            command += [
                "--numpy-module",
                str(numpy_module(spec)),
                "--entry",
                spec.func_name,
                "--sizes",
                json.dumps(trace_sizes(spec, binding)),
                "--scalars",
                json.dumps(scalars),
                "--dtype",
                dtype,
            ]
        command += ["--out", str(out)]
        # DOCC wipes DOCC_TMP on every trace, so give it a private one.
        env = {**os.environ, "DOCC_TMP": str(work / "tmp")}
        done = subprocess.run(command, capture_output=True, text=True, env=env, check=False)
        if done.returncode != 0:
            raise RuntimeError(f"DOCC emit failed:\n{done.stdout[-2000:]}\n{done.stderr[-2000:]}")
        return json.loads(out.read_text())
    finally:
        shutil.rmtree(work, ignore_errors=True)


def build_shim(binding: Binding, meta: dict, language: Language, environment: Mapping[str, int]) -> str:
    """A C-ABI function forwarding to DOCC's entry in its own argument order."""
    stub = gen_call_stub(binding, language)
    header = stub[stub.index('extern "C"') :].split("{", 1)[0].rstrip() + " {"

    pointers = {arg.name: arg for arg in binding.pointers}
    symbol_bindings = meta["symbol_bindings"]

    call_args = []
    for name in meta["arguments"]:
        if name in symbol_bindings:
            call_args.append(shape_expression(symbol_bindings[name], binding, environment))
        elif name in pointers and pointers[name].is_const:
            # DOCC's entry takes every pointer mutable; the ABI marks inputs const.
            call_args.append(f"const_cast<{C_DTYPE[pointers[name].dtype]} *>({name})")
        else:
            call_args.append(name)

    body = [f"    {meta['entry']}({', '.join(call_args)});"]
    if "workspace" in header:
        body.insert(0, "    (void)workspace; (void)workspace_size;")
    return "\n".join([header, *body, "}", ""])


def include_flags() -> list[str]:
    """``-I`` flags for the RTL headers DOCC's translation unit includes.

    Queried from DOCC rather than guessed, and cached: the path follows its install.
    """
    out = subprocess.run(
        [
            docc_python(),
            "-c",
            (
                "from docc.sdfg._sdfg import _default_include_paths;"
                "print('\\n'.join(str(p) for p in _default_include_paths()))"
            ),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    if out.returncode != 0:
        raise RuntimeError(f"could not query DOCC include paths:\n{out.stderr[-2000:]}")
    return [f"-I{line}" for line in out.stdout.split() if line]


def generate_source(kernel: str, language: Language, dtype: str = "float64", tuned: bool = False) -> str:
    """The full submission: DOCC's translation unit plus the C-ABI shim.

    With ``tuned`` a vibetuned artifact is required; absent one the caller would silently
    get the untuned kernel back, which would look like a tuning result that is not one.
    """
    spec = BenchSpec.load(kernel)
    binding = binding_of(spec)
    artifact = artifact_dir(kernel) if tuned else None
    if tuned and artifact is None:
        raise NotImplementedError(
            f"no tuned artifact for {kernel!r} under {DOCC_ARTIFACTS_ENV}={os.environ.get(DOCC_ARTIFACTS_ENV)!r}"
        )
    meta = emit_metadata(spec, binding, dtype, tuned=artifact)
    return meta["cpp"] + "\n" + build_shim(binding, meta, language, trace_sizes(spec, binding))


def binding_of(spec: BenchSpec) -> Binding:
    """The kernel's C-ABI binding (imported lazily to keep this module cheap)."""
    from hpcagent_bench.support.bindings.contract import binding_from_spec

    return binding_from_spec(spec)
