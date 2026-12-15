# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

# ruff: noqa: TID253 - loaded only with the optional MuJoCo backend.

"""Differentiation rules for Newton's MuJoCo Warp bindings.

MuJoCo Warp disables automatic differentiation for many kernels. On a Warp
tape, each public call needs a registered rule to record a custom backward
pass or validated kernel adjoints. Newton keeps these rules in its own
registry so other callers can use the installed MuJoCo Warp API unchanged.
"""

import contextlib
import copy
import dataclasses
import functools
import inspect
import itertools
from collections.abc import Callable, Iterator, Sequence
from typing import Any

import warp as wp
from mujoco_warp._src import types, warp_util
from warp._src import context as wp_context
from warp._src import types as wp_types


@dataclasses.dataclass(frozen=True)
class Recording:
    """Capture the forward values a backward function needs.

    A taped call creates one saved value for backward. An untaped replay can refresh
    several live recordings that use the same buffers. Only the saved values survive
    the forward call.

    Attributes:
      states: values to populate during the call
      kernel_callbacks: map each required kernel to a callback for its first launch
      save_outputs: finish populating each value after the forward succeeds
    """

    states: Sequence[object]
    kernel_callbacks: Callable[[Any], dict[wp.Kernel, Callable]] | None = None
    save_outputs: Callable[[Any], None] | None = None


class _ScratchTape(wp.Tape):
    """Tape a wrapped forward runs on; wrapped functions it calls pass through as if untaped."""

    def __init__(self, recording: Recording | None, foreign=()):
        super().__init__()
        self.recording = recording
        self.callbacks = {}
        if recording and recording.kernel_callbacks:
            for state in recording.states:
                for kernel, callback in _call(None, recording.kernel_callbacks, state).items():
                    self.callbacks.setdefault(kernel, []).append(callback)
        self.foreign_ids = {id(array) for _, array in foreign}

    def record_launch(self, kernel, dim, max_blocks, inputs, outputs, *args, **kwargs):
        # Stateful VJPs can release temporaries as the forward proceeds.
        # Keep launches that need checking for access to other gradient arrays.
        if self.recording is None or (self.foreign_ids and any(id(a) in self.foreign_ids for a in (*inputs, *outputs))):
            super().record_launch(kernel, dim, max_blocks, inputs, outputs, *args, **kwargs)
        if self.callbacks and (callbacks := self.callbacks.pop(kernel, None)):
            params = inspect.signature(kernel.func).parameters
            bound = dict(zip(params, (*inputs, *outputs), strict=True))
            for save in callbacks:
                _call(None, save, bound)

    def save_outputs(self, name: str):
        if self.callbacks:
            raise RuntimeError(f"Missing expected kernel launch for '{name}'.")
        if self.recording and self.recording.save_outputs:
            for state in self.recording.states:
                _call(None, self.recording.save_outputs, state)


@dataclasses.dataclass
class _Backward:
    """Keep the original array bindings and validate their gradient lifetime on every reverse."""

    name: str
    arrays: list[wp.array]
    apply: Callable[[], None]
    outputs: tuple[wp.array, ...]
    state: object | None = None
    device: wp.Device = dataclasses.field(default_factory=wp.get_device)

    def __call__(self):
        if any(a.grad is None for a in self.arrays):
            raise RuntimeError(f"Gradients for '{self.name}' were disabled after recording.")
        # A solver can leave its device scope before the caller runs backward.
        with wp.ScopedDevice(self.device):
            _call(None, self.apply)


def recorded_states(tape: wp.Tape) -> Iterator[tuple[int, object]]:
    """Yield launch indices and saved forward states on the tape, most recent first."""
    for index in range(len(tape.launches) - 1, -1, -1):
        launch = tape.launches[index]
        if isinstance(launch, _Backward) and launch.state is not None:
            yield index, launch.state


def snapshot(obj: object, memo: dict[int, object] | None = None):
    """Retain the current dataclass bindings, including nested fields, without copying arrays."""
    if not dataclasses.is_dataclass(obj) or isinstance(obj, type):
        return obj
    if memo is None:
        memo = {}
    if id(obj) not in memo:
        result = copy.copy(obj)
        memo[id(obj)] = result
        for name, value in vars(obj).items():
            if dataclasses.is_dataclass(value):
                vars(result)[name] = snapshot(value, memo)
    return memo[id(obj)]


def array_bounds(a: wp.array) -> tuple[int, int]:
    """Return the enclosing half-open byte range of a nonempty array, without reading it."""
    if a.is_contiguous:
        return a.ptr, a.ptr + a.size * a.strides[-1]
    lo = hi = a.ptr
    for n, stride in zip(a.shape, a.strides, strict=True):
        offset = (n - 1) * stride
        lo += min(0, offset)
        hi += max(0, offset)
    return lo, hi + wp_types.type_size_in_bytes(a.dtype)


def _byte_spans(a: wp.array) -> Iterator[tuple[int, int]]:
    """Iterate the contiguous runs of a sliced or transposed array in address order."""
    start, end = array_bounds(a)
    if a.is_contiguous:
        yield start, end
        return
    width = wp_types.type_size_in_bytes(a.dtype)
    axes = []
    for stride, n in sorted((abs(s), n) for n, s in zip(a.shape, a.strides, strict=True) if n > 1 and s):
        if stride == width:
            width *= n
        else:
            axes.append(range(0, n * stride, stride))
    for offsets in itertools.product(*reversed(axes)):
        addr = start + sum(offsets)
        yield addr, addr + width


def overlaps(a: wp.array, b: wp.array) -> bool:
    """Whether two Warp arrays share storage, including views with different offsets."""
    if not a.size or not b.size or a.device != b.device:
        return False
    if a.ptr == b.ptr:
        return True
    a0, a1 = array_bounds(a)
    b0, b1 = array_bounds(b)
    if a0 >= b1 or b0 >= a1:
        return False
    if a.is_contiguous and b.is_contiguous:
        return True
    # A pair of interleaved views can have overlapping bounds but no common elements.
    left, right = _byte_spans(a), _byte_spans(b)
    x, y = next(left), next(right)
    while x is not None and y is not None:
        if x[1] <= y[0]:
            x = next(left, None)
        elif y[1] <= x[0]:
            y = next(right, None)
        else:
            return True
    return False


def _retain_native_input(arg, pending: set[wp.array], saved: dict[wp.array, wp.array]):
    """Keep a native argument's original value and gradient binding across an overwrite."""
    if wp_types.is_struct(arg):
        # Warp passes nested structs by value. Rebuild only the path to a saved read.
        result = arg
        for field in arg._cls.vars:
            value = getattr(arg, field)
            retained = _retain_native_input(value, pending, saved)
            if retained is not value:
                if result is arg:
                    result = arg._cls()
                    result.assign(arg)
                setattr(result, field, retained)
        return result
    if not isinstance(arg, wp.array) or (arg not in pending and not any(overlaps(arg, out) for out in pending)):
        return arg
    if arg not in saved:
        # A gradient view must have the same layout as its primal.
        value = wp.empty(arg.shape, dtype=arg.dtype, device=arg.device, strides=arg.strides)
        wp.copy(value, arg)
        value.grad = arg.grad
        saved[arg] = value
    return saved[arg]


def _save_native_reads(tape: wp.Tape, outputs: tuple[wp.array, ...]):
    """Save kernel inputs for backward before an in-place call overwrites them."""
    pending = set(outputs)
    saved = {}

    for index in range(len(tape.launches) - 1, -1, -1):
        launch = tape.launches[index]
        if isinstance(launch, _Backward):
            pending.difference_update(launch.outputs)
        elif isinstance(launch, list):
            inputs = launch[3]
            for i, a in enumerate(inputs):
                retained = _retain_native_input(a, pending, saved)
                if retained is a:
                    continue
                if inputs is launch[3]:
                    inputs = list(inputs)
                    tape.launches[index] = [*launch[:3], inputs, *launch[4:]]
                inputs[i] = retained
            for a in launch[4]:
                if isinstance(a, wp.array):
                    pending.discard(a)
        if not pending:
            break


def _call(tape: wp.Tape | None, fn: Callable, *args, verify_access: bool = True, **kwargs):
    """Calls `fn` with `tape` as the active Warp tape (`None` pauses recording)."""
    with contextlib.ExitStack() as cleanup:
        cleanup.callback(vars(wp_context.runtime).__setitem__, "tape", wp_context.runtime.tape)
        cleanup.callback(
            vars(wp.config).__setitem__,
            "verify_autograd_array_access",
            wp.config.verify_autograd_array_access,
        )
        wp_context.runtime.tape = tape
        if not verify_access:
            wp.config.verify_autograd_array_access = False
        return fn(*args, **kwargs)


def _is_float(arr: wp.array) -> bool:
    """Returns whether `arr` has a float scalar type, including float vectors and matrices."""
    return wp_types.type_is_float(wp_types.type_scalar_type(arr.dtype))


def _accessed(launches: Sequence[list | Callable]) -> set[int]:
    """Returns `id(arr)` for arrays that recorded launches read or write."""
    arrays = []
    for l in launches:
        if isinstance(l, list) and all(
            (l[1],) if isinstance(l[1], int) else l[1]
        ):  # kernel launch: [kernel, dim, max_blocks, inputs, outputs, ...]
            arrays += [*l[3], *l[4]]
        elif inspect.isfunction(l):  # wp.copy(dest, src) records a closure over `dest` and `src`
            cells = inspect.getclosurevars(l).nonlocals
            arrays += [cells.get("src"), cells.get("dest")]
    return {id(a) for a in arrays if isinstance(a, wp.array)}


def _has_adjoint(launch: list | Callable) -> bool:
    """Returns whether a recorded launch is a callable or a kernel compiled with an adjoint."""
    # Kernel options take precedence over module options, as in `wp.Tape.backward`:
    return not isinstance(launch, list) or launch[0].options.get(
        "enable_backward", launch[0].module.options["enable_backward"]
    )


def _fields(cls: type, prefix: str = "") -> tuple[str, ...]:
    """Returns the dotted paths of the array fields of dataclass `cls`, including nested ones."""
    out: list[str] = []
    for f in dataclasses.fields(cls):
        path = f"{prefix}.{f.name}" if prefix else f.name
        if dataclasses.is_dataclass(f.type):
            out.extend(_fields(f.type, path))
        elif warp_util.is_array_spec(f.type):
            out.append(path)
    return tuple(out)


_FIELDS: dict[type, tuple[str, ...]] = {cls: _fields(cls) for cls in (types.Model, types.Data, types.RenderContext)}


def get(obj: object, path: str) -> object:
    """Resolves a dotted attribute path on a dataclass container."""
    for part in path.split("."):
        obj = vars(obj)[part]
    return obj


@dataclasses.dataclass(frozen=True)
class AdjointRule:
    """Reverse-mode rule for an API function.

    The rule lists the arrays the function differentiates. It must also list every field with
    gradients that the forward reads or overwrites: kernel launches and copies between arrays with
    gradients are detected and raise when the field is not listed, while `zero_()`, `fill_()`,
    `assign()`, and copies involving an array without gradients are not detected. Listed Data and
    RenderContext fields and array arguments that are non-empty float arrays get gradients enabled
    automatically; Model fields only when the user enables them.

    `backward` is called with the forward arguments and the tape paused. Like a kernel adjoint, it
    must accumulate (`+=`) into the input gradients and then consume the output gradients: each must
    afterwards equal the cotangent of the array's pre-call contents (zero where the forward overwrote
    it; clone it first when the field is in place), because the earlier call that wrote the array
    receives it next. It must not change `requires_grad`, should keep scratch cotangents in inline
    allocations rather than `Data` gradients, and should recompute intermediates from its inputs
    rather than rely on outputs that later calls may overwrite.

    Attributes:
      backward: accumulates input gradients from output gradients. With neither backward nor
        record, the forward's launches are recorded natively and must support autodiff.
      in_fields: differentiable fields of the first Data argument
      out_fields: differentiable fields of the last Data argument
      model_fields: Model fields that can receive gradients when the user enables `requires_grad`
      render_fields: differentiable fields of the RenderContext argument
      array_args: names of differentiable standalone array arguments
      supported: called untaped with the forward arguments, except during CUDA graph capture;
        returns reasons differentiation is not supported
      record: optional callback to save forward values. When provided, `backward` receives the
        saved value in place of the forward arguments.
    """

    backward: Callable[..., None] | None = None
    in_fields: tuple[str, ...] = ()
    out_fields: tuple[str, ...] = ()
    model_fields: tuple[str, ...] = ()
    render_fields: tuple[str, ...] = ()
    array_args: tuple[str, ...] = ()
    supported: Callable[..., Sequence[str] | str | None] | None = None
    record: Callable[..., Recording | None] | None = None


RULES: dict[str, AdjointRule | None] = {}  # wrapped function name -> rule
_PARAMS: dict[str, tuple[str, ...]] = {}  # wrapped function name -> parameter names


def register_adjoint(
    fn: Callable | str,
    backward: Callable[..., None] | None = None,
    *,
    in_fields: Sequence[str] = (),
    out_fields: Sequence[str] | None = None,
    model_fields: Sequence[str] = (),
    render_fields: Sequence[str] = (),
    array_args: Sequence[str] = (),
    supported: Callable[..., Sequence[str] | str | None] | None = None,
    record: Callable[..., Recording | None] | None = None,
) -> Callable:
    """Registers the `AdjointRule` for API function `fn` (a function or its name).

    Can be called directly or used as a decorator on `backward`. `out_fields` defaults to
    `in_fields`.

    If provided, `record(tape, *args, **kwargs)` runs before the forward. On a tape it
    returns a Recording with one value to pass to backward. With tape=None it returns
    the recordings to refresh, or None to run the forward directly. A record callback
    without a backward can only refresh existing recordings outside a tape.
    """
    name = fn if isinstance(fn, str) else fn.__name__
    if name not in RULES:
        raise ValueError(f"Function {name!r} is not registered as differentiable.")
    out_fields = in_fields if out_fields is None else out_fields
    for seq, valid, label in (
        (in_fields, _FIELDS[types.Data], "Data fields"),
        (out_fields, _FIELDS[types.Data], "Data fields"),
        (model_fields, _FIELDS[types.Model], "Model fields"),
        (render_fields, _FIELDS[types.RenderContext], "RenderContext fields"),
        (array_args, _PARAMS[name], "array_args"),
    ):
        if isinstance(seq, str) or not isinstance(seq, Sequence) or not set(seq).issubset(valid):
            raise ValueError(f"Invalid {label} for {name!r}: {seq!r}")

    def register(bwd: Callable[..., None] | None) -> Callable[..., None] | None:
        fields = (in_fields, out_fields, model_fields, render_fields, array_args)
        RULES[name] = AdjointRule(bwd, *map(tuple, fields), supported=supported, record=record)
        return bwd

    # A direct call installs the rule now. As a decorator, register fills in the backward below.
    register(backward)
    return register if backward is None else backward


def _wrap(fn: Callable) -> Callable:
    """Wraps API function `fn` to validate and record it on an active `wp.Tape`."""
    name = fn.__name__
    params = tuple(inspect.signature(fn).parameters)
    RULES.setdefault(name, None)
    _PARAMS[name] = params

    @functools.wraps(fn)
    def wrapper(*args, **kwargs):
        tape = wp_context.runtime.tape if wp_context.runtime is not None else None
        if isinstance(tape, _ScratchTape):
            return fn(*args, **kwargs)
        rule = RULES.get(name)
        if tape is None:
            recording = rule.record(None, *args, **kwargs) if rule and rule.record else None
            if recording is None:
                return fn(*args, **kwargs)
            scratch = _ScratchTape(recording)
            result = _call(scratch, fn, *args, verify_access=False, **kwargs)
            scratch.save_outputs(name)
            return result

        if rule is None or (rule.record is not None and rule.backward is None):
            raise NotImplementedError(f"Differentiation of '{name}' is not supported.")

        bound = dict(zip(params, args, strict=False), **kwargs)
        # Distinct containers by type in signature order; the first Data is input, the last is output:
        objs = {cls: list({id(o): o for o in map(bound.get, params) if isinstance(o, cls)}.values()) for cls in _FIELDS}
        m, data, rc = objs[types.Model][:1], objs[types.Data], objs[types.RenderContext][:1]

        # Arrays the rule differentiates; all but the opt-in Model fields get gradients enabled:
        roles = ((data[:1], rule.in_fields), (data[-1:], rule.out_fields), (rc, rule.render_fields))
        auto = [*(get(c, p) for cs, fs in roles for c in cs for p in fs), *(bound.get(k) for k in rule.array_args)]
        promote = [a for a in auto if isinstance(a, wp.array) and a.size > 0 and _is_float(a)]
        tracked = [*(get(c, p) for c in m for p in rule.model_fields), *auto]
        allowed = {id(a) for a in tracked}

        # Standalone arrays with (or about to get) gradients must be float `array_args`:
        for k, obj in bound.items():
            if (
                isinstance(obj, wp.array)
                and (obj.requires_grad or any(obj is a for a in promote))
                and (k not in rule.array_args or not _is_float(obj))
            ):
                raise NotImplementedError(f"Differentiation of '{name}' with array argument '{k}' is not supported.")

        # Container fields with gradients must be float fields of the rule; other float fields with
        # gradients (`foreign`) are allowed unless this call reads or writes them (checked below):
        foreign = []
        for cls, cs in objs.items():
            for c in cs:
                for path in _FIELDS[cls]:
                    arr = get(c, path)
                    if (
                        not isinstance(arr, wp.array)
                        or not arr.requires_grad
                        or (id(arr) in allowed and _is_float(arr))
                    ):
                        continue
                    label = f"{cls.__name__} field '{path}'"
                    if not _is_float(arr):
                        raise NotImplementedError(f"Differentiation of '{name}' with {label} is not supported.")
                    foreign.append((label, arr))

        reasons = (
            None
            if rule.supported is None or wp.get_device().is_capturing
            else _call(None, rule.supported, *args, **kwargs)
        )
        if reasons:
            msg = reasons if isinstance(reasons, str) else ", ".join(reasons)
            raise NotImplementedError(f"Differentiation of '{name}' is not supported: {msg}.")

        # A stateful rule can reject an invalid call, including reuse of a retained
        # output. Do this before allocating gradients or changing the tape.
        recording = _call(None, rule.record, tape, *args, **kwargs) if rule.record is not None else None
        if rule.record is not None and (recording is None or len(recording.states) != 1):
            raise ValueError(f"Recording '{name}' on a tape requires exactly one saved value.")

        for arr in promote:
            if not arr.requires_grad:
                arr.requires_grad = True

        # The forward runs on a scratch tape, whose launches are checked before native rules append
        # them to `tape`; custom rules record their backward instead:
        outputs = tuple(
            a for c in data[-1:] for p in rule.out_fields if isinstance(a := get(c, p), wp.array) and a.size
        )
        if recording is not None:
            _call(None, _save_native_reads, tape, outputs)
        fwd_tape = _ScratchTape(recording, foreign)
        result = _call(fwd_tape, fn, *args, verify_access=rule.backward is None, **kwargs)
        launches = fwd_tape.launches

        # Reading a foreign field would drop its gradient, and writing it would send this call's output
        # gradient to the earlier call:
        accessed = _accessed(launches) if foreign else set()
        for label, arr in foreign:
            if id(arr) in accessed:
                raise NotImplementedError(
                    f"Differentiation of '{name}' is not supported: it accesses {label}, which is not declared by this rule."
                )
        if rule.backward is None and not all(map(_has_adjoint, launches)):
            raise NotImplementedError(f"Differentiation of '{name}' requires a backward rule.")

        arrays = [a for a in tracked if isinstance(a, wp.array) and a.size > 0 and a.requires_grad]
        if rule.backward is None:
            tape.launches.extend(launches)
            # Warp registers kernel gradients only in `tape.backward`; register the rule's arrays now,
            # with those of the recorded copies, so that a `tape.zero()` recorded before the first
            # backward (as in a captured graph) zeroes them:
            tape.gradients.update({**fwd_tape.gradients, **{a: a.grad for a in arrays}})
        else:
            if recording is not None:
                fwd_tape.save_outputs(name)
                state = recording.states[0]
                apply = functools.partial(rule.backward, state)
            else:
                state = None
                # Preserve aliases when the same container is passed more than once.
                memo = {}
                saved_args = tuple(snapshot(arg, memo) for arg in args)
                saved_kwargs = {k: snapshot(v, memo) for k, v in kwargs.items()}
                apply = functools.partial(rule.backward, *saved_args, **saved_kwargs)
            tape.record_func(backward=_Backward(name, arrays, apply, outputs, state), arrays=arrays)
        return result

    return wrapper


def differentiable(namespace: dict[str, object]) -> None:
    """Replace public function wrappers in a private copy of MuJoCo Warp's API."""
    for name, obj in namespace.items():
        if name.startswith("_") or not inspect.isfunction(obj):
            continue
        # Stop at the defining module's binding, which may itself be decorated
        # (e.g. event_scope). An unwrapped export already points at this binding.
        original = getattr(inspect.getmodule(obj), obj.__name__, None)
        fn = inspect.unwrap(obj, stop=lambda f, original=original: f is original)
        namespace[name] = _wrap(fn)
