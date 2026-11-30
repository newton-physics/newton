# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import inspect
import warnings
from collections.abc import Callable
from functools import wraps
from typing import Any, ParamSpec, TypeVar, cast

from ..exceptions import NewtonDeprecationWarning

_P = ParamSpec("_P")
_R = TypeVar("_R")


def external_stacklevel() -> int:
    """Return the ``stacklevel`` that attributes a warning issued by the caller to the first frame outside Newton.

    Skip internal forwarding frames so proxies such as ModelView preserve the
    warning's user-code location on Python versions without skip_file_prefixes.
    """
    frame = inspect.currentframe().f_back
    stacklevel = 1
    try:
        while frame is not None and frame.f_globals.get("__name__", "").startswith("newton._src."):
            stacklevel += 1
            frame = frame.f_back
    finally:
        del frame
    return stacklevel


def warn_deprecation(message: str) -> None:
    """Emit a deprecation warning at the caller outside Newton internals."""
    warnings.warn(message, NewtonDeprecationWarning, stacklevel=external_stacklevel())


class DeprecatedAlias:
    """Data descriptor that forwards a deprecated name to another attribute and warns on every access.

    Works on the class and on instances: ``Owner.old`` and ``obj.old`` read
    ``Owner.<target>`` and ``obj.<target>``; ``obj.old = value`` writes
    ``obj.<target>``.
    """

    def __init__(self, target: str, message: str) -> None:
        """Initialize the descriptor.

        Args:
            target: Name of the attribute the alias forwards to.
            message: Deprecation message emitted on every access.
        """
        self._target = target
        self._message = message
        self.__doc__ = f"Deprecated. {message}"

    def __get__(self, instance: object, owner: type | None = None) -> Any:
        if instance is None:
            if not hasattr(owner, self._target):
                return self
            warn_deprecation(self._message)
            return getattr(owner, self._target)
        warn_deprecation(self._message)
        return getattr(instance, self._target)

    def __set__(self, instance: object, value: Any) -> None:
        warn_deprecation(self._message)
        setattr(instance, self._target, value)


def deprecated_subclass(cls: type, name: str, message: str) -> type:
    """Return a subclass of *cls* named *name* that warns when it is instantiated.

    Use it for a deprecated public name of a class that became private.
    Unlike :class:`DeprecatedAlias`, reading the name does not warn, so
    introspection such as :func:`inspect.getmembers` stays quiet.

    Args:
        cls: Class the deprecated name stands for.
        name: Deprecated class name.
        message: Deprecation message emitted on every instantiation.

    Returns:
        The subclass.
    """

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        warn_deprecation(message)
        cls.__init__(self, *args, **kwargs)

    owner = cls.__qualname__.rpartition(".")[0]
    return type(
        name,
        (cls,),
        {
            "__init__": __init__,
            "__doc__": f"Deprecated. {message}",
            "__module__": cls.__module__,
            "__qualname__": f"{owner}.{name}" if owner else name,
            "_newton_deprecated_alias": True,
        },
    )


class UnavailableAttribute:
    """Data descriptor that turns an unavailable attribute into a hard error.

    Deleting an attribute outright is silent on assignment: ``obj.old_name =
    value`` simply creates an unused instance attribute, so code written
    against the old API keeps running while its writes are ignored. Shadowing
    the name with a data descriptor makes reads, writes, and deletes raise
    :class:`AttributeError` with migration guidance instead.

    Reads raise :class:`AttributeError`, so ``hasattr()`` reports ``False`` and
    ``getattr(obj, name, default)`` still falls back to *default*.
    """

    __slots__ = ("_message",)

    def __init__(self, message: str) -> None:
        """Initialize the descriptor.

        Args:
            message: Error message raised on every access.
        """
        self._message = message

    def __get__(self, instance: object, owner: type | None = None) -> Any:
        raise AttributeError(self._message)

    def __set__(self, instance: object, value: Any) -> None:
        raise AttributeError(self._message)

    def __delete__(self, instance: object) -> None:
        raise AttributeError(self._message)


class RemovedAttribute(UnavailableAttribute):
    """Data descriptor that turns a removed attribute into a hard error naming its replacement."""

    __slots__ = ("_removed_in", "_replacement")

    def __init__(self, replacement: str, *, removed_in: str) -> None:
        """Initialize the descriptor.

        Args:
            replacement: Name of the attribute to use instead, unqualified.
            removed_in: Newton release that removed the attribute.
        """
        super().__init__(f"This attribute was removed in Newton {removed_in}; use {replacement} instead.")
        self._replacement = replacement
        self._removed_in = removed_in

    def __set_name__(self, owner: type, name: str) -> None:
        self._message = (
            f"{owner.__name__}.{name} was removed in Newton {self._removed_in}; "
            f"use {owner.__name__}.{self._replacement} instead."
        )


def deprecate_nonkeyword_arguments(func: Callable[_P, _R]) -> Callable[_P, _R]:
    """Warn when keyword-only parameters are supplied positionally."""
    sig = inspect.signature(func)
    params = list(sig.parameters.values())
    positional_count = 0
    keyword_only_names: list[str] = []

    for param in params:
        if param.kind == inspect.Parameter.KEYWORD_ONLY:
            keyword_only_names.append(param.name)
        elif not keyword_only_names and param.kind in (
            inspect.Parameter.POSITIONAL_ONLY,
            inspect.Parameter.POSITIONAL_OR_KEYWORD,
        ):
            positional_count += 1
        elif param.kind == inspect.Parameter.VAR_POSITIONAL:
            raise TypeError(f"{func.__qualname__}() cannot use deprecate_nonkeyword_arguments with *args")

    if not keyword_only_names:
        return func

    @wraps(func)
    def wrapper(*args: Any, **kwargs: Any) -> _R:
        extra_count = len(args) - positional_count
        if extra_count <= 0:
            return func(*args, **kwargs)

        if extra_count > len(keyword_only_names):
            try:
                sig.bind(*args, **kwargs)
            except TypeError as exc:
                raise TypeError(str(exc)) from None
            return func(*args, **kwargs)

        positional_kwargs = dict(zip(keyword_only_names, args[positional_count:], strict=False))
        for name in positional_kwargs:
            if name in kwargs:
                raise TypeError(f"{func.__qualname__}() got multiple values for argument '{name}'")

        kwargs.update(positional_kwargs)
        parameter_list = ", ".join(f"'{name}'" for name in positional_kwargs)
        warnings.warn(
            f"Passing {parameter_list} positionally to {func.__qualname__}() is deprecated. "
            "Pass these arguments as keyword arguments instead.",
            NewtonDeprecationWarning,
            stacklevel=2,
        )
        return func(*args[:positional_count], **kwargs)

    return cast(Callable[_P, _R], wrapper)
