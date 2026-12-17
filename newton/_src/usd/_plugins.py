# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Discovery of actuator packages that third parties, e.g. actuator OEMs, install next to Newton."""

from __future__ import annotations

import importlib.util
import logging
import os
import shlex
from importlib.metadata import EntryPoint, PackageNotFoundError, entry_points, version

logger = logging.getLogger(__name__)

ACTUATOR_ENTRY_POINT_GROUP = "newton.actuators"
"""Entry point group of actuator packages. Each entry point names a function without arguments that
registers the package's components, e.g. with :func:`newton.actuators.register_actuator_component`."""

ACTUATOR_PACKAGE_INDEX_ENV = "NEWTON_ACTUATOR_PACKAGE_INDEX"
"""Environment variable with the URL of the trusted package index of actuator packages, e.g. SimReady's.
Messages about missing packages refer to it in the ``pip install`` command by name, as its value
may contain credentials."""


def actuator_entry_points() -> tuple[EntryPoint, ...]:
    """Return the installed entry points of :data:`ACTUATOR_ENTRY_POINT_GROUP`."""
    return tuple(entry_points(group=ACTUATOR_ENTRY_POINT_GROUP))


def register_actuator_usd_plugins() -> None:
    """Register the USD schema plugin of each installed actuator package with USD.

    USD only finds schemas registered before its schema registry is built, i.e. before the first
    stage is opened, so this runs on ``import newton``. The plugin is the ``plugInfo.json`` in the
    directory of the top-level package of the entry point, which is located without importing it.
    """
    paths = []
    for entry_point in actuator_entry_points():
        try:
            package = entry_point.module.split(".", 1)[0]
            spec = importlib.util.find_spec(package)
        except Exception as exc:
            logger.warning("Cannot locate the actuator package of entry point %r: %s", entry_point.name, exc)
            continue
        if spec is None:
            continue
        if spec.origin is None:
            logger.warning(
                "Actuator package %r of entry point %r is a namespace package; its USD schemas are not registered, "
                "put plugInfo.json into a regular package",
                package,
                entry_point.name,
            )
            continue
        directory = os.path.dirname(spec.origin)
        if os.path.isfile(os.path.join(directory, "plugInfo.json")):
            paths.append(directory)
    if paths:
        from pxr import Plug

        for path in paths:
            try:
                Plug.Registry().RegisterPlugins(path)
            except Exception as exc:
                logger.warning("Cannot register the USD plugin of actuator package in %r: %s", path, exc)


def check_requirement(requirement: str) -> tuple[bool, str | None]:
    """Check that a package a USD asset requires is installed in a matching version.

    Args:
        requirement: Requirement specifier, e.g. ``"custom-actuator>=0.1"``.

    Returns:
        Whether the package is installed, and a description of the problem including the
        ``pip install`` command that fixes it, or ``None``.
    """
    from packaging.requirements import InvalidRequirement, Requirement

    try:
        parsed = Requirement(requirement)
    except InvalidRequirement as exc:
        return True, f"has an invalid package requirement {requirement!r}: {exc}"
    if parsed.url:
        return True, f"has the package requirement {requirement!r} with a direct URL, which is not allowed"
    if parsed.marker is not None and not parsed.marker.evaluate():
        return True, None
    index = os.environ.get(ACTUATOR_PACKAGE_INDEX_ENV)
    index_option = f'--index-url "${ACTUATOR_PACKAGE_INDEX_ENV}" ' if index else ""
    command = f"pip install {index_option}{shlex.quote(requirement)}"
    try:
        installed = version(parsed.name)
    except PackageNotFoundError:
        return False, f"requires the package {requirement!r}, which is not installed; install it with `{command}`"
    if not parsed.specifier.contains(installed, prereleases=True):
        return True, (
            f"requires the package {requirement!r}, but version {installed} is installed; update it with `{command}`"
        )
    return True, None
