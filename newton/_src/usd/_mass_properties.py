# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Read USD mass schemas and collider state for the shared body-mass resolution.

Imported lazily by the USD importer so PXR remains an optional dependency. The
resolution itself lives in :mod:`._body_mass`, which does not import ``pxr``.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from . import utils as usd
from ._body_mass import MassAPIValues

if TYPE_CHECKING:
    from pxr import Usd


def _is_enabled_collider(prim: Usd.Prim) -> bool:
    from pxr import UsdPhysics

    if collider := UsdPhysics.CollisionAPI(prim):
        return collider.GetCollisionEnabledAttr().Get()
    return False


def _is_disabled_rigid_body(prim: Usd.Prim) -> bool:
    from pxr import UsdPhysics

    return UsdPhysics.RigidBodyAPI(prim).GetRigidBodyEnabledAttr().Get() is False


def _owns_descendants(prim: Usd.Prim) -> bool:
    """Whether geometry below ``prim`` belongs to ``prim``'s rigid body, as the native physics parser assigns colliders."""
    from pxr import UsdPhysics

    if not prim.HasAPI(UsdPhysics.RigidBodyAPI):
        return False
    return not (_is_disabled_rigid_body(prim) and usd.physics_parser_skips_disabled_bodies())


def _read_mass_api(prim: Usd.Prim, *, read_newton_inertia: bool = False) -> MassAPIValues | None:
    """Return the prim's ``MassAPI`` values, or ``None`` when the schema is not applied.

    Blocked attributes read as ``None``; schema fallbacks are passed through and
    treated as unspecified by the resolution.
    """
    from pxr import UsdPhysics

    if not prim or not prim.HasAPI(UsdPhysics.MassAPI):
        return None
    mass_api = UsdPhysics.MassAPI(prim)
    com = mass_api.GetCenterOfMassAttr().Get()
    diag = mass_api.GetDiagonalInertiaAttr().Get()
    axes = mass_api.GetPrincipalAxesAttr().Get()
    inertia = None
    if read_newton_inertia and usd.has_applied_api_schema(prim, "NewtonMassAPI"):
        inertia = usd.get_attribute(prim, "newton:inertia")
    return MassAPIValues(
        mass=mass_api.GetMassAttr().Get(),
        density=mass_api.GetDensityAttr().Get(),
        center_of_mass=None if com is None else tuple(com),
        diagonal_inertia=None if diag is None else tuple(diag),
        principal_axes=None if axes is None else (*axes.GetImaginary(), axes.GetReal()),
        inertia=None if inertia is None else tuple(inertia),
    )
