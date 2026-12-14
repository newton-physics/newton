# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

from functools import cache
from typing import Any

import warp as wp
import warp.fem as fem

from .implicit_mpm_solver_kernels import build_active_particle_mask


@cache
def _argument_type(inner_type):
    @wp.struct
    class Arg:
        inner: inner_type
        particle_ids: wp.array[int]

    return Arg


class ParticleIdQuadrature(fem.Quadrature):
    """Evaluate compact PIC slots while addressing state by original particle ID."""

    def __init__(self, pic: fem.PicQuadrature, particle_ids: wp.array[int], particle_count: int):
        super().__init__(pic.domain)
        self._pic = pic
        self._particle_ids = particle_ids
        self._particle_count = particle_count
        self.Arg = _argument_type(pic.Arg)
        self.point_count = self._point_count()
        self.point_coords = self._delegate_point(pic.point_coords, "coords")
        self.point_weight = self._delegate_point(pic.point_weight, "weight")
        self.point_index = self._point_index()
        self.point_evaluation_index = self._delegate_point(pic.point_evaluation_index, "evaluation_index")
        self.ElementIndexArg = pic.ElementIndexArg
        self.evaluation_point_element_index = pic.evaluation_point_element_index

    @property
    def name(self):
        return f"{type(self).__name__}_{self._pic.name}"

    def fill_arg(self, arg, device):
        self._pic.fill_arg(arg.inner, device)
        arg.particle_ids = self._particle_ids.to(device)

    def total_point_count(self):
        return self._particle_count

    def evaluation_point_count(self):
        return self._pic.evaluation_point_count()

    def has_unique_evaluation_indices(self):
        return self._pic.has_unique_evaluation_indices()

    def element_index_arg_value(self, device):
        return self._pic.element_index_arg_value(device)

    def _point_count(self):
        count = self._pic.point_count

        @fem.cache.dynamic_func(suffix=f"{self.name}_count")
        def point_count(
            elt_arg: Any, qp_arg: Any, domain_element_index: fem.ElementIndex, element_index: fem.ElementIndex
        ):
            return count(elt_arg, qp_arg.inner, domain_element_index, element_index)

        return point_count

    def _delegate_point(self, function, suffix):
        @fem.cache.dynamic_func(suffix=f"{self.name}_{suffix}")
        def delegate_point(
            elt_arg: Any,
            qp_arg: Any,
            domain_element_index: fem.ElementIndex,
            element_index: fem.ElementIndex,
            index: int,
        ):
            return function(elt_arg, qp_arg.inner, domain_element_index, element_index, index)

        return delegate_point

    def _point_index(self):
        index_of = self._pic.point_index

        @fem.cache.dynamic_func(suffix=f"{self.name}_particle_index")
        def point_index(
            elt_arg: Any,
            qp_arg: Any,
            domain_element_index: fem.ElementIndex,
            element_index: fem.ElementIndex,
            index: int,
        ):
            return qp_arg.particle_ids[index_of(elt_arg, qp_arg.inner, domain_element_index, element_index, index)]

        return point_index


@wp.kernel
def _count_particles(
    mask: wp.array[int],
    offsets: wp.array[int],
    capacity: int,
    count: wp.array[int],
    overflow: wp.array[int],
):
    last = mask.shape[0] - 1
    required = mask[last] + offsets[last]
    count[0] = required
    if required > capacity:
        overflow[0] = wp.max(overflow[0], required)


@wp.kernel
def _pack_particles(
    mask: wp.array[int],
    offsets: wp.array[int],
    count: wp.array[int],
    positions: wp.array[wp.vec3],
    flags: wp.array[int],
    volumes: wp.array[float],
    worlds: wp.array[int],
    slot_worlds: wp.array[int],
    slot_ids: wp.array[int],
    slot_positions: wp.array[wp.vec3],
    slot_flags: wp.array[int],
    slot_volumes: wp.array[float],
):
    particle = wp.tid()
    if count[0] > slot_ids.shape[0] or mask[particle] == 0:
        return
    slot = offsets[particle]
    if worlds:
        slot_worlds[slot] = worlds[particle]
    slot_ids[slot] = particle
    slot_positions[slot] = positions[particle]
    slot_flags[slot] = flags[particle]
    slot_volumes[slot] = volumes[particle]


@wp.kernel
def _scatter_cells(
    slot_ids: wp.array[int],
    slot_flags: wp.array[int],
    slot_cells: wp.array[int],
    particle_cells: wp.array[int],
):
    slot = wp.tid()
    if slot_flags[slot] != 0:
        particle_cells[slot_ids[slot]] = slot_cells[slot]


class ParticleWorkingSet:
    """Fixed-size slots for the active particles of a standard PIC grid."""

    def __init__(self, particle_count: int, capacity: int, separate_worlds: bool, device):
        self.mask = wp.empty(particle_count, dtype=int, device=device)
        self.offsets = wp.empty_like(self.mask)
        # Warp 1.19 allocates scan storage internally.
        self._scan_kwargs = {}
        if hasattr(wp.utils, "array_scan_temp_storage_size"):
            scan_bytes = wp.utils.array_scan_temp_storage_size(particle_count, self.mask.dtype, device)
            self._scan_kwargs["temp_storage"] = wp.empty(scan_bytes, dtype=wp.uint8, device=device)
        self.count = wp.zeros(1, dtype=int, device=device)
        self.overflow = wp.zeros(1, dtype=int, device=device)
        self.worlds = wp.zeros(capacity, dtype=int, device=device) if separate_worlds else None
        self.ids = wp.empty(capacity, dtype=int, device=device)
        self.positions = wp.zeros(capacity, dtype=wp.vec3, device=device)
        self.flags = wp.zeros(capacity, dtype=int, device=device)
        self.volumes = wp.zeros(capacity, dtype=float, device=device)
        self.particle_cells = wp.empty(particle_count, dtype=fem.ElementIndex, device=device)

    def update(self, positions, flags, volumes, worlds):
        wp.launch(build_active_particle_mask, self.mask.shape[0], inputs=[positions, flags, self.mask])
        wp.utils.array_scan(self.mask, self.offsets, inclusive=False, **self._scan_kwargs)
        self.flags.zero_()
        wp.launch(_count_particles, 1, inputs=[self.mask, self.offsets, self.ids.shape[0], self.count, self.overflow])
        wp.launch(
            _pack_particles,
            self.mask.shape[0],
            inputs=[self.mask, self.offsets, self.count, positions, flags, volumes, worlds],
            outputs=[self.worlds, self.ids, self.positions, self.flags, self.volumes],
        )

    def scatter_cells(self, slot_cells):
        self.particle_cells.fill_(fem.NULL_ELEMENT_INDEX)
        wp.launch(_scatter_cells, self.ids.shape[0], inputs=[self.ids, self.flags, slot_cells, self.particle_cells])
        return self.particle_cells.reshape((-1, 1))
