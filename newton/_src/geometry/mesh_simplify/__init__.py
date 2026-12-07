# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Distance-bounded triangle mesh simplification by constrained edge collapse.

Implements Gaschler, Fischer, and Knoll, "The Bounding Mesh Algorithm" (TUM technical report,
2015), extended with validity checks so that clean meshes stay clean. Modules:

* :mod:`.predicates`: point-triangle distance and triangle intersection tests;
* :mod:`.placement`: quadric minimization under half-space constraints;
* :mod:`.heap`: min-heap of collapse candidates;
* :mod:`.grid`: hashed grid of the current triangles for intersection and proximity queries;
* :mod:`.preprocess`: welding, locked vertices, and quadrics (NumPy);
* :mod:`.collapse`: the collapse loop and the host driver.
"""

from .collapse import remesh_simplify

__all__ = ["remesh_simplify"]
