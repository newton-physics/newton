Fix USD rigid-body mass properties that depended on which internal path resolved a body:

  - Collider `MassAPI` values are in the collider prim's frame, also for capsules, cylinders, and cones along X or Y.
  - An authored body mass rescales the mass properties authored on its colliders.
  - A body density is ignored when the body authors its mass.
  - Colliders without a material use the builder's default density on stages with a non-unit `metersPerUnit`.
  - Invalid authored inertia with an authored mass uses the small-sphere inertia of an authored mass alone.
