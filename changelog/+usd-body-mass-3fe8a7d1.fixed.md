Fix USD rigid-body mass properties that depended on which internal path resolved a body:

  - Collider `MassAPI` values are in the collider prim's frame, also for capsules, cylinders, and cones along X or Y, and a collider's authored center of mass includes its world scale.
  - A collider's authored inertia, including `newton:inertia`, is used whether its mass comes from `physics:mass` or `physics:density`.
  - When a body authors its mass but not its inertia, the mass rescales the collider aggregate, including the mass properties authored on its colliders.
  - When a body authors its center of mass but not its inertia, the collider inertia is expressed about that point, also when the body authors its mass.
  - A body density is ignored when the body authors its mass.
  - Colliders without a material use the builder's default density on stages with a non-unit `metersPerUnit`.
  - Invalid authored body inertia is treated as unspecified, so a body with an authored mass and no collider mass gets the small-sphere inertia.
