Fix USD rigid-body mass properties that depended on which internal path resolved a body:

  - Collider `MassAPI` values are in the collider prim's frame, also for capsules, cylinders, and cones along X or Y, and a collider's authored center of mass includes its world scale.
  - A collider's authored inertia, including `newton:inertia`, is used whether its mass comes from `physics:mass` or `physics:density`.
  - When a body authors its mass but not its inertia, the mass rescales the collider aggregate, including the mass properties authored on its colliders.
  - When a body authors its center of mass but not its inertia, the collider inertia is expressed about that point, also when the body authors its mass.
  - An authored body mass sets the total. Body density still takes precedence over material density when distributing that mass, so the center of mass and inertia use the same weights.
  - Body principal moments and axes independently override the corresponding aggregate values. Collider principal axes rotate geometric inertia even without authored moments.
  - The importer converts the builder's default density to stage units using authored `metersPerUnit` and `kilogramsPerUnit`, leaving authored densities unchanged.
  - Tiny nonzero moments are preserved. Negative diagonal roundoff within `1e-9` of the largest absolute component is clamped to zero.
  - Invalid authored body inertia is treated as unspecified, so a body with an authored mass and no collider mass gets the small-sphere inertia.
