Speed up collision detection in large scenes:

  - Cut mesh-SDF contact cost in scenes with many mesh pairs, test SAP sweep bounds before pair filters, and skip excluded pairs and disabled shapes in the tree broad phase.
  - Add an experimental per-body `body_active` mask to `CollisionPipeline.collide` and `BroadPhaseExplicit.launch` that excludes inactive bodies from one collision pass.
  - Resample accepted texture-SDF mesh contact depths in float32 for finer motion resolution. Rebaseline exact depth comparisons for these contacts or use a tolerance appropriate to the mesh scale.
  - Fix overflow in mesh collision work totals that could reduce parallelism or skip mesh pairs in large scenes.
  - Fix parallel straight cylinders losing their exact side-contact normal in rotated scenes on CUDA, for example with a Y-up axis.
