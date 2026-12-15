Improve collision stability and performance in dense scenes. Stabilize cylinder and capsule side contacts,
prevent sideways deflection at flat mesh seams, and preserve sticky friction anchors across small gaps
and far from the origin. Honor convex mesh surface velocities and fix CUDA graph capture of mesh SDF
contacts in `CollisionSubstepScheduler`. Speed up mesh and convex collision queries, mass and inertia
calculation, bounding box approximation, and model and viewer setup for scaled mesh instances.
No migration is required.
