Speed up CPU collision detection for scenes with at least 128 tetrahedral
convex hulls with the tighter bounds and separated-pair culling that CUDA
already used. Contacts are unchanged.
