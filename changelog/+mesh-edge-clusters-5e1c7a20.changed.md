Speed up mesh-versus-texture-SDF contacts for meshes below 8192 collision edges by culling 32-edge spatial clusters against the SDF bounds before the edge walk; contacts are unchanged.
