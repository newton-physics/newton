Speed up mesh-versus-texture-SDF contacts for large meshes (8192 or more collision edges) by walking their edge-tree query in parallel subtrees instead of one hit at a time; contacts are unchanged.
