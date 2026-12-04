Fix mesh-vs-SDF contact generation walking every edge of a large mesh for each body touching it; edge sets with 8192 or more edges now visit only the edges near the other shape's SDF.
