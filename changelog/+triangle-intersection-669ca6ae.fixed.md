Fix false cloth triangle intersections at small scales and near coplanarity. The query checks potential intersections in double precision, which can cost more on GPUs with limited FP64 throughput.
