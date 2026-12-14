Allow automatic `max_triangle_pairs` sizing in deterministic mesh contact reduction
to exceed 1,048,575 slots, up to the new limit of 16,777,215. Larger buffers use
more memory, can retain more contacts, and can select different winners when
nearby scores quantize to the same value. Set `max_triangle_pairs=1_048_575`
explicitly to retain the previous capped capacity for a scene that reached it.
