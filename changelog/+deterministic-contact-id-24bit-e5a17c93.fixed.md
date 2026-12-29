Fix deterministic contact reduction rejecting contact buffers above 1,048,575
contacts, for example 1024 worlds at 2000 contacts each. The packed contact
index widens to up to 24 bits, raising the limit to 16,777,215 contacts, and
buffers within the old limit keep their packing.
