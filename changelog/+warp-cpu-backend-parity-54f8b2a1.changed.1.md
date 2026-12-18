Reject prebuilt texture SDF resources on a different device than the model
with a descriptive `ValueError` from `ModelBuilder.finalize()`. Build or load
the SDF on the model's device before finalizing.
