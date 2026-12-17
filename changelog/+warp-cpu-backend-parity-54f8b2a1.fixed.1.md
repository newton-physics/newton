Reject body-pair reduction telemetry reads, clears, and host group refreshes
during CPU graph capture, preventing stale statistics and unintended clears
on replay. Call these operations outside graph capture.
