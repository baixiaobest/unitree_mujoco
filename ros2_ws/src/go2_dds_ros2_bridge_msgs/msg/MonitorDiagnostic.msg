# One aggregated diagnostic entry plus the moment the aggregator received it.
# The web monitor derives controller/robot freshness from this per-entry time,
# not from the age of the aggregate message, so a silent publisher ages out on
# its own while the others stay fresh.
diagnostic_msgs/DiagnosticStatus status
builtin_interfaces/Time received_at
