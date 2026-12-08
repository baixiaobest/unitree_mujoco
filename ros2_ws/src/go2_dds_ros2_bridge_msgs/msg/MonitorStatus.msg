# Low-rate aggregate of every telemetry topic the web monitor renders.
#
# go2_status_web/monitor_aggregator_cpp subscribes to the high-rate sources in
# C++ and republishes this message at ~10 Hz so the Python web adapter needs a
# single 10 Hz subscription instead of ten subscriptions at the publishers'
# native rates (that fan-in alone cost ~35% of a Jetson core).
#
# A zero stamp means "this key was never received"; the adapter must then leave
# the corresponding JSON key absent, which is what makes the UI show "Stale".
builtin_interfaces/Time stamp

builtin_interfaces/Time posture_stamp
uint8 posture

builtin_interfaces/Time mode_stamp
uint8 mode

builtin_interfaces/Time joints_stamp
sensor_msgs/JointState joints

builtin_interfaces/Time imu_stamp
sensor_msgs/Imu imu

builtin_interfaces/Time odom_stamp
nav_msgs/Odometry odom

builtin_interfaces/Time active_command_stamp
geometry_msgs/TwistStamped active_command

builtin_interfaces/Time navigation_command_stamp
geometry_msgs/TwistStamped navigation_command

builtin_interfaces/Time diagnostics_stamp
MonitorDiagnostic[] diagnostics

builtin_interfaces/Time cbf_status_stamp
MonitorDiagnostic[] cbf_status
