cmake_minimum_required(VERSION 3.8)
project(go2_dds_ros2_bridge_msgs)

find_package(ament_cmake REQUIRED)
find_package(rosidl_default_generators REQUIRED)
find_package(std_msgs REQUIRED)
find_package(builtin_interfaces REQUIRED)
find_package(sensor_msgs REQUIRED)
find_package(nav_msgs REQUIRED)
find_package(geometry_msgs REQUIRED)
find_package(diagnostic_msgs REQUIRED)

rosidl_generate_interfaces(${PROJECT_NAME}
  "msg/LearnedMotion.msg"
  "msg/CbfSolveTrace.msg"
  "msg/CbfSolveTraceBatch.msg"
  "msg/CbfFootprintTrace.msg"
  "msg/CbfFootprintTraceBatch.msg"
  "msg/CbfTimingTrace.msg"
  "msg/CbfTimingTraceBatch.msg"
  "msg/CbfScan.msg"
  "msg/CbfScan3D.msg"
  "msg/CbfRayScan.msg"
  "msg/CbfWorldScan.msg"
  "msg/CbfControlSnapshot.msg"
  "msg/CbfMemorySnapshot.msg"
  "msg/CbfMemoryTrace.msg"
  "msg/CbfMemoryTraceBatch.msg"
  "msg/CbfDynamicSnapshot.msg"
  "msg/TemporalLidarObservation.msg"
  "msg/MonitorDiagnostic.msg"
  "msg/MonitorStatus.msg"
  "srv/SetLocomotionMode.srv"
  DEPENDENCIES std_msgs builtin_interfaces sensor_msgs nav_msgs geometry_msgs diagnostic_msgs
)

ament_export_dependencies(rosidl_default_runtime)
ament_package()
