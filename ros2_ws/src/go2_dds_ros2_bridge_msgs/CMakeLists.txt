cmake_minimum_required(VERSION 3.8)
project(go2_dds_ros2_bridge_msgs)

find_package(ament_cmake REQUIRED)
find_package(rosidl_default_generators REQUIRED)
find_package(std_msgs REQUIRED)
find_package(builtin_interfaces REQUIRED)

rosidl_generate_interfaces(${PROJECT_NAME}
  "msg/LearnedMotion.msg"
  "msg/CbfScan.msg"
  "msg/CbfScan3D.msg"
  "msg/CbfWorldScan.msg"
  "msg/CbfControlSnapshot.msg"
  "msg/CbfDynamicSnapshot.msg"
  "msg/TemporalLidarObservation.msg"
  "srv/SetLocomotionMode.srv"
  DEPENDENCIES std_msgs builtin_interfaces
)

ament_export_dependencies(rosidl_default_runtime)
ament_package()
