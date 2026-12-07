cmake_minimum_required(VERSION 3.8)
project(go2_dds_ros2_bridge)

find_package(ament_cmake REQUIRED)
find_package(ament_cmake_python REQUIRED)
find_package(go2_dds_ros2_bridge_msgs REQUIRED)

ament_python_install_package(${PROJECT_NAME})
install(PROGRAMS go2_dds_ros2_bridge/imu_bridge_supervisor.py
  DESTINATION lib/${PROJECT_NAME} RENAME imu_bridge_supervisor)
install(PROGRAMS scripts/analyze_fast_lio_bag.py
  DESTINATION lib/${PROJECT_NAME} RENAME analyze_fast_lio_bag)
install(PROGRAMS go2_dds_ros2_bridge/nodes/cbf_world_node.py DESTINATION lib/${PROJECT_NAME} RENAME cbf_world_state)
install(PROGRAMS go2_dds_ros2_bridge/nodes/cbf_map_obstacles_node.py DESTINATION lib/${PROJECT_NAME} RENAME cbf_map_obstacles)
install(PROGRAMS go2_dds_ros2_bridge/nodes/cbf_velocity_predictor_node.py DESTINATION lib/${PROJECT_NAME} RENAME cbf_velocity_predictor)

install(
  PROGRAMS
    go2_dds_ros2_bridge/nodes/clock_offset_bridge_node.py
  DESTINATION lib/${PROJECT_NAME}
  RENAME clock_offset_bridge
)

install(
  PROGRAMS
    go2_dds_ros2_bridge/nodes/odom_bridge_node.py
  DESTINATION lib/${PROJECT_NAME}
  RENAME odom_bridge
)

install(
  PROGRAMS
    go2_dds_ros2_bridge/nodes/imu_bridge_node.py
  DESTINATION lib/${PROJECT_NAME}
  RENAME imu_bridge
)

install(
  PROGRAMS
    go2_dds_ros2_bridge/nodes/fast_lio_frame_correction_node.py
  DESTINATION lib/${PROJECT_NAME}
  RENAME fast_lio_frame_correction
)

install(
  PROGRAMS
    go2_dds_ros2_bridge/tick_experiment_node.py
  DESTINATION lib/${PROJECT_NAME}
  RENAME tick_experiment_node
)

install(
  PROGRAMS
    go2_dds_ros2_bridge/nodes/cloud_experiment_node.py
  DESTINATION lib/${PROJECT_NAME}
  RENAME cloud_experiment_node
)

install(
  PROGRAMS
    go2_dds_ros2_bridge/nodes/imu_experiment_node.py
  DESTINATION lib/${PROJECT_NAME}
  RENAME imu_experiment_node
)

install(
  PROGRAMS
    go2_dds_ros2_bridge/nodes/time_sync_diagnostic_node.py
  DESTINATION lib/${PROJECT_NAME}
  RENAME time_sync_diagnostic
)

install(PROGRAMS go2_dds_ros2_bridge/nodes/fastlio_l2_input_node.py
  DESTINATION lib/${PROJECT_NAME} RENAME fastlio_l2_input)
install(PROGRAMS go2_dds_ros2_bridge/nodes/fastlio_l2_frames_node.py
  DESTINATION lib/${PROJECT_NAME} RENAME fastlio_l2_frames)

install(
  PROGRAMS
    go2_dds_ros2_bridge/nodes/occupancy_2d_node.py
  DESTINATION lib/${PROJECT_NAME}
  RENAME occupancy_2d
)

install(
  PROGRAMS
    go2_dds_ros2_bridge/nodes/occupancy_scan_node.py
  DESTINATION lib/${PROJECT_NAME}
  RENAME occupancy_scan
)

install(
  PROGRAMS
    go2_dds_ros2_bridge/nodes/temporal_lidar_node.py
  DESTINATION lib/${PROJECT_NAME}
  RENAME temporal_lidar
)

install(
  PROGRAMS
    go2_dds_ros2_bridge/nodes/navigation_node.py
  DESTINATION lib/${PROJECT_NAME}
  RENAME navigation
)

install(
  DIRECTORY
    launch
    config
    rviz
  DESTINATION share/${PROJECT_NAME}
)

if(BUILD_TESTING)
  find_package(ament_cmake_pytest REQUIRED)
  ament_add_pytest_test(test_cpp_clock_parity test/test_cpp_clock_parity.py
    ENV PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 TIMEOUT 60)
  ament_add_pytest_test(test_cpp_imu_parity test/test_cpp_imu_parity.py
    ENV PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 TIMEOUT 60)
  ament_add_pytest_test(test_shared_imu_supervisor test/test_shared_imu_supervisor.py)
  ament_add_pytest_test(test_cbf_world test/test_cbf_world.py)
  ament_add_pytest_test(test_learned_motion_integration test/test_learned_motion_integration.py)
  ament_add_pytest_test(test_cbf_map test/test_cbf_map.py)
  ament_add_pytest_test(test_cbf_world_ros test/test_cbf_world_ros.py
    ENV ROS_DOMAIN_ID=187 PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 TIMEOUT 60)
  ament_add_pytest_test(test_temporal_lidar_processing test/test_temporal_lidar_processing.py)
  ament_add_pytest_test(test_cbf_dynamic test/test_cbf_dynamic.py)
  ament_add_pytest_test(test_joint_state_bridge test/test_joint_state_bridge.py)
  ament_add_pytest_test(test_cbf_dynamic_ros test/test_cbf_dynamic_ros.py
    ENV ROS_DOMAIN_ID=188 PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 TIMEOUT 60)
endif()

ament_package()
