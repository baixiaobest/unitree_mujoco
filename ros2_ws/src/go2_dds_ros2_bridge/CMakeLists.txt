cmake_minimum_required(VERSION 3.8)
project(go2_dds_ros2_bridge)

if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

find_package(ament_cmake REQUIRED)
find_package(ament_cmake_python REQUIRED)
find_package(go2_dds_ros2_bridge_msgs REQUIRED)

# C++ backends are optional so Python-only workspaces do not require the SDK.
option(GO2_BUILD_CPP_BRIDGES "Build native Unitree DDS bridges" ON)
if(GO2_BUILD_CPP_BRIDGES)
  list(APPEND CMAKE_PREFIX_PATH /opt/unitree_robotics/lib/cmake)
  find_package(unitree_sdk2 QUIET)
  if(unitree_sdk2_FOUND)
    find_package(rclcpp REQUIRED)
    find_package(sensor_msgs REQUIRED)
    find_package(geometry_msgs REQUIRED)
    find_package(nav_msgs REQUIRED)
    find_package(std_msgs REQUIRED)
    find_package(tf2_ros REQUIRED)
    find_package(yaml-cpp REQUIRED)
    set(CMAKE_CXX_STANDARD 17)
    set(CMAKE_CXX_STANDARD_REQUIRED ON)
    get_target_property(GO2_SDK_INCLUDE_DIRS unitree_sdk2 INTERFACE_INCLUDE_DIRECTORIES)
    add_executable(imu_bridge_cpp cpp/imu/src/imu_bridge.cpp)
    target_include_directories(imu_bridge_cpp BEFORE PRIVATE ${GO2_SDK_INCLUDE_DIRS} cpp/imu/include cpp/imu/src)
    target_link_libraries(imu_bridge_cpp unitree_sdk2 yaml-cpp)
    ament_target_dependencies(imu_bridge_cpp rclcpp sensor_msgs geometry_msgs nav_msgs go2_dds_ros2_bridge_msgs)
    target_compile_options(imu_bridge_cpp PRIVATE -Wall -Wextra)
    add_executable(clock_offset_bridge_cpp cpp/clock/src/clock_offset_bridge.cpp)
    target_include_directories(clock_offset_bridge_cpp BEFORE PRIVATE ${GO2_SDK_INCLUDE_DIRS} cpp/clock/include cpp/clock/src)
    target_link_libraries(clock_offset_bridge_cpp unitree_sdk2)
    ament_target_dependencies(clock_offset_bridge_cpp rclcpp sensor_msgs geometry_msgs std_msgs tf2_ros)
    target_compile_options(clock_offset_bridge_cpp PRIVATE -Wall -Wextra -ffp-contract=off)
    set(GO2_CYCLONEDDS_LIBRARY_DIR "" CACHE PATH "CycloneDDS runtime library directory")
    if(NOT GO2_CYCLONEDDS_LIBRARY_DIR)
      set(GO2_CYCLONEDDS_LIBRARY_DIR "$<TARGET_FILE_DIR:ddsc>")
    endif()
    set_target_properties(imu_bridge_cpp clock_offset_bridge_cpp PROPERTIES
      BUILD_RPATH "${GO2_CYCLONEDDS_LIBRARY_DIR}"
      INSTALL_RPATH "${GO2_CYCLONEDDS_LIBRARY_DIR};$<TARGET_FILE_DIR:ddsc>")
    install(TARGETS imu_bridge_cpp clock_offset_bridge_cpp DESTINATION lib/${PROJECT_NAME})
    if(BUILD_TESTING)
      find_package(ament_cmake_gtest REQUIRED)
      ament_add_gtest(test_cpp_imu_core cpp/imu/test/test_core.cpp)
      target_include_directories(test_cpp_imu_core PRIVATE cpp/imu/include)
      target_link_libraries(test_cpp_imu_core yaml-cpp)
      ament_add_gtest(test_cpp_clock_core cpp/clock/test/test_core.cpp)
      target_include_directories(test_cpp_clock_core PRIVATE cpp/clock/include)
    endif()
  else()
    message(WARNING "unitree_sdk2 not found: native IMU/clock backends will not be built")
  endif()
endif()

# Temporal lidar uses ROS messages/TF only, independent of the Unitree DDS SDK.
if(GO2_BUILD_CPP_BRIDGES)
  find_package(rclcpp REQUIRED)
  find_package(sensor_msgs REQUIRED)
  find_package(geometry_msgs REQUIRED)
  find_package(diagnostic_msgs REQUIRED)
  find_package(tf2_ros REQUIRED)
  find_package(Eigen3 REQUIRED)
  add_executable(temporal_lidar_cpp cpp/temporal_lidar/src/temporal_lidar.cpp)
  target_compile_features(temporal_lidar_cpp PRIVATE cxx_std_17)
  target_include_directories(temporal_lidar_cpp PRIVATE cpp/temporal_lidar/include)
  target_link_libraries(temporal_lidar_cpp Eigen3::Eigen)
  ament_target_dependencies(temporal_lidar_cpp rclcpp sensor_msgs geometry_msgs diagnostic_msgs tf2_ros go2_dds_ros2_bridge_msgs)
  target_compile_options(temporal_lidar_cpp PRIVATE -Wall -Wextra -ffp-contract=off)
  install(TARGETS temporal_lidar_cpp DESTINATION lib/${PROJECT_NAME})
  if(BUILD_TESTING)
    find_package(ament_cmake_gtest REQUIRED)
    ament_add_gtest(test_cpp_temporal_core cpp/temporal_lidar/test/test_core.cpp)
    target_include_directories(test_cpp_temporal_core PRIVATE cpp/temporal_lidar/include)
    target_link_libraries(test_cpp_temporal_core Eigen3::Eigen)
    target_compile_features(test_cpp_temporal_core PRIVATE cxx_std_17)
    ament_target_dependencies(test_cpp_temporal_core sensor_msgs)
  endif()
endif()

# Navigation policy is isolated from ROS symbols because Torch wheel ABIs vary.
if(GO2_BUILD_CPP_BRIDGES)
  if(NOT Python3_EXECUTABLE AND PYTHON_EXECUTABLE)
    set(Python3_EXECUTABLE "${PYTHON_EXECUTABLE}")
  endif()
  find_package(Python3 REQUIRED COMPONENTS Interpreter)
  execute_process(COMMAND "${Python3_EXECUTABLE}" -c "import torch; print(torch.__path__[0]); print(int(torch._C._GLIBCXX_USE_CXX11_ABI))" OUTPUT_VARIABLE NAV_TORCH_INFO OUTPUT_STRIP_TRAILING_WHITESPACE RESULT_VARIABLE NAV_TORCH_RESULT)
  if(NOT NAV_TORCH_RESULT EQUAL 0)
    message(FATAL_ERROR "C++ navigation requires PyTorch in ${Python3_EXECUTABLE}")
  endif()
  string(REPLACE "\n" ";" NAV_TORCH_INFO "${NAV_TORCH_INFO}")
  list(GET NAV_TORCH_INFO 0 NAV_TORCH_ROOT)
  list(GET NAV_TORCH_INFO 1 NAV_TORCH_ABI)
  add_library(go2_navigation_policy SHARED cpp/navigation/policy.cpp)
  target_include_directories(go2_navigation_policy PRIVATE "${NAV_TORCH_ROOT}/include" "${NAV_TORCH_ROOT}/include/torch/csrc/api/include")
  target_compile_definitions(go2_navigation_policy PRIVATE _GLIBCXX_USE_CXX11_ABI=${NAV_TORCH_ABI})
  target_compile_features(go2_navigation_policy PRIVATE cxx_std_17)
  target_link_libraries(go2_navigation_policy "${NAV_TORCH_ROOT}/lib/libtorch.so" "${NAV_TORCH_ROOT}/lib/libtorch_cpu.so" "${NAV_TORCH_ROOT}/lib/libc10.so")
  set_target_properties(go2_navigation_policy PROPERTIES BUILD_RPATH "${NAV_TORCH_ROOT}/lib" INSTALL_RPATH "${NAV_TORCH_ROOT}/lib")
  add_executable(navigation_cpp cpp/navigation/navigation.cpp)
  target_compile_features(navigation_cpp PRIVATE cxx_std_17)
  target_link_libraries(navigation_cpp ${CMAKE_DL_LIBS})
  ament_target_dependencies(navigation_cpp rclcpp sensor_msgs geometry_msgs std_msgs tf2_ros go2_dds_ros2_bridge_msgs)
  install(TARGETS navigation_cpp go2_navigation_policy DESTINATION lib/${PROJECT_NAME})
endif()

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
  if(GO2_BUILD_CPP_BRIDGES)
    ament_add_pytest_test(test_cpp_navigation_ros test/test_cpp_navigation_ros.py
      ENV ROS_DOMAIN_ID=191 GO2_NAVIGATION_CPP=$<TARGET_FILE:navigation_cpp> PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 TIMEOUT 90)
    ament_add_pytest_test(test_cpp_temporal_ros test/test_cpp_temporal_ros.py
      ENV ROS_DOMAIN_ID=189 PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 TIMEOUT 120)
  endif()
  ament_add_pytest_test(test_frame_correction_ros test/test_frame_correction_ros.py
    ENV ROS_DOMAIN_ID=190 PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 TIMEOUT 30)
  ament_add_pytest_test(test_temporal_runtime test/test_temporal_runtime.py
    ENV PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 TIMEOUT 30)
  ament_add_pytest_test(test_cpp_temporal_parity test/test_cpp_temporal_parity.py
    ENV PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 TIMEOUT 60)
  ament_add_pytest_test(test_cpp_clock_parity test/test_cpp_clock_parity.py
    ENV PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 TIMEOUT 60)
  ament_add_pytest_test(test_cpp_imu_parity test/test_cpp_imu_parity.py
    ENV PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 TIMEOUT 60)
  ament_add_pytest_test(test_shared_imu_supervisor test/test_shared_imu_supervisor.py)
  ament_add_pytest_test(test_cbf_world test/test_cbf_world.py)
  ament_add_pytest_test(test_cbf_trace_viewer test/test_cbf_trace_viewer.py)
  ament_add_pytest_test(test_learned_motion_integration test/test_learned_motion_integration.py)
  ament_add_pytest_test(test_cbf_map test/test_cbf_map.py)
  ament_add_pytest_test(test_cbf_world_ros test/test_cbf_world_ros.py
    ENV ROS_DOMAIN_ID=187 PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 TIMEOUT 60)
  ament_add_pytest_test(test_cbf_world_cpp_parity test/test_cbf_world_cpp_parity.py
    ENV PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 TIMEOUT 60)
  ament_add_pytest_test(test_cbf_world_cpp_ros test/test_cbf_world_cpp_ros.py
    ENV ROS_DOMAIN_ID=185 PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 TIMEOUT 90)
  ament_add_pytest_test(test_cbf_map_cpp_parity test/test_cbf_map_cpp_parity.py
    ENV PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 TIMEOUT 60)
  ament_add_pytest_test(test_cbf_map_cpp_ros test/test_cbf_map_cpp_ros.py
    ENV ROS_DOMAIN_ID=186 PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 TIMEOUT 90)
  ament_add_pytest_test(test_temporal_lidar_processing test/test_temporal_lidar_processing.py)
  ament_add_pytest_test(test_cbf_dynamic test/test_cbf_dynamic.py)
  ament_add_pytest_test(test_joint_state_bridge test/test_joint_state_bridge.py)
  ament_add_pytest_test(test_cbf_dynamic_ros test/test_cbf_dynamic_ros.py
    ENV ROS_DOMAIN_ID=188 PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 TIMEOUT 60)
endif()

ament_package()
