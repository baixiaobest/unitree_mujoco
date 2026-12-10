cmake_minimum_required(VERSION 3.16)
project(go2_cbf_control)

# Match the native bridge packages: an unset build type silently disables -O3,
# which matters for the 5 ms QP budget and the 100 Hz world-state tick.
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

find_package(ament_cmake REQUIRED)
find_package(rclcpp REQUIRED)
find_package(geometry_msgs REQUIRED)
find_package(sensor_msgs REQUIRED)
find_package(visualization_msgs REQUIRED)
find_package(diagnostic_msgs REQUIRED)
find_package(std_msgs REQUIRED)
find_package(std_srvs REQUIRED)
find_package(nav_msgs REQUIRED)
find_package(tf2_ros REQUIRED)
find_package(go2_dds_ros2_bridge_msgs REQUIRED)
find_package(Eigen3 REQUIRED)

include(FetchContent)
# Keep the native CBF solver independent of Conda and pin the version used by
# the deployment build. OSQP is fetched into the colcon build tree, not this
# source tree.
set(UNITTESTS OFF CACHE BOOL "" FORCE)
set(PRINTING OFF CACHE BOOL "" FORCE)
set(PROFILING ON CACHE BOOL "" FORCE)
set(CTRLC OFF CACHE BOOL "" FORCE)
set(ENABLE_MKL_PARDISO OFF CACHE BOOL "" FORCE)
FetchContent_Declare(osqp
  GIT_REPOSITORY https://github.com/osqp/osqp.git
  GIT_TAG 0dd00a578cf1c2691c5c379965d504c75bf6cfad
  GIT_SHALLOW TRUE
)
FetchContent_MakeAvailable(osqp)

add_executable(cbf_control src/cbf_control_node.cpp)
target_compile_features(cbf_control PRIVATE cxx_std_17)
target_include_directories(cbf_control PRIVATE include)
target_link_libraries(cbf_control osqpstatic Eigen3::Eigen)
ament_target_dependencies(cbf_control
  rclcpp geometry_msgs sensor_msgs visualization_msgs diagnostic_msgs std_msgs go2_dds_ros2_bridge_msgs)

add_executable(cbf_world_state_cpp src/cbf_world_node.cpp)
target_compile_features(cbf_world_state_cpp PRIVATE cxx_std_17)
target_include_directories(cbf_world_state_cpp PRIVATE include)
target_link_libraries(cbf_world_state_cpp Eigen3::Eigen)
ament_target_dependencies(cbf_world_state_cpp
  rclcpp geometry_msgs nav_msgs sensor_msgs std_msgs std_srvs tf2_ros go2_dds_ros2_bridge_msgs)
target_compile_options(cbf_world_state_cpp PRIVATE -Wall -Wextra -ffp-contract=off)

install(TARGETS cbf_control cbf_world_state_cpp DESTINATION lib/${PROJECT_NAME})

add_executable(cbf_map_obstacles_cpp src/cbf_map_node.cpp)
target_compile_features(cbf_map_obstacles_cpp PRIVATE cxx_std_17)
target_include_directories(cbf_map_obstacles_cpp PRIVATE include)
target_link_libraries(cbf_map_obstacles_cpp Eigen3::Eigen)
ament_target_dependencies(cbf_map_obstacles_cpp
  rclcpp geometry_msgs nav_msgs sensor_msgs visualization_msgs std_msgs tf2_ros)
target_compile_options(cbf_map_obstacles_cpp PRIVATE -Wall -Wextra -ffp-contract=off)
install(TARGETS cbf_map_obstacles_cpp DESTINATION lib/${PROJECT_NAME})
install(DIRECTORY config DESTINATION share/${PROJECT_NAME})
install(FILES README.md VALIDATION.md DESTINATION share/${PROJECT_NAME})

if(BUILD_TESTING)
  find_package(ament_cmake_gtest REQUIRED)
  ament_add_gtest(test_obstacle_memory test/test_obstacle_memory.cpp)
  if(TARGET test_obstacle_memory)
    target_compile_features(test_obstacle_memory PRIVATE cxx_std_17)
    target_include_directories(test_obstacle_memory PRIVATE include)
  endif()
  ament_add_gtest(test_world_qp test/test_world_qp.cpp)
  target_compile_features(test_world_qp PRIVATE cxx_std_17)
  target_include_directories(test_world_qp PRIVATE include)
  target_link_libraries(test_world_qp osqpstatic)
  ament_add_gtest(test_cbf_math test/test_cbf_math.cpp)
  if(TARGET test_cbf_math)
    target_compile_features(test_cbf_math PRIVATE cxx_std_17)
    target_include_directories(test_cbf_math PRIVATE include)
  endif()
  ament_add_gtest(test_footprint_qp test/test_footprint_qp.cpp)
  target_compile_features(test_footprint_qp PRIVATE cxx_std_17)
  target_include_directories(test_footprint_qp PRIVATE include)
  target_link_libraries(test_footprint_qp osqpstatic)
  ament_add_gtest(test_map_core test/test_map_core.cpp)
  if(TARGET test_map_core)
    target_compile_features(test_map_core PRIVATE cxx_std_17)
    target_include_directories(test_map_core PRIVATE include)
    target_link_libraries(test_map_core Eigen3::Eigen)
  endif()
  ament_add_gtest(test_world_core test/test_world_core.cpp)
  if(TARGET test_world_core)
    target_compile_features(test_world_core PRIVATE cxx_std_17)
    target_include_directories(test_world_core PRIVATE include)
    target_link_libraries(test_world_core Eigen3::Eigen)
  endif()
endif()

ament_package()
