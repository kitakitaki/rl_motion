cmake_minimum_required(VERSION 3.16)
project(rl_motion LANGUAGES CXX)

# 生成 build/compile_commands.json，供 VS Code C/C++ IntelliSense 读取准确的 include 路径
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

# Eigen3：系统装在 /usr/include/eigen3，CMake 会自动在 /usr/share/eigen3/cmake 找到 config
find_package(Eigen3 3.3 REQUIRED NO_MODULE)
message(STATUS "Eigen3 ${Eigen3_VERSION} found at ${EIGEN3_INCLUDE_DIR}")

# MuJoCo：官方包自带 lib/cmake/mujoco，target 名为 mujoco::mujoco
set(MUJOCO_HOME "$ENV{HOME}/.mujoco/mujoco-4.2.0" CACHE PATH "MuJoCo 安装目录")
list(APPEND CMAKE_PREFIX_PATH "${MUJOCO_HOME}")
find_package(mujoco REQUIRED)
message(STATUS "MuJoCo ${mujoco_VERSION} found at ${MUJOCO_HOME}")

# ONNX Runtime：官方包自带 lib/cmake/onnxruntime，target 名为 onnxruntime::onnxruntime
# 注意：1.32.0 官方包的 config 期望 lib64/ 与 include/onnxruntime/，安装目录里已建好兼容软链接
set(ONNXRUNTIME_HOME "$ENV{HOME}/onnxruntime/onnxruntime-linux-x64-1.32.0" CACHE PATH "ONNX Runtime 安装目录")
list(APPEND CMAKE_PREFIX_PATH "${ONNXRUNTIME_HOME}")
find_package(onnxruntime REQUIRED)
message(STATUS "ONNX Runtime ${onnxruntime_VERSION} found at ${ONNXRUNTIME_HOME}")

add_executable(main_inspect src/main_inspect.cpp)
target_link_libraries(main_inspect PRIVATE mujoco::mujoco rl_motion)

target_include_directories(main_inspect PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)

add_library(rl_motion STATIC src/policy_runner.cpp)
target_include_directories(rl_motion PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_link_libraries(rl_motion PUBLIC Eigen3::Eigen mujoco::mujoco onnxruntime::onnxruntime)

# 测试
enable_testing()

add_executable(test_policy_runner tests/test_policy_runner.cpp)
target_link_libraries(test_policy_runner PRIVATE rl_motion)

add_test(
  NAME test_policy_runner
  COMMAND test_policy_runner
  WORKING_DIRECTORY ${CMAKE_SOURCE_DIR}
)