#pragma once

#include <Eigen/Dense>

namespace rl_motion {

// ---------------- 关节维度常量（Unitree Go2：4 腿 × 3 关节 = 12） ----------------
inline constexpr int kNumLegs = 4;
inline constexpr int kJointsPerLeg = 3;
inline constexpr int kNumJoints = kNumLegs * kJointsPerLeg;  // 12
inline constexpr int kNumActions = kNumJoints;

// 每条腿内的关节顺序
inline constexpr int kJointHip = 0;    ///< 髋外展（abduction）
inline constexpr int kJointThigh = 1;  ///< 大腿（hip）
inline constexpr int kJointCalf = 2;   ///< 小腿（knee）

/// 四条腿的编号
enum class Leg : int {
  kFL = 0,
  kFR = 1,
  kRL = 2,
  kRR = 3,
};

/// 腿编号 + 腿内关节序号 -> 全局关节下标 [0, 12)
inline constexpr int JointIndex(Leg leg, int joint_within_leg) {
  return static_cast<int>(leg) * kJointsPerLeg + joint_within_leg;
}

// ---------------- 常用向量类型 ----------------
using BasePos = Eigen::Vector3f;                            ///< 基座位置
using BaseVel = Eigen::Vector3f;                            ///< 基座线速度 / 角速度
using BaseQuat = Eigen::Quaternionf;                        ///< 基座姿态四元数
using JointPos = Eigen::Matrix<float, kNumJoints, 1>;       ///< 12 维关节角度
using JointVel = Eigen::Matrix<float, kNumJoints, 1>;       ///< 12 维关节角速度
using Action = Eigen::Matrix<float, kNumJoints, 1>;         ///< 策略输出的 12 维动作

/// 机器人状态：由仿真 mjData / 传感器填入，作为策略输入
struct RobotState {
  double time = 0.0;                              ///< 仿真时间 (s)
  BasePos base_pos = BasePos::Zero();             ///< 基座位置，世界系 (m)
  BaseQuat base_quat = BaseQuat::Identity();      ///< 基座姿态四元数 (w, x, y, z)
  BaseVel base_lin_vel = BaseVel::Zero();         ///< 基座线速度 (m/s)
  BaseVel base_ang_vel = BaseVel::Zero();         ///< 基座角速度 (rad/s)
  JointPos joint_pos = JointPos::Zero();          ///< 12 个关节角度 (rad)
  JointVel joint_vel = JointVel::Zero();          ///< 12 个关节角速度 (rad/s)
};

// ---------------- 错误码 ----------------
enum class ErrorCode : int {
  kOk = 0,             ///< 成功
  kModelLoadFailed,    ///< 模型 / ONNX 文件加载失败
  kShapeMismatch,      ///< 模型输入输出维度与期望不符
  kInvalidInput,       ///< 输入维度不对、为空或含 NaN / Inf
  kInferenceFailed,    ///< ONNX Runtime 推理异常
  kInvalidOutput,      ///< 输出含非有限值
  kNotInitialized,      ///< 未初始化
};

/// 错误码转可读名称（调试 / 日志用）
inline const char* ErrorCodeName(ErrorCode code) {
  switch (code) {
    case ErrorCode::kOk:              return "OK";
    case ErrorCode::kModelLoadFailed: return "ModelLoadFailed";
    case ErrorCode::kShapeMismatch:   return "ShapeMismatch";
    case ErrorCode::kInvalidInput:    return "InvalidInput";
    case ErrorCode::kInferenceFailed: return "InferenceFailed";
    case ErrorCode::kInvalidOutput:   return "InvalidOutput";
    case ErrorCode::kNotInitialized:  return "NotInitialized";
  }
  return "Unknown";
}

}  // namespace rl_motion
