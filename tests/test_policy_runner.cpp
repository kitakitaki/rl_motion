#include <cmath>
#include <fstream>
#include <iostream>
#include <limits>
#include <string>
#include <vector>

#include "policy_runner.hpp"

using rl_motion::ErrorCode;

// 极简断言宏：失败打印行号并直接退出返回 1（CTest 判定 FAIL）
#define EXPECT_EQ(actual, expected)                                             \
  do {                                                                          \
    if ((actual) != (expected)) {                                               \
      std::cerr << "[FAIL] line " << __LINE__ << ": expected "                  \
                << rl_motion::ErrorCodeName(expected) << ", got "               \
                << rl_motion::ErrorCodeName(actual) << "\n";                    \
      return 1;                                                                 \
    }                                                                           \
  } while (0)

// 读取纯文本参考向量（每行一个 float）
bool LoadVectorTxt(const std::string& path, Eigen::VectorXf& out) {
  std::ifstream fin(path);
  if (!fin) return false;
  std::vector<float> vals;
  float v = 0.0f;
  while (fin >> v) vals.push_back(v);
  out = Eigen::Map<Eigen::VectorXf>(vals.data(), static_cast<Eigen::Index>(vals.size()));
  return !vals.empty();
}

int main() {
  const std::string onnx_path = "build/test_assets/dummy_policy.onnx";
  const std::string obs_path  = "build/test_assets/ref_obs.txt";
  const std::string act_path  = "build/test_assets/ref_action.txt";

  PolicyRunner runner;
  Eigen::VectorXf action;

  // 1. 未 Load 直接 Infer -> kNotInitialized
  Eigen::VectorXf zeros = Eigen::VectorXf::Zero(45);
  EXPECT_EQ(runner.Infer(zeros, action), ErrorCode::kNotInitialized);

  // 2. 加载不存在的模型 -> kModelLoadFailed
  EXPECT_EQ(runner.Load("not_exist.onnx", 45, 12), ErrorCode::kModelLoadFailed);

  // 3. Load 维度填错 -> kShapeMismatch
  EXPECT_EQ(runner.Load(onnx_path, 44, 12), ErrorCode::kShapeMismatch);
  EXPECT_EQ(runner.Load(onnx_path, 45, 10), ErrorCode::kShapeMismatch);

  // 4. 正常加载
  EXPECT_EQ(runner.Load(onnx_path, 45, 12), ErrorCode::kOk);

  // 5. 运行时维度错 -> kInvalidInput
  Eigen::VectorXf bad_dim_obs = Eigen::VectorXf::Zero(44);
  EXPECT_EQ(runner.Infer(bad_dim_obs, action), ErrorCode::kInvalidInput);

  // 6. 输入含 NaN / Inf -> kInvalidInput
  Eigen::VectorXf nan_obs = Eigen::VectorXf::Zero(45);
  nan_obs[3] = std::numeric_limits<float>::quiet_NaN();
  EXPECT_EQ(runner.Infer(nan_obs, action), ErrorCode::kInvalidInput);

  Eigen::VectorXf inf_obs = Eigen::VectorXf::Zero(45);
  inf_obs[7] = std::numeric_limits<float>::infinity();
  EXPECT_EQ(runner.Infer(inf_obs, action), ErrorCode::kInvalidInput);

  // 7. 精度对齐：对比 PyTorch 参考输出，最大误差 < 1e-5
  Eigen::VectorXf ref_obs, ref_act;
  if (!LoadVectorTxt(obs_path, ref_obs) || !LoadVectorTxt(act_path, ref_act)) {
    std::cerr << "[FAIL] Cannot read reference txt files. Run export_dummy_onnx.py first.\n";
    return 1;
  }

  EXPECT_EQ(runner.Infer(ref_obs, action), ErrorCode::kOk);
  const float max_err = (action - ref_act).cwiseAbs().maxCoeff();
  std::cout << "[INFO] max abs error vs PyTorch = " << max_err << "\n";
  if (max_err >= 1e-5f) {
    std::cerr << "[FAIL] max error too large: " << max_err << "\n";
    return 1;
  }

  std::cout << "[PASS] All PolicyRunner tests passed!\n";
  return 0;
}