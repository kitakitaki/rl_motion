#pragma once 

#include <memory>
#include <string>
#include <Eigen/Dense>
#include <onnxruntime_cxx_api.h>
#include <robot_types.hpp>

// 策略运行器，用于加载 ONNX 模型并进行推理
class PolicyRunner {
public: 
    /// @brief 加载 ONNX 模型并检查输入输出维度
    /// @param onnx_path 
    /// @param obs_dim 输入观测向量维度 
    /// @param act_dim 输出动作向量维度
    /// @return 是否成功
    rl_motion::ErrorCode Load(const std::string& onnx_path
                        , int obs_dim
                        , int act_dim);
    

    /// @brief 进行推理
    /// @param obs 观测向量（输入）
    /// @param action_out 控制动作向量（输出）
    /// @return 
    rl_motion::ErrorCode Infer(const Eigen::VectorXf& obs, Eigen::VectorXf& action_out);

private:
    Ort::Env env_{ORT_LOGGING_LEVEL_WARNING, "policy"};
    Ort::MemoryInfo memory_info_{Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault)};
    std::unique_ptr<Ort::Session> session_;

    std::string in_name_;
    std::string out_name_;
    int obs_dim_ = 0;
    int act_dim_ = 0;
};