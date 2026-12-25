#include "policy_runner.hpp"
#include <filesystem>
#include <iostream>
#include <array>



rl_motion::ErrorCode PolicyRunner::Load(const std::string& onnx_path, 
                            int obs_dim, int act_dim){
    session_.reset(); // 先释放旧的 session
    obs_dim_ = obs_dim;
    act_dim_ = act_dim;

    // 1. Session initialization
    try{
        Ort::SessionOptions opts;
        opts.SetIntraOpNumThreads(1);
        session_ = std::make_unique<Ort::Session>(
            env_, std::filesystem::path(onnx_path).c_str(), opts); // 载入模型

        // 取输入输出名称
        Ort::AllocatorWithDefaultOptions alloc;
        in_name_ = session_->GetInputNameAllocated(0, alloc).get();
        out_name_ = session_->GetOutputNameAllocated(0, alloc).get();

        // 2. 维度校验
        auto in_shape = session_->GetInputTypeInfo(0).GetTensorTypeAndShapeInfo().GetShape();
        auto out_shape = session_->GetOutputTypeInfo(0).GetTensorTypeAndShapeInfo().GetShape();

        if (in_shape.size() != 2 || in_shape[1] != obs_dim_ ||
            out_shape.size() != 2 || out_shape[1] != act_dim_) {
            session_.reset();
            return rl_motion::ErrorCode::kShapeMismatch;
        }
        return rl_motion::ErrorCode::kOk;
    }
    catch (const Ort::Exception& e) {
        std::cerr << "ONNX Runtime load failed: " << e.what() << std::endl;
        session_.reset();
        return rl_motion::ErrorCode::kModelLoadFailed;
    }
}
rl_motion::ErrorCode PolicyRunner::Infer(const Eigen::VectorXf& obs, Eigen::VectorXf& action){
    // 校验：session初始化，输入维度匹配，输入向量有限
    if (!session_ ) {
        return rl_motion::ErrorCode::kNotInitialized;
    }
    if ( obs.size() != obs_dim_ || !obs.allFinite()) {
        return rl_motion::ErrorCode::kInvalidInput;
    }

    action.resize(act_dim_);

    // 输入输出张量
    std::array<int64_t, 2> input_shape{1, obs_dim_};
    std::array<int64_t, 2> output_shape{1, act_dim_};
    auto input_tensor = Ort::Value::CreateTensor<float>(
        memory_info_, const_cast<float*>(obs.data()), obs.size(), input_shape.data(), input_shape.size());
    auto output_tensor = Ort::Value::CreateTensor<float>(
        memory_info_, action.data(), action.size(), output_shape.data(), output_shape.size());

    // 推理
    const char* input_names[] = {in_name_.c_str()};
    const char* output_names[] = {out_name_.c_str()};
    try {
        session_->Run(Ort::RunOptions{nullptr}, 
            input_names, &input_tensor, 1, 
            output_names, &output_tensor, 1);
    } catch (const Ort::Exception& e) {
        return rl_motion::ErrorCode::kInferenceFailed;
    }
    if (!action.allFinite()) {
        action.setZero();
        return rl_motion::ErrorCode::kInvalidOutput;
    }
    return rl_motion::ErrorCode::kOk;
}