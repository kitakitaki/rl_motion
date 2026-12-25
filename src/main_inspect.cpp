# include <iostream>
# include <numeric>
# include <algorithm>
# include <chrono>
# include <vector>
# include <mujoco/mujoco.h>
# include <cstdio>
# include "policy_runner.hpp"

const char* JointTypeName(int type) {
  switch (type) {
    case mjJNT_FREE:  return "FREE";
    case mjJNT_BALL:  return "BALL";
    case mjJNT_SLIDE: return "SLIDE";
    case mjJNT_HINGE: return "HINGE";
    default:          return "UNKNOWN";
  }
}

void PrintJointTable(const mjModel* m) {
  std::printf("nq=%ld, nv=%ld, nu=%ld, njnt=%ld, dt=%.4f s\n\n",
              m->nq, m->nv, m->nu, m->njnt, static_cast<double>(m->opt.timestep));

  std::printf("%-4s | %-18s | %-6s | %-8s | %-7s | %-7s | %s\n",
              "Jnt", "Name", "Type", "qpos_adr", "dof_adr", "Limited", "Range (rad)");
  std::printf("-----+--------------------+--------+----------+---------+---------+----------------\n");

  for (int j = 0; j < m->njnt; ++j) {
    const char* raw_name = mj_id2name(m, mjOBJ_JOINT, j);
    const char* name = raw_name ? raw_name : "(unnamed)"; // 浮动关节经mj_id2name可能返回nullptr，需检查
    std::printf("%-4d | %-18s | %-6s | %-8d | %-7d | %-7d | [%6.2f, %6.2f]\n",
                j,
                name,
                JointTypeName(m->jnt_type[j]),
                m->jnt_qposadr[j], // 关节在 qpos 中的起始索引
                m->jnt_dofadr[j],  // 关节在 qvel 中的起始索引
                static_cast<int>(m->jnt_limited[j]),
                static_cast<double>(m->jnt_range[2 * j]),
                static_cast<double>(m->jnt_range[2 * j + 1]));
  }
}

void BenchmarkPolicy(const std::string& onnx_path, int iters = 1000) {
  PolicyRunner runner;
  if (runner.Load(onnx_path, 45, 12) != rl_motion::ErrorCode::kOk) {
    std::cerr << "Benchmark failed to load: " << onnx_path << "\n";
    return;
  }

  Eigen::VectorXf obs = Eigen::VectorXf::Random(45);
  Eigen::VectorXf act(12);

  // 1. Warmup（不计时）
  for (int i = 0; i < 10; ++i) runner.Infer(obs, act);

  // 2. 连续跑 1000 次并记录单次耗时（微秒）
  std::vector<double> us;
  us.reserve(iters);
  for (int i = 0; i < iters; ++i) {
    auto t0 = std::chrono::steady_clock::now();
    runner.Infer(obs, act);
    auto t1 = std::chrono::steady_clock::now();
    us.push_back(std::chrono::duration<double, std::micro>(t1 - t0).count());
  }

  std::sort(us.begin(), us.end());
  double mean = std::accumulate(us.begin(), us.end(), 0.0) / us.size();
  double p50  = us[iters * 50 / 100];
  double p99  = us[iters * 99 / 100];
  double maxv = us.back();

  std::printf("\n[Policy Benchmark] %d iters: mean=%.2f us, p50=%.2f us, p99=%.2f us, max=%.2f us\n",
              iters, mean, p50, p99, maxv);
}

int main(int argc, char* argv[]) {
    BenchmarkPolicy("build/test_assets/dummy_policy.onnx");
    // char err[1000];
    // mjModel* m = mj_loadXML("mujoco_menagerie/unitree_go2/scene.xml", 
    //                         nullptr, err, sizeof(err));
    // if (!m) {
    //     fprintf(stderr, "Failed to load XML: %s\n", err);
    //     return 1;
    // }
    // mjData* d = mj_makeData(m);
    // if (!d) {
    //     fprintf(stderr, "Failed to make data\n");
    //     return 1;
    // }

    // PrintJointTable(m);

    // // 每步把 time / qpos / qvel 记录到 CSV，供 scripts/plot_mjdata.py 画图
    // const char* csv_path = (argc > 1) ? argv[1] : "build/sim_data.csv";
    // FILE* fp = std::fopen(csv_path, "w");
    // if (!fp) {
    //     std::fprintf(stderr, "Failed to open %s for writing\n", csv_path);
    //     mj_deleteData(d);
    //     mj_deleteModel(m);
    //     return 1;
    // }
    // std::fprintf(fp, "time");
    // for (int i = 0; i < m->nq; ++i) std::fprintf(fp, ",qpos_%d", i);
    // for (int i = 0; i < m->nv; ++i) std::fprintf(fp, ",qvel_%d", i);
    // std::fprintf(fp, "\n");

    // // simulation loop
    // int step = 0;
    // while (d->time < 10.0){
    //     // this 2-steps only works with the single-step integrators
    //     mj_step1(m, d);   // 1. 更新传感器、位姿、重力项
    //     // set d->ctrl or d->qfrc_applied or d->xfrc_applied
    //     mj_step2(m, d);   // 3. 接收 d->ctrl，更新0.002秒的积分
    //     step += 1;

    //     std::fprintf(fp, "%.8g", d->time);
    //     for (int i = 0; i < m->nq; ++i) std::fprintf(fp, ",%.8g", d->qpos[i]);
    //     for (int i = 0; i < m->nv; ++i) std::fprintf(fp, ",%.8g", d->qvel[i]);
    //     std::fprintf(fp, "\n");

    //     if(step % 50 == 0){
    //         std::cout << "time: " << d->time << std::endl
    //                   << "qpos: " << d->qpos[0] << ", " << d->qpos[1] << ", " << d->qpos[2] << std::endl
    //                   << "qvel: " << d->qvel[0] << ", " << d->qvel[1] << ", " << d->qvel[2] << std::endl;
    //     }
    // }
    // std::fclose(fp);
    // std::printf("saved csv: %s\n", csv_path);

    // // deallocate existing mjData
    // mj_deleteData(d);
    // // deallocate existing mjModel
    // mj_deleteModel(m);
    return 0;
}