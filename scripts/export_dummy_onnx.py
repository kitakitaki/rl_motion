from pathlib import Path
import torch
import torch.nn as nn


class DummyPolicy(nn.Module):
    def __init__(self, obs_dim: int = 45, act_dim: int = 12):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(obs_dim, 128),
            nn.ELU(),
            nn.Linear(128, 64),
            nn.ELU(),
            nn.Linear(64, act_dim),
        )

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        return self.net(obs)


def main():
    # 随机种子
    torch.manual_seed(42)

    out_dir = Path("build/test_assets")
    out_dir.mkdir(parents=True, exist_ok=True)

    model = DummyPolicy(45, 12).eval()
    ref_obs = torch.randn(1, 45, dtype=torch.float32)

    with torch.no_grad():
        ref_act = model(ref_obs)

    # 1. 导出 ONNX 模型
    onnx_path = out_dir / "dummy_policy.onnx"
    torch.onnx.export(
        model,
        ref_obs,
        onnx_path,
        input_names=["obs"],
        output_names=["action"],
        dynamic_axes={"obs": {0: "batch"}, "action": {0: "batch"}},
        opset_version=17,
    )

    # 2. 保存参考输入输出（纯文本，C++ 用 ifstream 直接读）
    (out_dir / "ref_obs.txt").write_text(
        "\n".join(f"{v:.9g}" for v in ref_obs.squeeze(0).tolist()) + "\n"
    )
    (out_dir / "ref_action.txt").write_text(
        "\n".join(f"{v:.9g}" for v in ref_act.squeeze(0).tolist()) + "\n"
    )
    print(f"Exported to {out_dir}")


if __name__ == "__main__":
    main()