import os
import subprocess
import sys

EXPERIMENTS = [
    {"name": "ablation_baseline", "use_ca": False, "use_bi": False, "use_joint": False},
    {"name": "ablation_ca", "use_ca": True, "use_bi": False, "use_joint": False},
    {"name": "ablation_ca_bi", "use_ca": True, "use_bi": True, "use_joint": False},
    {"name": "ablation_full", "use_ca": True, "use_bi": True, "use_joint": True},
]


def main():
    for exp in EXPERIMENTS:
        print(f"\n{'=' * 60}")
        print(f"开始消融实验: {exp['name']}")
        print('=' * 60)

        env = os.environ.copy()
        env["ABLATION_CONFIG"] = str(exp)

        cmd = [sys.executable, "train_ablation.py",
               "--name", exp["name"],
               "--use_ca", str(exp["use_ca"]),
               "--use_bi", str(exp["use_bi"]),
               "--use_joint", str(exp["use_joint"])]

        result = subprocess.run(cmd, env=env)
        if result.returncode != 0:
            print(f"❌ 实验 {exp['name']} 失败！")
            break
        else:
            print(f"✅ 实验 {exp['name']} 完成")


if __name__ == "__main__":
    main()
