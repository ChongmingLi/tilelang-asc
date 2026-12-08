#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
NPU (Ascend 950) 环境诊断脚本
在装有 NPU 的机器上运行:  python check_npu.py
"""
import os
import platform
import shutil
import subprocess
import sys
import traceback

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

OK = "[OK]"
WARN = "[WARN]"
FAIL = "[FAIL]"
INFO = "[INFO]"

def line(tag, msg):
    print(f"{tag} {msg}")

def run_cmd(cmd, timeout=20):
    try:
        r = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout)
        return r.returncode, (r.stdout or "") + (r.stderr or "")
    except Exception as e:
        return -1, str(e)

def main():
    print("=" * 70)
    print("NPU (Ascend 950) 环境诊断报告")
    print("=" * 70)

    # 1. 基础环境
    print("\n[1] 基础环境")
    line(INFO, f"操作系统      : {platform.platform()}")
    line(INFO, f"Python       : {sys.version.split()[0]} ({sys.executable})")
    line(INFO, f"是否为Linux   : {'是' if sys.platform.startswith('linux') else '否'} (NPU 通常要求 Linux)")

    # 2. Ascend 系统环境
    print("\n[2] Ascend 驱动 / 固件 (CANN) 环境")
    env_keys = ["ASCEND_HOME_PATH", "ASCEND_HOME", "ASCEND_TOOLKIT_HOME",
                "LD_LIBRARY_PATH", "PYTHONPATH", "PATH"]
    for k in env_keys:
        v = os.environ.get(k)
        line(INFO, f"{k} = {v if v else '(未设置)'}")

    # npu-smi 是否存在
    npu_smi = shutil.which("npu-smi")
    line(INFO, f"npu-smi 命令   : {npu_smi if npu_smi else '未找到 (未安装驱动或不在 PATH 中)'}")

    # 常见安装目录
    for p in ["/usr/local/Ascend", "/usr/local/Ascend/driver/version.info",
              "/usr/local/Ascend/ascend-toolkit/latest"]:
        line(INFO, f"存在 {p}: {os.path.exists(p)}")

    if npu_smi:
        rc, out = run_cmd("npu-smi info")
        if rc == 0:
            print("\n--- npu-smi info 输出 ---")
            print(out.strip())
            print("-------------------------")
        else:
            line(FAIL, f"npu-smi info 执行失败 rc={rc}: {out.strip()[:500]}")
    else:
        line(FAIL, "未找到 npu-smi，驱动未安装或未配置，NPU 肯定不可用")

    # 3. Python 包
    print("\n[3] Python 包检查")
    try:
        import torch
        line(OK, f"torch 已安装  : {torch.__version__}  (位于 {torch.__file__})")
        torch_ver = torch.__version__
    except Exception as e:
        line(FAIL, f"torch 未安装或导入失败: {e}")
        torch_ver = None

    try:
        import torch_npu
        line(OK, f"torch_npu 已安装: {torch_npu.__version__} (位于 {torch_npu.__file__})")
        npu_ver = torch_npu.__version__
    except Exception as e:
        line(FAIL, f"torch_npu 未安装或导入失败: {e}")
        npu_ver = None

    if torch_ver and npu_ver:
        # torch 与 torch_npu 版本匹配性检查(主版本号)
        tv = torch_ver.split("+")[0].split(".")[:2]
        nv = npu_ver.split("+")[0].split(".")[:2]
        line(INFO, f"torch {'.'.join(tv)} vs torch_npu {'.'.join(nv)}: "
                   f"{'版本匹配' if tv == nv else '版本不匹配! torch_npu 需与 torch 小版本一致'}")

    # 4. NPU 可用性
    print("\n[4] torch.npu 可用性")
    if torch_ver is None:
        line(FAIL, "无法继续: 请先安装 torch 与 torch_npu")
    else:
        try:
            line(INFO, f"torch.npu.is_available() = {torch.npu.is_available()}")
            line(INFO, f"torch.npu.device_count()  = {torch.npu.device_count()}")
        except Exception as e:
            line(FAIL, f"调用 torch.npu 报错: {type(e).__name__}: {e}")
            print("\n--- 堆栈 ---")
            traceback.print_exc()
            print("------------")

        try:
            if torch.npu.is_available():
                name = torch.npu.get_device_name(0)
                line(OK, f"NPU 设备名: {name}")
        except Exception:
            pass

    # 5. 结论与建议
    print("\n[5] 结论与建议")
    reasons = []
    if not torch_ver:
        reasons.append("torch 未安装 -> pip install torch (CPU版) 或按 CANN 版本安装配套 torch")
    if not npu_ver:
        reasons.append("torch_npu 未安装 -> 安装与 torch 版本匹配的 torch_npu (pip install torch-npu)")
    if not npu_smi:
        reasons.append("npu-smi 不存在 -> 检查 NPU 驱动/固件是否安装并已 source /usr/local/Ascend/ascend-toolkit/set_env.sh")
    if torch_ver and npu_ver:
        tv = torch_ver.split("+")[0].split(".")[:2]
        nv = npu_ver.split("+")[0].split(".")[:2]
        if tv != nv:
            reasons.append("torch 与 torch_npu 版本不匹配 -> 卸载后按 CANN 版本对照表重装匹配版本")
    if not reasons:
        line(OK, "环境看起来正常; 若 is_available() 仍为 False, 请检查:")
        line(INFO, "  1. 驱动是否正常: npu-smi info 是否列出 950 设备")
        line(INFO, "  2. 是否执行: source /usr/local/Ascend/ascend-toolkit/set_env.sh")
        line(INFO, "  3. 是否先 import torch_npu 再调用 torch.npu (新版 torch_npu 会自动注册)")
    else:
        for i, r in enumerate(reasons, 1):
            line(WARN, f"{i}. {r}")

    print("\n" + "=" * 70)
    print("诊断完成")

if __name__ == "__main__":
    main()
