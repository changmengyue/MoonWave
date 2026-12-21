"""把 Node 前端运行时测试挂进 pytest；没有 Node 的环境跳过，不影响后端测试。"""
import re
import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
NODE_TEST = ROOT / "tests" / "frontend_runtime.test.mjs"


def test_frontend_runtime():
    node = shutil.which("node")
    if not node:
        pytest.skip("本机没有 node，跳过前端运行时测试")
    version = subprocess.run([node, "--version"], capture_output=True, text=True, timeout=20).stdout.strip()
    major = int(re.match(r"v?(\d+)", version).group(1)) if re.match(r"v?(\d+)", version) else 0
    if major < 18:
        pytest.skip(f"node {version} 过旧，node:test 需要 Node 18+")
    proc = subprocess.run(
        [node, "--test", str(NODE_TEST)], cwd=str(ROOT),
        capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=90,
    )
    assert proc.returncode == 0, proc.stdout + "\n" + proc.stderr
