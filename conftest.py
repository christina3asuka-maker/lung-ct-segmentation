import shutil
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

# 为什么不用 pytest 内置的 tmp_path：
# 本机（受限令牌）上，用 mode=0o700 创建的目录会得到一个连创建者都无法写入的
# DACL，Python 的 tempfile/pytest 恰好都用 0o700。这里自己在项目内建目录，
# 用默认权限，跑完即清理。
WORK_ROOT = ROOT / "tests" / "_work"


@pytest.fixture()
def workdir(request) -> Path:
    """每个测试独立的临时目录（位于 tests/_work 下）。"""
    name = request.node.name.replace("[", "_").replace("]", "_").replace(":", "_")
    path = WORK_ROOT / name
    if path.exists():
        shutil.rmtree(path, ignore_errors=True)
    path.mkdir(parents=True, exist_ok=True)
    yield path
    shutil.rmtree(path, ignore_errors=True)
