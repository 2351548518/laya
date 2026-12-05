"""Load supported file-backed secrets, then replace this process with the command; on Windows,
run the child and propagate its exit code instead."""
import os
from pathlib import Path
import subprocess
import sys

# A mounted secret file takes precedence over the direct environment value.
# 配置密钥文件后，文件内容优先于同名环境变量。
SECRET_NAMES = ("HF_TOKEN", "LAYA_API_KEY")


def main():
    for name in SECRET_NAMES:
        filename = os.environ.get(name + "_FILE")
        if not filename:
            continue
        try:
            # Some Windows editors prepend a UTF-8 BOM that strip() cannot remove.
            # 某些 Windows 编辑器会写入 UTF-8 BOM，strip() 不会移除它。
            value = Path(filename).read_text(encoding="utf-8-sig").strip()
        except (OSError, UnicodeError, ValueError):
            sys.exit(f"Cannot read {name}_FILE")
        if not value or "\0" in value:
            sys.exit(f"Invalid empty or NUL-containing secret in {name}_FILE")
        os.environ[name] = value
        os.environ.pop(name + "_FILE", None)
    if len(sys.argv) < 2:
        sys.exit("A container command is required")
    if os.name == "nt":
        # Use subprocess on Windows to preserve the boundaries of quoted arguments.
        # Windows 下用 subprocess 保留含空格等内容的参数边界。
        sys.exit(subprocess.run(sys.argv[1:]).returncode)
    # On Linux, the command replaces this process so it receives container signals.
    # Linux 下由实际命令替换入口进程，直接接收容器信号。
    os.execvp(sys.argv[1], sys.argv[1:])


if __name__ == "__main__":
    main()
