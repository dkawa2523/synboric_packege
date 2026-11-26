"""Install the fixed offline renderer runtime in an existing Linux profile."""

import hashlib
import platform
import shutil
import subprocess
import tarfile
import tempfile
from pathlib import Path
from urllib.request import urlretrieve

VERSION = "24.18.0"
ARCHIVES = {
    "x86_64": ("x64", "55aa7153f9d88f28d765fcdad5ae6945b5c0f98a36881703817e4c450fa76742"),
    "aarch64": ("arm64", "58c9520501f6ae2b52d5b210444e24b9d0c029a58c5011b797bc1fe7105886f6"),
}


def main():
    arch, expected = ARCHIVES[platform.machine()]
    name = f"node-v{VERSION}-linux-{arch}"
    target = Path("/opt/node")
    if target.exists():
        current = subprocess.check_output([str(target / "bin/node"), "--version"], text=True).strip()
        if current != "v" + VERSION:
            raise ValueError("Existing Node does not match the fixed renderer runtime")
        return
    with tempfile.TemporaryDirectory(prefix="node-install-") as temporary:
        root = Path(temporary)
        archive = root / "node.tar.xz"
        urlretrieve(f"https://nodejs.org/dist/v{VERSION}/{name}.tar.xz", archive)
        if hashlib.sha256(archive.read_bytes()).hexdigest() != expected:
            raise ValueError("Fixed Node archive digest differs")
        with tarfile.open(archive, "r:xz") as bundle:
            bundle.extractall(root / "unpacked", filter="data")
        shutil.move(root / "unpacked" / name, target)
    print(f"Installed Node {VERSION}, {arch}; sha256={expected}")


if __name__ == "__main__":
    main()
