import argparse
import hashlib
import os
import shutil
import subprocess
import sys
import tarfile
import tempfile
import urllib.request
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
RELEASE_FILE = REPO_ROOT / "scripts" / "futhark.release"
USER_AGENT = "jaide-toolchain-fetch/1.0"


class PinError(RuntimeError):
    pass


def load_release_pins(path: Path) -> dict:
    if not path.is_file():
        raise PinError(f"release pin file missing: {path}")
    pins = {}
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        if "=" not in line:
            raise PinError(f"malformed line in {path}: {line!r}")
        key, value = line.split("=", 1)
        pins[key.strip()] = value.strip()
    required = [
        "FUTHARK_VERSION",
        "FUTHARK_TAG",
        "FUTHARK_ARCHIVE",
        "FUTHARK_URL",
        "FUTHARK_SHA256",
    ]
    missing = [key for key in required if not pins.get(key)]
    if missing:
        raise PinError(f"release pin file {path} is missing keys: {missing}")
    sha = pins["FUTHARK_SHA256"].lower()
    if len(sha) != 64 or any(c not in "0123456789abcdef" for c in sha):
        raise PinError(f"FUTHARK_SHA256 in {path} is not a valid sha256 hex digest")
    pins["FUTHARK_SHA256"] = sha
    return pins


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        while True:
            block = handle.read(1 << 20)
            if not block:
                break
            digest.update(block)
    return digest.hexdigest()


def download(url: str, target: Path) -> None:
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(request, timeout=600) as response:
        total = response.headers.get("Content-Length")
        expected = int(total) if total is not None else None
        written = 0
        with open(target, "wb") as out:
            while True:
                chunk = response.read(1 << 20)
                if not chunk:
                    break
                out.write(chunk)
                written += len(chunk)
    if expected is not None and written != expected:
        target.unlink(missing_ok=True)
        raise PinError(f"download truncated: expected {expected} bytes, wrote {written}")
    if written == 0:
        target.unlink(missing_ok=True)
        raise PinError("download produced an empty archive")


def verify_archive(archive: Path, expected_sha: str) -> str:
    actual = sha256_file(archive)
    if actual != expected_sha:
        raise PinError(
            "futhark archive checksum mismatch\n"
            f"  expected: {expected_sha}\n"
            f"  actual:   {actual}\n"
            "refusing to install an unverified toolchain"
        )
    return actual


def verify_installed_binary(binary: Path, expected_version: str) -> str:
    try:
        proc = subprocess.run(
            [str(binary), "--version"],
            capture_output=True,
            text=True,
            timeout=60,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise PinError(f"cannot execute {binary} --version: {exc}") from exc
    if proc.returncode != 0:
        raise PinError(f"{binary} --version exited with code {proc.returncode}")
    first_line = (proc.stdout.splitlines() or [""])[0]
    parts = first_line.split()
    if len(parts) < 2 or parts[0] != "Futhark":
        raise PinError(f"unexpected version banner from {binary}: {first_line!r}")
    found = parts[1]
    if found != expected_version:
        raise PinError(
            f"installed futhark version mismatch: required {expected_version}, found {found}"
        )
    return found


def install_futhark(pins: dict, prefix: Path, force: bool) -> Path:
    version = pins["FUTHARK_VERSION"]
    install_root = prefix / f"futhark-{version}"
    binary = install_root / "bin" / ("futhark.exe" if os.name == "nt" else "futhark")
    stamp = install_root / ".sha256-verified"

    if install_root.is_dir() and stamp.is_file():
        if stamp.read_text(encoding="utf-8").strip() == pins["FUTHARK_SHA256"]:
            verify_installed_binary(binary, version)
            print(f"futhark {version} already installed and verified at {install_root}")
            return install_root
        if not force:
            raise PinError(
                f"existing install at {install_root} has a different checksum record; "
                "rerun with --force to reinstall"
            )
        shutil.rmtree(install_root)

    with tempfile.TemporaryDirectory(prefix="jaide-futhark-") as tmp_dir:
        tmp_path = Path(tmp_dir)
        archive = tmp_path / pins["FUTHARK_ARCHIVE"]
        print(f"downloading {pins['FUTHARK_URL']}")
        download(pins["FUTHARK_URL"], archive)
        verify_archive(archive, pins["FUTHARK_SHA256"])
        print(f"checksum verified: {pins['FUTHARK_SHA256']}")

        staging = tmp_path / "unpack"
        staging.mkdir()
        with tarfile.open(archive, "r:xz") as tar:
            tar.extractall(staging)
        members = [p for p in staging.iterdir()]
        if len(members) != 1 or not members[0].is_dir():
            raise PinError(f"unexpected archive layout for {pins['FUTHARK_ARCHIVE']}")
        extracted_root = members[0]

        if install_root.is_dir():
            shutil.rmtree(install_root)
        prefix.mkdir(parents=True, exist_ok=True)
        shutil.move(str(extracted_root), str(install_root))

    if not binary.is_file():
        raise PinError(f"futhark binary not found after install: {binary}")
    binary.chmod(0o755)
    verify_installed_binary(binary, version)
    stamp.write_text(pins["FUTHARK_SHA256"] + "\n", encoding="utf-8")
    print(f"futhark {version} installed at {install_root}")
    return install_root


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Download, checksum-verify, and install the pinned Futhark toolchain."
    )
    parser.add_argument(
        "--prefix",
        type=Path,
        default=REPO_ROOT / "tools",
        help="installation prefix (default: <repo>/tools)",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="reinstall even when a verified install already exists",
    )
    parser.add_argument(
        "--print-path",
        action="store_true",
        help="print the resolved futhark binary path on success",
    )
    args = parser.parse_args()

    pins = load_release_pins(RELEASE_FILE)
    try:
        install_root = install_futhark(pins, args.prefix, args.force)
    except PinError as exc:
        print(f"fetch_futhark: error: {exc}", file=sys.stderr)
        return 1

    binary = install_root / "bin" / ("futhark.exe" if os.name == "nt" else "futhark")
    if args.print_path:
        print(str(binary))
    print(f"pinned futhark ready: {binary}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
