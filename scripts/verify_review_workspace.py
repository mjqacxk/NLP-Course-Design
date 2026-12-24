"""Run offline regression with temporary default storage and credential-free settings."""

import os
import socket
import sys
import tempfile
from ipaddress import ip_address
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def main():
    if any(arg.startswith("--run-live-") for arg in sys.argv[1:]):
        raise SystemExit("This entry point accepts offline tests only.")
    from backend import config
    from dotenv import dotenv_values

    settings_class = config.Settings
    blocked = []

    def local_address(host):
        if host == "localhost":
            return True
        try:
            return ip_address(host).is_loopback
        except ValueError:
            return False

    def guard(original):
        def connect(sock, address):
            if sock.family in (socket.AF_INET, socket.AF_INET6) and not local_address(address[0]):
                blocked.append("external connection")
                raise OSError("External network disabled during offline verification")
            return original(sock, address)

        return connect

    def fixture_values(path):
        if Path(path).resolve() == ROOT / ".env":
            return {k: v for k, v in dotenv_values(ROOT / ".env.example").items() if "KEY" not in k}
        return dotenv_values(path)

    with tempfile.TemporaryDirectory(prefix="nlp-review-tests-") as folder:
        def isolated_settings(*args, **kwargs):
            if not args and "root" not in kwargs and "data_dir" not in kwargs:
                kwargs["data_dir"] = Path(folder) / "default-data"
            return settings_class(*args, **kwargs)

        for name in ("LLM_API_KEY", "EMBEDDING_API_KEY", "EMBEDDING_BINDING_API_KEY"):
            os.environ.pop(name, None)
        os.environ.update(
            MODEL_CALLS_ENABLED="false",
            EMBEDDING_CALLS_ENABLED="false",
            KG_EMBEDDING_CALLS_ENABLED="false",
            COURSE_READER_PROVIDER="local",
        )
        with (
            patch.object(config, "dotenv_values", fixture_values),
            patch.object(config, "Settings", isolated_settings),
            patch.object(socket.socket, "connect", guard(socket.socket.connect)),
            patch.object(socket.socket, "connect_ex", guard(socket.socket.connect_ex)),
        ):
            import pytest

            code = pytest.main(sys.argv[1:])
        print(f"Offline guard: {len(blocked)} non-loopback connections blocked")
        return code or bool(blocked)


if __name__ == "__main__":
    raise SystemExit(main())
