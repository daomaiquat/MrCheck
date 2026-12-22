"""Start the MrCheck API and Vite together: python -m scripts.dev."""

from __future__ import annotations

import argparse
import importlib.util
import os
from pathlib import Path
import shutil
import signal
import socket
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
FRONTEND = ROOT / "frontend"
PORTS = {"backend": 8000, "frontend": 5173}


def require_npm() -> str:
    npm = shutil.which("npm.cmd" if os.name == "nt" else "npm")
    if npm is None:
        raise RuntimeError("Node.js/npm is missing. Install Node.js, then reopen the terminal.")
    return npm


def install_dependencies(npm: str) -> None:
    print(f"Installing backend dependencies into {sys.executable}", flush=True)
    subprocess.run([sys.executable, "-m", "pip", "install", "-r", str(ROOT / "requirements.txt")],
                   cwd=ROOT, check=True)
    print("Installing frontend dependencies with npm ci", flush=True)
    subprocess.run([npm, "ci"], cwd=FRONTEND, check=True)


def check_environment(ports: dict[str, int]) -> None:
    if sys.version_info < (3, 12):
        raise RuntimeError("Use Python 3.12 or newer for this repository.")
    missing = [name for name in ("fastapi", "uvicorn", "pydantic", "multipart", "httpx")
               if importlib.util.find_spec(name) is None]
    if missing:
        raise RuntimeError(f"Missing Python packages: {', '.join(missing)}. Run with --install.")
    if not (FRONTEND / "node_modules/vite/bin/vite.js").is_file():
        raise RuntimeError("Frontend dependencies are missing. Run with --install, or run npm ci in frontend/.")
    for service, port in ports.items():
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
            try:
                probe.bind(("127.0.0.1", port))
            except OSError as error:
                raise RuntimeError(f"Port {port} ({service}) is unavailable. Stop the service using it and retry.") from error


def start_service(command: list[str], cwd: Path, env: dict[str, str]) -> subprocess.Popen:
    options = {"creationflags": subprocess.CREATE_NEW_PROCESS_GROUP} if os.name == "nt" else {"start_new_session": True}
    return subprocess.Popen(command, cwd=cwd, env=env, **options)


def stop_service(process: subprocess.Popen) -> None:
    if process.poll() is not None:
        # On POSIX a reloader's child can outlive its parent process.
        if os.name == "nt":
            return
    if os.name == "nt":
        subprocess.run(["taskkill", "/PID", str(process.pid), "/T", "/F"],
                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                       creationflags=subprocess.CREATE_NO_WINDOW, check=False)
    else:
        try:
            os.killpg(process.pid, signal.SIGTERM)
        except ProcessLookupError:
            return
    try:
        process.wait(timeout=5)
    except subprocess.TimeoutExpired:
        if os.name == "nt":
            process.kill()
        else:
            try:
                os.killpg(process.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
        process.wait(timeout=5)


def interrupt(_signum: int, _frame) -> None:
    raise KeyboardInterrupt


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--install", action="store_true", help="Install Python and frontend dependencies first")
    parser.add_argument("--check", action="store_true", help="Check dependencies and ports, then exit")
    parser.add_argument("--no-preload", action="store_true", help="Skip background Qwen warmup at API startup")
    parser.add_argument("--no-reload", action="store_true", help="Disable the backend development reloader")
    parser.add_argument("--backend-port", type=int, default=PORTS["backend"])
    parser.add_argument("--frontend-port", type=int, default=PORTS["frontend"])
    args = parser.parse_args()
    ports = {"backend": args.backend_port, "frontend": args.frontend_port}
    if any(not 1 <= port <= 65535 for port in ports.values()) or len(set(ports.values())) != 2:
        parser.error("Use two different ports between 1 and 65535.")
    services: list[tuple[str, subprocess.Popen]] = []
    try:
        npm = require_npm()
        if args.install:
            install_dependencies(npm)
        check_environment(ports)
        print(f"Python: {sys.executable}\nEnvironment and ports: OK", flush=True)
        if args.check:
            return 0
        env = {**os.environ, "PYTHONUTF8": "1", "PYTHONUNBUFFERED": "1"}
        env["MRCHECK_API_TARGET"] = f"http://127.0.0.1:{ports['backend']}"
        if args.no_preload:
            env["MRCHECK_EDIT_QWEN_PRELOAD"] = "0"
        backend = [sys.executable, "-X", "utf8", "-m", "scripts.run_api", "--host", "127.0.0.1", "--port", str(ports["backend"])]
        if not args.no_reload:
            backend.append("--reload")
        frontend = [npm, "run", "dev", "--", "--host", "127.0.0.1", "--port", str(ports["frontend"]), "--strictPort"]
        signal.signal(signal.SIGINT, interrupt)
        signal.signal(signal.SIGTERM, interrupt)
        if os.name == "nt":
            signal.signal(signal.SIGBREAK, interrupt)
        services.append(("backend", start_service(backend, ROOT, env)))
        services.append(("frontend", start_service(frontend, FRONTEND, env)))
        print(f"\nFrontend: http://127.0.0.1:{ports['frontend']}\nBackend:  http://127.0.0.1:{ports['backend']}"
              f"\nAPI docs: http://127.0.0.1:{ports['backend']}/docs\nPress Ctrl+C to stop both services.\n", flush=True)
        while True:
            for name, process in services:
                code = process.poll()
                if code is not None:
                    print(f"\n{name} exited (code {code}); stopping the other service.", flush=True)
                    return code or 1
            time.sleep(0.2)
    except KeyboardInterrupt:
        print("\nStopping MrCheck...", flush=True)
        return 0
    except (RuntimeError, OSError, subprocess.CalledProcessError) as error:
        print(f"MrCheck: {error}", file=sys.stderr)
        return 1
    finally:
        # Ignore repeated Ctrl+C while cleaning up only the processes we launched.
        if services:
            signal.signal(signal.SIGINT, signal.SIG_IGN)
            if os.name == "nt":
                signal.signal(signal.SIGBREAK, signal.SIG_IGN)
        for _, process in reversed(services):
            stop_service(process)


if __name__ == "__main__":
    raise SystemExit(main())
