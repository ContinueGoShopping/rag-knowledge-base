"""Loopback launcher for start.ps1. Never stop a process we did not create."""
import argparse
from http.client import HTTPConnection, HTTPException
from importlib import metadata
import json
import multiprocessing as mp
import os
from pathlib import Path
import socket
import sys
import threading
import time

ROOT = Path(__file__).resolve().parents[1]
HOST = "127.0.0.1"


def check_dependencies():
    problems = []
    for name in ("requirements.txt", "requirements-ui.txt"):
        for line in (ROOT / name).read_text(encoding="utf8").splitlines():
            package, pin, version = line.strip().partition("==")
            if not pin:
                continue
            try:
                if metadata.version(package) != version:
                    problems.append(line)
            except metadata.PackageNotFoundError:
                problems.append(line)
    if problems:
        raise RuntimeError("Missing or incompatible dependencies: " + ", ".join(problems)
                           + ". Check requirements-ui.txt in the selected environment.")


def occupied(port):
    with socket.socket() as sock:
        sock.settimeout(.5)
        return sock.connect_ex((HOST, port)) == 0


def ready(port, instance=None):
    conn = HTTPConnection(HOST, port, timeout=1)
    try:
        conn.request("GET", "/health" if instance else "/_stcore/health")
        response = conn.getresponse()
        body = response.read(256)
        if response.status != 200:
            return False
        if instance:
            return response.getheader("X-RAG-Instance") == instance and json.loads(body) == {"status": "ok"}
        return body.strip() == b"ok"
    except (OSError, HTTPException, ValueError):
        return False
    finally:
        conn.close()


def same_ui(port, api):
    """Avoid attaching this backend to another Streamlit project on a shared machine."""
    import psutil
    try:
        for conn in psutil.net_connections("tcp4"):
            if conn.status != psutil.CONN_LISTEN or conn.laddr.port != port or not conn.pid:
                continue
            proc = psutil.Process(conn.pid)
            if Path(proc.cwd()).resolve() != ROOT:
                return False
            cmd = proc.cmdline()
            if any(Path(arg).name == "streamlit_app.py" for arg in cmd):
                return api == 8000 and "streamlit" in " ".join(cmd)
            parent = proc.parent()
            if not parent or Path(parent.cwd()).resolve() != ROOT:
                return False
            args = parent.cmdline()
            return ("app.launcher" in args and "--api-port" in args
                    and args[args.index("--api-port")+1] == str(api))
    except (psutil.Error, OSError, IndexError):
        return False
    return False


def backend(port, stop):
    import uvicorn
    server = uvicorn.Server(uvicorn.Config("main:app", host=HOST, port=port, access_log=False))

    def shutdown():
        stop.wait()
        server.should_exit = True

    threading.Thread(target=shutdown, daemon=True).start()
    server.run()


def frontend(port, api_port):
    os.environ["RAG_API_URL"] = f"http://{HOST}:{api_port}"
    from streamlit.web.cli import main
    sys.argv = ["streamlit", "run", "streamlit_app.py", "--server.address", HOST,
                "--server.port", str(port), "--server.headless", "true"]
    main()


def wait_ready(process, port, instance=None):
    deadline = time.monotonic() + 60
    while process.is_alive() and time.monotonic() < deadline:
        if ready(port, instance):
            return
        time.sleep(.3)
    raise RuntimeError(f"Service on port {port} failed its health check. Check startup errors.")


def run(api, ui, check):
    if api == ui:
        raise RuntimeError("FastAPI and Streamlit require different ports.")
    check_dependencies()
    from app.core.config import INSTANCE, api_key
    existing = occupied(api)
    if existing and not ready(api, INSTANCE):
        raise RuntimeError(f"Port {api} is busy or not this project's healthy API. Use -ApiPort.")
    reuse_ui = occupied(ui)
    if reuse_ui and not (ready(ui) and same_ui(ui, api)):
        raise RuntimeError(f"Port {ui} is occupied or belongs to another app. Use -UiPort.")
    if existing and reuse_ui:
        print(f"Both services already running. Open http://{HOST}:{ui}/")
        return
    ctx = mp.get_context("spawn")
    stop = ctx.Event()
    owned = []
    service = None
    try:
        if not existing:
            service = ctx.Process(target=backend, args=(api, stop))
            service.start()
            owned.append(service)
            wait_ready(service, api, INSTANCE)
        print(f"FastAPI {'reused' if existing else 'ready'} at http://{HOST}:{api}/docs", flush=True)
        if not api_key() or not os.getenv("ZHIPU_CHAT_MODEL", "").strip():
            print("No complete model configuration. Offline demo is available without credentials.", flush=True)
        if not reuse_ui:
            page = ctx.Process(target=frontend, args=(ui, api))
            page.start()
            owned.append(page)
            wait_ready(page, ui)
        print(f"Streamlit ready at http://{HOST}:{ui}/  Press Ctrl+C to stop services started here.", flush=True)
        if check:
            return
        while all(p.is_alive() for p in owned):
            time.sleep(.5)
        raise RuntimeError("A service exited. Check the terminal log.")
    except KeyboardInterrupt:
        pass
    finally:
        stop.set()
        for process in reversed(owned):
            process.join(15 if process is service else 1)
            if process.is_alive():
                process.terminate()
                process.join()
            process.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--api-port", type=int, required=True)
    parser.add_argument("--ui-port", type=int, required=True)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    try:
        run(args.api_port, args.ui_port, args.check)
    except (RuntimeError, OSError) as exc:
        sys.exit(str(exc))
