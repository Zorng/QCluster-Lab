"""Run the local live backend and frontend; stop only processes started here."""
from pathlib import Path
import os
import signal
import socket
import subprocess
import sys
import time
from urllib.error import URLError
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parent.parent

def available(port):
    with socket.socket() as sock:
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            sock.bind(('127.0.0.1', port))
            return True
        except OSError:
            return False

def wait_ready(process, url, timeout=60, companions=()):
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        if any(p.poll() is not None for p in (process, *companions)):
            raise RuntimeError(f'A service exited before becoming ready: {url}')
        try:
            with urlopen(url, timeout=1) as response:
                if response.status == 200:
                    return
        except (OSError, URLError):
            pass
        time.sleep(.2)
    raise RuntimeError(f'Service did not become ready: {url}')

def stop_all(processes):
    for process in processes:
        try:
            os.killpg(process.pid, signal.SIGTERM)
        except ProcessLookupError:
            pass
    for process in processes:
        try:
            process.wait(timeout=4)
        except subprocess.TimeoutExpired:
            try:
                os.killpg(process.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            process.wait()

def main():
    frontend = ROOT / 'app/frontend'
    if not (frontend / 'node_modules/.bin/vite').is_file():
        print('Frontend dependencies are missing. Run ./scripts/setup.sh first.', file=sys.stderr)
        return 1
    for port in (8000, 5173):
        if not available(port):
            print(f'Port {port} is already in use; stop that service and retry.', file=sys.stderr)
            return 1
    processes = []
    def interrupted(_signum, _frame):
        raise KeyboardInterrupt
    signal.signal(signal.SIGTERM, interrupted)
    try:
        api = subprocess.Popen([sys.executable, '-m', 'uvicorn', 'qcluster_api.app:create_app', '--factory',
                                '--app-dir', str(ROOT / 'app/backend'), '--host', '127.0.0.1', '--port', '8000'],
                               cwd=ROOT, start_new_session=True)
        processes.append(api)
        wait_ready(api, 'http://127.0.0.1:8000/api/v1/capabilities')
        env = os.environ.copy()
        env['QCLUSTER_API_PROXY'] = 'http://127.0.0.1:8000'
        env['VITE_API_BASE'] = '/api/v1'
        ui = subprocess.Popen(['npm', 'run', 'dev:live', '--', '--host', '127.0.0.1', '--port', '5173', '--strictPort'],
                              cwd=frontend, env=env, start_new_session=True)
        processes.append(ui)
        wait_ready(ui, 'http://127.0.0.1:5173/', companions=(api,))
        if api.poll() is not None:
            raise RuntimeError('Backend exited before the application was ready.')
        print('\nLive application: http://127.0.0.1:5173/ (Ctrl+C to stop)', flush=True)
        while True:
            for process in processes:
                if process.poll() is not None:
                    raise RuntimeError(f'A service exited unexpectedly (status {process.returncode}).')
            time.sleep(.25)
    except KeyboardInterrupt:
        print('\nStopping local services.', flush=True)
        return 0
    except (OSError, RuntimeError) as exc:
        print(str(exc), file=sys.stderr)
        return 1
    finally:
        stop_all(processes)

if __name__ == '__main__':
    sys.exit(main())
