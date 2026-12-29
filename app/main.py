"""PhotoCull Windows Desktop Entrypoint (FastAPI + PyWebView).

Starts Uvicorn on a random localhost port in a daemon thread and opens a native
Windows WebView2 window. Closing the window cleanly terminates the process.
"""

from __future__ import annotations

import socket
import threading
import time
from pathlib import Path

import uvicorn
from fastapi import FastAPI
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from app.api.routes import router as api_router
from app.config import get_resource_root


def create_app() -> FastAPI:
    app = FastAPI(title="PhotoCull 工作照片智能筛选工具", version="0.3.0")
    app.include_router(api_router)

    web_dir = get_resource_root() / "app" / "web"
    if web_dir.exists():
        app.mount("/static", StaticFiles(directory=str(web_dir)), name="static")

        @app.get("/")
        def index() -> FileResponse:
            return FileResponse(str(web_dir / "index.html"))

    return app


def _find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


class DesktopJsApi:
    """JS-callable native Windows desktop helpers exposed to PyWebView."""

    def __init__(self) -> None:
        self._window = None

    def bind_window(self, window) -> None:
        self._window = window

    def select_folder(self) -> str:
        """Open native Windows folder selection dialog via PyWebView."""
        import webview

        if self._window is None:
            return ""
        dialog_type = None
        if hasattr(webview, "FileDialog") and hasattr(webview.FileDialog, "FOLDER"):
            dialog_type = webview.FileDialog.FOLDER
        else:
            dialog_type = getattr(webview, "FOLDER_DIALOG", None)
        result = self._window.create_file_dialog(dialog_type)
        if not result:
            return ""
        if isinstance(result, (list, tuple)):
            return str(result[0]) if result else ""
        return str(result)


def launch_desktop() -> None:
    import webview

    app = create_app()
    port = _find_free_port()
    url = f"http://127.0.0.1:{port}"

    config = uvicorn.Config(app, host="127.0.0.1", port=port, log_level="warning")
    server = uvicorn.Server(config)

    server_thread = threading.Thread(target=server.run, daemon=True)
    server_thread.start()

    # Wait briefly for local server readiness
    for _ in range(50):
        try:
            with socket.create_connection(("127.0.0.1", port), timeout=0.1):
                break
        except OSError:
            time.sleep(0.05)

    js_api = DesktopJsApi()
    window = webview.create_window(
        "PhotoCull — 工作照片智能筛选工具",
        url=url,
        js_api=js_api,
        width=1280,
        height=820,
        min_size=(980, 640),
    )
    js_api.bind_window(window)
    webview.start()
    server.should_exit = True
    server_thread.join(timeout=2.0)


if __name__ == "__main__":
    launch_desktop()
