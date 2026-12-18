"""Start the local app and open it after the server finishes loading."""
import threading
import time
import webbrowser

import uvicorn


def open_browser_when_ready(server):
    while not server.started and not server.should_exit:
        time.sleep(0.2)
    if server.started:
        webbrowser.open("http://127.0.0.1:8000/")


if __name__ == "__main__":
    server = uvicorn.Server(uvicorn.Config("api.main:app", host="127.0.0.1", port=8000, access_log=False))
    threading.Thread(target=open_browser_when_ready, args=(server,), daemon=True).start()
    server.run()
    if not server.started:
        raise SystemExit(1)
