"""A small read-only web server for the documentation, standard library only.

Like the app's server it answers only requests that name the address it listens on, which stops
other web sites from reaching it through DNS rebinding.
"""
from __future__ import annotations

import ipaddress
import sys
import threading
import webbrowser
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from . import respond

HEADERS = {
    "Content-Security-Policy": "default-src 'none'; script-src 'self'; style-src 'self'; "
                               "img-src 'self'; connect-src 'self'; base-uri 'none'; "
                               "form-action 'none'; frame-ancestors 'none'",
    "X-Content-Type-Options": "nosniff",
    "Referrer-Policy": "no-referrer",
    "Cache-Control": "no-cache",
}


class Handler(BaseHTTPRequestHandler):
    server_version = "specnu-docs"

    def do_GET(self):
        hosts = self.headers.get_all("Host", [])
        if len(hosts) != 1 or hosts[0].strip().lower() not in self.server.names:
            return self._send(403, b"Wrong host name. Open the address shown in the terminal.",
                              "text/plain; charset=utf-8")
        found = respond(self.path)
        if found is None:
            return self._send(404, b"There is no such page.", "text/plain; charset=utf-8")
        self._send(200, *found)

    do_HEAD = do_GET

    def _send(self, status, body, kind):
        self.send_response(status, HTTPStatus(status).phrase)
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(len(body)))
        for k, v in HEADERS.items():
            self.send_header(k, v)
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(body)

    def log_message(self, *args):
        pass


class Server(ThreadingHTTPServer):
    daemon_threads = True

    def __init__(self, host="127.0.0.1", port=0):
        super().__init__((host, port), Handler)
        ip = ipaddress.ip_address(self.server_address[0].partition("%")[0])
        port = self.server_address[1]
        shown = f"[{ip}]" if ip.version == 6 else str(ip)
        self.names = {f"{shown}:{port}"} | ({f"localhost:{port}"} if ip.is_loopback else set())
        self.url = f"http://{shown}:{port}/"


def run(port=0, host="127.0.0.1", open_browser=True) -> int:
    try:
        server = Server(host, port)
    except OSError as e:
        print(f"specnu: cannot listen on {host}:{port}: {e.strerror or e}", file=sys.stderr)
        return 1
    print(f"specnu documentation at {server.url}\nPress Ctrl+C to stop.", flush=True)
    if open_browser:
        threading.Timer(0.3, webbrowser.open, (server.url,)).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
    return 0
