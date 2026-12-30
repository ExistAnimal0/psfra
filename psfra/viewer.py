"""Live browser preview for PSFRA worlds.

Stdlib only (http.server + PIL), so it works with no window manager: a
running simulation is served to a browser as an MJPEG stream.

    from psfra.viewer import Viewer

    cam = Camera(width=640, height=480)

    def render(world):
        cam.follow(world.bodies[0].pos)
        return cam.render(world)

    viewer = Viewer(render)
    viewer.start()                 # prints the URL
    world.run(10.0, on_step=viewer.step)
    viewer.wait()                 # keep serving the final frame until Ctrl-C

`step` is exactly the `World.run(..., on_step=)` contract: it is handed the
world, renders it, and hands the newest image to the HTTP thread. Nothing in
the solver is touched.

Endpoints:
    /        HTML page with the live stream and a frame counter
    /stream  multipart/x-mixed-replace MJPEG stream
    /latest  one JPEG of the newest frame
    /info    JSON: frames, time, bodies
    /key     POST the keys held down in the browser; GET reads them back

A world that has a camera can poll `held()` from its step callback and turn
the view with it; see `psfra.cli._orbit_from_keys`.
"""
from __future__ import annotations

import io
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

_PAGE = """<!doctype html>
<html><head><title>PSFRA live preview</title>
<style>body{background:#111;color:#ddd;font:13px monospace;margin:0;padding:12px}
img{max-width:100%;display:block}</style></head>
<body>
<h3>PSFRA live preview</h3>
<img src="/stream" alt="live">
<div id="s">waiting for first frame</div>
<div id="k">keys: a/d yaw &middot; w/s pitch &middot; q/e zoom &middot; r reset</div>
<script>
const held=new Set();
const KEYS=['a','d','w','s','q','e','r'];
async function send(){
  try{await fetch('/key',{method:'POST',
    headers:{'Content-Type':'application/json'},
    body:JSON.stringify({keys:[...held]})});}catch(e){}
}
addEventListener('keydown',ev=>{
  const k=ev.key.toLowerCase();
  if(KEYS.includes(k)){held.add(k);send();ev.preventDefault();}
});
addEventListener('keyup',ev=>{
  const k=ev.key.toLowerCase();
  if(KEYS.includes(k)){held.delete(k);send();}
});
addEventListener('blur',()=>{held.clear();send();});
async function tick(){
  try{const d=await (await fetch('/info')).json();
  document.getElementById('s').textContent=
    `frame ${d.frames}  t=${d.time.toFixed(2)}s  bodies=${d.bodies}`;}
  catch(e){}
}
setInterval(tick,500);tick();
</script>
</body></html>
"""


def _encode(image, quality: int = 80) -> bytes:
    buf = io.BytesIO()
    image.save(buf, format="JPEG", quality=quality)
    return buf.getvalue()


class Viewer:
    """Serve the newest frame produced by `render(world)` to a browser.

    `render` is any callable returning a PIL image; wrap a Camera in it if
    you want the view to track a body.
    """

    def __init__(self, render, host: str = "127.0.0.1", port: int = 8000,
                 fps: float = 12.0, quality: int = 80):
        self.render = render
        self._host = host
        self._port = port
        self._interval = 1.0 / max(float(fps), 1.0)
        self._quality = int(quality)
        self._lock = threading.Lock()
        self._frame = None
        self._stop = threading.Event()
        self._server = None
        self._thread = None
        self.frames = 0
        self.time = 0.0
        self.bodies = 0
        self._keys = set()

    # ------------------------------------------------------------------ --
    def held(self) -> set[str]:
        """Keys the browser reports as pressed — for a camera to orbit."""
        with self._lock:
            return set(self._keys)

    # ------------------------------------------------------------------ --
    def step(self, world) -> None:
        """Hand a world to `render` and publish the image. Use as on_step."""
        image = self.render(world)
        with self._lock:
            self._frame = image
            self.frames += 1
            self.time = float(getattr(world, "time", self.time))
            self.bodies = len(getattr(world, "bodies", ()))

    def frame_bytes(self) -> bytes | None:
        with self._lock:
            if self._frame is None:
                return None
            return _encode(self._frame, self._quality)

    def info(self) -> dict:
        with self._lock:
            return {"frames": self.frames, "time": self.time,
                    "bodies": self.bodies}

    # ------------------------------------------------------------------ --
    def start(self) -> str:
        """Bind the server in a daemon thread and return the URL."""
        viewer = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):  # keep stdout clean
                pass

            def _send(self, body, ctype):
                self.send_response(200)
                self.send_header("Content-Type", ctype)
                self.send_header("Content-Length", str(len(body)))
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                self.wfile.write(body)

            def do_POST(self):
                if self.path == "/key":
                    try:
                        n = int(self.headers.get("Content-Length", 0))
                        keys = json.loads(self.rfile.read(n)).get("keys", [])
                    except (ValueError, json.JSONDecodeError):
                        keys = []
                    with viewer._lock:
                        viewer._keys = {str(k).lower() for k in keys}
                    self._send(b"ok", "text/plain")
                else:
                    self.send_error(404)

            def do_GET(self):
                if self.path == "/" or self.path == "":
                    self._send(_PAGE.encode(), "text/html; charset=utf-8")
                elif self.path == "/key":
                    self._send(json.dumps(sorted(viewer.held())).encode(),
                               "application/json")
                elif self.path == "/info":
                    self._send(json.dumps(viewer.info()).encode(),
                               "application/json")
                elif self.path == "/latest":
                    body = viewer.frame_bytes()
                    if body is None:
                        self.send_error(404, "no frame yet")
                        return
                    self._send(body, "image/jpeg")
                elif self.path == "/stream":
                    self.send_response(200)
                    self.send_header("Content-Type",
                                    "multipart/x-mixed-replace; boundary=frame")
                    self.end_headers()
                    last = None
                    try:
                        while not viewer._stop.is_set():
                            body = viewer.frame_bytes()
                            if body is not None and body != last:
                                self.wfile.write(b"--frame\r\n"
                                                 b"Content-Type: image/jpeg\r\n"
                                                 b"Content-Length: "
                                                 + str(len(body)).encode()
                                                 + b"\r\n\r\n" + body
                                                 + b"\r\n")
                                self.wfile.flush()
                                last = body
                            viewer._stop.wait(viewer._interval)
                    except (BrokenPipeError, ConnectionResetError):
                        pass
                else:
                    self.send_error(404)

        self._server = ThreadingHTTPServer((self._host, self._port), Handler)
        self._thread = threading.Thread(target=self._server.serve_forever,
                                       daemon=True)
        self._thread.start()
        url = self.url
        print(f"psfra viewer: {url}  (Ctrl-C to stop)")
        return url

    @property
    def url(self) -> str:
        host, port = self._server.server_address[:2] if self._server else (
            self._host, self._port)
        return f"http://{host}:{port}"

    def stop(self) -> None:
        """Close the server and join the thread."""
        if self._server is None:
            return
        self._stop.set()
        self._server.shutdown()
        self._server.server_close()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
        self._server = None
        self._thread = None

    def wait(self) -> None:
        """Block after the world finishes, so the last frame stays viewable."""
        try:
            while not self._stop.is_set():
                self._stop.wait(1.0)
        except KeyboardInterrupt:
            self.stop()

    def __enter__(self) -> "Viewer":
        self.start()
        return self

    def __exit__(self, *exc):
        self.stop()
