"""Take the screenshots of the guide: ``python docs/make_pictures.py``. Add ``new`` to take only
those of the symmetric top, the hyperfine structure and the documentation site, ``ui`` for the
dialogs, ``main`` for the first pictures, ``views`` for the diagrams that replace the spectrum.

Runs the app and drives a headless Edge or Chrome through its debugging port, with the standard
library only. Everything shown is simulated data from examples/.
"""
import base64
import contextlib
import json
import os
import shutil
import socket
import struct
import subprocess
import sys
import tempfile
import time
import urllib.request
from pathlib import Path

os.environ["SPECNU_CACHE"] = "0"
ROOT = Path(__file__).parents[1]
OUT = ROOT / "src" / "specnu" / "docs" / "pictures"
sys.path.insert(0, str(ROOT / "src"))
import numpy as np  # noqa: E402
import specnu  # noqa: E402

BROWSERS = [r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
            r"C:\Program Files\Microsoft\Edge\Application\msedge.exe",
            r"C:\Program Files\Google\Chrome\Application\chrome.exe",
            "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
            "google-chrome", "chromium", "microsoft-edge"]


class Page:
    """One browser tab, controlled over its WebSocket."""

    def __init__(self, port):
        for _ in range(100):
            with contextlib.suppress(OSError, StopIteration):
                tabs = json.load(urllib.request.urlopen(f"http://127.0.0.1:{port}/json"))
                url = next(t["webSocketDebuggerUrl"] for t in tabs if t["type"] == "page")
                break
            time.sleep(0.1)
        path = url.split(str(port), 1)[1]
        self.sock = socket.create_connection(("127.0.0.1", port), timeout=30)
        key = base64.b64encode(os.urandom(16)).decode()
        self.sock.sendall(f"GET {path} HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nUpgrade: websocket\r\n"
                          f"Connection: Upgrade\r\nSec-WebSocket-Key: {key}\r\n"
                          "Sec-WebSocket-Version: 13\r\n\r\n".encode())
        self.file, self.id = self.sock.makefile("rb"), 0
        while self.file.readline().strip():
            pass

    def call(self, method, **params):
        self.id += 1
        data = json.dumps({"id": self.id, "method": method, "params": params}).encode()
        mask = os.urandom(4)
        size = (bytes([0x80 | len(data)]) if len(data) < 126 else
                struct.pack(">BH", 0xFE, len(data)) if len(data) < 65536 else
                struct.pack(">BQ", 0xFF, len(data)))
        self.sock.sendall(b"\x81" + size + mask
                          + bytes(b ^ mask[i % 4] for i, b in enumerate(data)))
        while True:
            text = b""
            while True:
                head = self.file.read(2)
                n = head[1]
                if n >= 126:
                    n = int.from_bytes(self.file.read(2 if n == 126 else 8), "big")
                text += self.file.read(n)
                if head[0] & 0x80:
                    break
            reply = json.loads(text) if head[0] & 15 in (0, 1) else {}
            if reply.get("id") == self.id:
                if "error" in reply:
                    raise RuntimeError(reply["error"])
                return reply["result"]

    def js(self, code):
        r = self.call("Runtime.evaluate", expression=code, awaitPromise=True, returnByValue=True)
        if "exceptionDetails" in r:
            raise RuntimeError(r["exceptionDetails"])
        return r["result"].get("value")

    def click(self, x, y):
        for kind in ("mouseMoved", "mousePressed", "mouseReleased"):
            self.call("Input.dispatchMouseEvent", type=kind, x=x, y=y, button="left", clickCount=1)
            time.sleep(0.05)
        time.sleep(0.5)

    def press(self, selector):
        self.click(*self.js(f"(r => [r.x + r.width / 2, r.y + r.height / 2])"
                            f"(document.querySelector({selector!r}).getBoundingClientRect())"))

    def range(self, lo, hi):
        for i, v in (("lo", lo), ("hi", hi)):
            self.js(f"(e => {{ e.focus(); e.value = '{v}'; e.dispatchEvent(new Event('input')); "
                    f"e.blur(); }})(document.getElementById('range-{i}'))")
        time.sleep(0.8)

    def plot_x(self, freq):
        """Page position of a frequency. The plot starts after a gutter found from its axis."""
        return self.js(
            f"""(() => {{ const c = document.querySelector('#plot canvas').getBoundingClientRect(),
            lo = +document.getElementById('range-lo').value, hi = +document.getElementById('range-hi').value,
            g = {GUTTER}; return c.x + g + ({freq} - lo) / (hi - lo) * (c.width - g - {RIGHT}); }})()""")

    def shot(self, name, selector=None):
        time.sleep(0.4)
        clip = {}
        if selector:
            x, y, w, h = self.js(f"(r => [r.x, r.y, r.width, r.height])"
                                 f"(document.querySelector({selector!r}).getBoundingClientRect())")
            clip = {"clip": {"x": x, "y": y, "width": w, "height": h, "scale": 1},
                    "captureBeyondViewport": True}
        png = self.call("Page.captureScreenshot", format="png", **clip)["data"]
        (OUT / f"{name}.png").write_bytes(base64.b64decode(png))
        print(name)


@contextlib.contextmanager
def browser(url, width=1440, height=860, dark=False):
    exe = next(b for b in BROWSERS if Path(b).exists() or shutil.which(b))
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    folder = tempfile.mkdtemp()
    p = subprocess.Popen([exe, "--headless=new", f"--remote-debugging-port={port}",
                          f"--user-data-dir={folder}", "--no-first-run", "--disable-extensions",
                          "--hide-scrollbars", "about:blank"], stderr=subprocess.DEVNULL)
    try:
        page = Page(port)
        page.call("Emulation.setDeviceMetricsOverride", width=width, height=height,
                  deviceScaleFactor=1.5, mobile=False)
        page.call("Emulation.setEmulatedMedia", features=[
            {"name": "prefers-color-scheme", "value": "dark" if dark else "light"}])
        page.call("Emulation.setFocusEmulationEnabled", enabled=True)
        page.call("Page.navigate", url=url)
        time.sleep(1.5)
        yield page
        with contextlib.suppress(Exception):
            page.call("Browser.close")
    finally:
        with contextlib.suppress(subprocess.TimeoutExpired):
            p.wait(5)
        p.kill()
        shutil.rmtree(folder, ignore_errors=True)


def assign_strongest(s, truth, n, snap=0.05):
    """Assign clear lines near their true positions, letting the app snap to the data."""
    t = specnu.Session(s.state["model"])
    t.update(truth)
    t.update({"params": {"cutoff": 0.0}})
    r, done = t.simulate(), 0
    for i in (-r.lines.intensity).argsort():
        line = t.line(int(i))
        near = abs(r.lines.freq - line["freq"]) < 0.12
        if r.lines.intensity[near].sum() > 1.05 * line["intensity"]:
            continue
        s.assign(line["lower"], line["upper"], line["freq"], snap=snap)
        done += 1
        if done == n:
            return


def main():
    sys.path.insert(0, str(ROOT / "examples"))
    from make_examples import EXAMPLES
    OUT.mkdir(exist_ok=True)

    s = specnu.Session()
    s.load_data(ROOT / "examples" / "asymmetric-top.dat")
    with specnu.launch(s, open_browser=False, block=False) as app, browser(app.url) as page:
        page.range(22480, 22530)
        page.shot("1-open")

        strong = [s.line(int(i)) for i in (-s.simulate().lines.intensity).argsort()[:8]]
        line = next(q for q in strong if 22505 < q["freq"] < 22512)
        page.range(round(line["freq"] - 1.2, 2), round(line["freq"] + 1.2, 2))
        box = page.js("(r => [r.y, r.height])(document.querySelector('#plot canvas')"
                      ".getBoundingClientRect())")
        page.click(page.plot_x(line["freq"]), box[0] + 0.8 * box[1])
        page.js("document.querySelector('#near:not([hidden]) button')?.click()")
        time.sleep(0.4)
        page.call("Input.dispatchMouseEvent", type="mouseMoved",
                  x=page.plot_x(line["freq"] - 0.04), y=box[0] + 0.3 * box[1])
        page.shot("2-assign")
        page.call("Input.dispatchKeyEvent", type="keyDown", key="Escape", code="Escape")

        assign_strongest(s, EXAMPLES["asymmetric-top.dat"][1], 20)
        s.update({"vary": {"excited": ["A", "B", "C"], "te": True}})
        page.call("Page.navigate", url="about:blank")
        page.call("Page.navigate", url=app.url)
        time.sleep(1.5)
        page.range(22500, 22520)
        page.shot("3-assignments")
        page.press("#tab-fit")
        page.press("#fit")
        time.sleep(0.8)
        page.shot("4-fit")
        page.js("[...document.querySelectorAll('#fit-result button')]"
                ".find(b => b.textContent === 'Accept').click()")
        time.sleep(0.8)
        page.shot("5-accepted")

    spectrum_fits(EXAMPLES["asymmetric-top.dat"][1])

    s = specnu.Session("spin-rotation")
    s.load_data(ROOT / "examples" / "spin-rotation.dat")
    s.update(EXAMPLES["spin-rotation.dat"][1])
    with specnu.launch(s, open_browser=False, block=False) as app, \
            browser(app.url, dark=True) as page:
        page.range(22502, 22516)
        page.shot("6-spin-rotation")

    s = specnu.Session("linear-doublet")
    s.update({"te": 15000.0, "params": {"temperature": 60, "jmax": 25, "mu_a": 0.0, "mu_b": 1.0,
                                        "doppler": 0.02, "lorentz": 0.01},
              "constants": {"ground": {"Lambda": 1, "B": 0.5, "Aso": 25.0, "p": 0.01},
                            "excited": {"Lambda": 0, "B": 0.53, "gamma": 0.02, "Aso": 0.0}}})
    with specnu.launch(s, open_browser=False, block=False) as app, browser(app.url) as page:
        page.shot("7-linear")

    s = specnu.Session("linear-singlet")
    s.update({"te": 15000.0, "params": {"temperature": 300, "jmax": 60, "mu_a": 1.0, "mu_b": 0.0,
                                        "doppler": 0.03, "lorentz": 0.02},
              "constants": {"ground": {"Lambda": 0, "B": 0.39}, "excited": {"Lambda": 0, "B": 0.382}},
              "band": {"name": "Cold band"}})
    s.add_band("Hot band")
    s.update({"te": 14760.0, "constants": {"ground": {"B": 0.394}},
              "band": {"energy": 240.0, "share": {"excited": "b1"}}})
    s._undo.clear()
    with specnu.launch(s, open_browser=False, block=False) as app, browser(app.url) as page:
        page.shot("11-bands")


def spectrum_fits(truth):
    """Profile fit, automatic assignment and the level table, starting from poor constants."""
    s = specnu.Session()
    s.load_data(ROOT / "examples" / "asymmetric-top.dat")
    s.update(truth)
    c = s.state["constants"]["excited"]
    s.update({"te": s.state["te"] - 0.7, "vary": {"excited": ["A", "B", "C"], "te": True},
              "constants": {"excited": {k: round(c[k] * f, 3) for k, f in
                                        (("A", 1.03), ("B", 0.98), ("C", 1.02))}}})
    accept = ("[...document.querySelectorAll('#fit-result button')]"
              ".find(b => b.textContent === 'Accept').click()")

    def run(page, method):
        page.js(f"(e => {{ e.value = '{method}'; e.dispatchEvent(new Event('change')); }})"
                "(document.getElementById('method'))")
        time.sleep(0.6)
        page.js("document.getElementById('fit').click()")
        time.sleep(0.4)
        for _ in range(600):
            if page.js("document.getElementById('job').hidden"):
                break
            time.sleep(0.2)
        time.sleep(0.4)

    with specnu.launch(s, open_browser=False, block=False) as app, browser(app.url, 1640, 900) as page:
        page.range(22490, 22520)
        page.press("#tab-fit")
        run(page, "profile")
        page.shot("8-profile-fit")
        page.js(accept)
        time.sleep(0.8)
        run(page, "assign")
        page.shot("9-automatic")
        page.js(accept)
        time.sleep(0.8)
        page.press("#tab-levels")
        page.js("(e => { e.value = 'Ka=1 E<60'; e.dispatchEvent(new Event('input')); e.blur(); })"
                "(document.getElementById('table-filter'))")
        page.js("document.getElementById('table-filter').focus()")
        page.js("document.getElementById('table-filter').blur()")
        time.sleep(0.6)
        page.shot("10-levels")


def new_models():
    """A perpendicular band of a symmetric top, hyperfine structure, and the documentation site."""
    OUT.mkdir(exist_ok=True)
    s = specnu.Session("symmetric-top")
    s.update({"te": 1500.0, "params": {"temperature": 15, "jmax": 30, "doppler": 0.02, "lorentz": 0.01},
              "constants": {"ground": {"B": 0.8518, "A": 5.182},
                            "excited": {"B": 0.848, "A": 5.15, "Azeta": 1.3}}})
    with specnu.launch(s, open_browser=False, block=False) as app, browser(app.url) as page:
        page.range(1470, 1530)
        page.shot("12-symmetric-top")

    s = specnu.Session("asymmetric-top-quadrupole")
    s.update({"units": "MHz", "mode": "rotational",
              "params": {"temperature": 5, "jmax": 16, "doppler": 0.02, "lorentz": 0.01, "mu_a": 1.0,
                         "mu_b": 0.0},
              "constants": {"ground": {"A": 9500.0, "B": 3700.0, "C": 2900.0, "chi_aa": -4.0,
                                       "chi_bb-cc": 1.5, "2I": 2}}})
    lines = s.simulate().lines
    pick = lines.freq[(lines.freq > 10000) & (lines.freq < 14000)]
    centre = float(pick[np.argmax(lines.intensity[(lines.freq > 10000) & (lines.freq < 14000)])])
    with specnu.launch(s, open_browser=False, block=False) as app, browser(app.url) as page:
        page.range(round(centre - 3, 1), round(centre + 3, 1))
        page.shot("13-hyperfine")
        base = app.url.split("#")[0].rstrip("/")
        page.call("Page.navigate", url=base + "/docs/models.html#asymmetric-top-quadrupole-hyperfine")
        time.sleep(1.5)
        page.shot("14-docs")


def ui_pictures():
    """The plot tabs with the right-click menu, the import dialog, the fit options and results, and
    the Ab initio dialog."""
    sys.path.insert(0, str(ROOT / "examples"))
    from make_examples import EXAMPLES
    OUT.mkdir(exist_ok=True)
    truth = EXAMPLES["asymmetric-top.dat"][1]
    s = specnu.Session()
    s.load_data(ROOT / "examples" / "asymmetric-top.dat")
    assign_strongest(s, truth, 25)
    s.update({"vary": {"excited": ["A", "B", "C"], "te": True}})
    s._undo.clear()
    with specnu.launch(s, open_browser=False, block=False) as app, browser(app.url) as page:
        page.range(22495, 22520)
        box = page.js("(r => [r.y, r.height])(document.querySelector('#plot canvas')"
                      ".getBoundingClientRect())")
        x, y = page.plot_x(22507.0), box[0] + 0.7 * box[1]
        for kind in ("mouseMoved", "mousePressed", "mouseReleased"):
            page.call("Input.dispatchMouseEvent", type=kind, x=x, y=y, button="right", clickCount=1)
        time.sleep(0.6)
        page.shot("15-plot-menu")
        page.call("Input.dispatchKeyEvent", type="keyDown", key="Escape", code="Escape")
        time.sleep(0.3)

        text = (ROOT / "examples" / "spin-rotation.dat").read_text()
        page.js(f"""(() => {{ const d = new DataTransfer();
            d.items.add(new File([{json.dumps(text)}], 'second-scan.dat', {{type: 'text/plain'}}));
            dispatchEvent(new DragEvent('drop', {{dataTransfer: d, bubbles: true, cancelable: true}})); }})()""")
        time.sleep(1.5)
        page.shot("16-import-dialog")
        page.js("[...document.querySelectorAll('dialog[open] button')].find(b => b.textContent === 'Cancel')"
                "?.click()")
        time.sleep(0.4)

        page.press("#tab-fit")
        page.js("document.getElementById('fit-options').open = true")
        time.sleep(0.4)
        page.js("document.getElementById('fit-options').scrollIntoView()")
        page.shot("17-fit-options")
        page.js("document.getElementById('fit-options').open = false")
        page.press("#fit")
        for _ in range(300):
            if page.js("!!document.querySelector('#fit-result table')"):
                break
            time.sleep(0.2)
        time.sleep(0.6)
        page.js("document.querySelectorAll('#fit-result details').forEach(d => d.open = true)")
        time.sleep(0.6)
        # The results sit in a panel that scrolls by itself: show that panel alone, full size.
        page.js("""(() => { const s = document.getElementById('side'), r = document.getElementById('fit-result');
            Object.assign(s.style, {position: 'fixed', inset: '0', zIndex: 50, overflow: 'auto',
                                    background: getComputedStyle(document.body).backgroundColor});
            s.scrollTop = r.getBoundingClientRect().top - s.getBoundingClientRect().top + s.scrollTop - 8;
            dispatchEvent(new Event('resize')); })()""")
        time.sleep(0.8)
        page.shot("18-fit-results")

    s = specnu.Session()
    with specnu.launch(s, open_browser=False, block=False) as app, browser(app.url, 1440, 1750) as page:
        page.press("#abinitio-open")
        time.sleep(0.6)
        page.press("#ab-example")
        page.js("document.getElementById('ab-optimize').checked = true;"
                "document.getElementById('ab-frequencies').checked = true;"
                "document.getElementById('ab-anharmonic').checked = true;"
                "document.getElementById('ab-optimize').dispatchEvent(new Event('change'));")
        time.sleep(0.5)
        page.press("#ab-run")
        for _ in range(900):
            if page.js("document.getElementById('ab-progress').hidden"):
                break
            time.sleep(0.2)
        time.sleep(0.8)
        page.shot("19-abinitio", "#abinitio")


def view_pictures():
    """The views above the plot: energy levels, Fortrat diagram, Loomis-Wood plot and difference."""
    sys.path.insert(0, str(ROOT / "examples"))
    from make_examples import EXAMPLES
    OUT.mkdir(exist_ok=True)
    s = specnu.Session()
    s.load_data(ROOT / "examples" / "asymmetric-top.dat")
    assign_strongest(s, EXAMPLES["asymmetric-top.dat"][1], 25)
    s.update({"vary": {"excited": ["A", "B", "C"], "te": True}})
    with specnu.launch(s, open_browser=False, block=False) as app, browser(app.url) as page:
        def view(name):
            page.js(f"document.querySelector('[name=view][value={name}]').click()")
            time.sleep(1.2)
        view("levels")
        page.shot("20-energy-levels")
        view("fortrat")
        page.shot("21-fortrat")
        view("loomis")
        page.shot("22-loomis-wood")
        view("spectrum")
        page.press("#tab-fit")
        page.press("#fit")
        time.sleep(2)
        page.js("[...document.querySelectorAll('#fit-result button')].find(b => b.textContent === 'Accept').click()")
        time.sleep(0.8)
        page.press("#tab-assignments")
        page.press("#difference")
        time.sleep(1.2)
        page.shot("23-difference")


GUTTER, RIGHT = 58, 12           # margins in web/plot.js

if __name__ == "__main__":
    if sys.argv[1:] == ["new"]:
        new_models()
    elif sys.argv[1:] == ["ui"]:
        ui_pictures()
    elif sys.argv[1:] == ["views"]:
        view_pictures()
    elif sys.argv[1:] == ["main"]:
        main()
    else:
        main()
        new_models()
