"""Command line: ``python -m specnu [file]`` starts the app, ``python -m specnu docs`` the
documentation."""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

from . import Session, __version__


def _port(text):
    if not (text.isascii() and text.isdigit() and len(text) <= 5 and int(text) <= 65535):
        raise argparse.ArgumentTypeError("the port must be a number between 0 and 65535")
    return int(text)


def _fail(message) -> int:
    # Windows consoles may not be able to show every character of a file name.
    text = " ".join(f"specnu: {message}".split())
    print(text.encode("ascii", "backslashreplace").decode(), file=sys.stderr)
    return 1


def _open(path: Path) -> Session:
    if path.suffix.lower() in (".json", ".svw", ".asn"):
        return Session.load(path)
    session = Session()
    session.load_data(path)
    return session


def _manage_cache(clear) -> int:
    from . import cache
    with cache.default() as c:
        n, s = c.clear() if clear else 0, c.stats()
    if not s["enabled"]:
        print("Saving calculations is turned off.")
        return 0
    if s["path"]:
        print(f"Folder: {Path(s['path']).parent}".encode("ascii", "backslashreplace").decode())
    if clear:
        print(f"Deleted {n} saved calculation{'s' * (n != 1)}.")
    print(f"In use: {s['entries'] or 0} saved, {s['file_bytes'] / 1e6:.1f} MB "
          f"of at most {s['limit'] / 1e6:.0f} MB.")
    return _fail(s["problem"]) if s["problem"] else 0


def _docs(argv) -> int:
    ap = argparse.ArgumentParser(prog="specnu docs",
                                 description="Show the specnu documentation in your browser.")
    ap.add_argument("--port", type=_port, default=0, metavar="N",
                    help="port to use (default: a free one)")
    ap.add_argument("--host", default="127.0.0.1", metavar="H",
                    help="address to listen on (default: 127.0.0.1, this computer only)")
    ap.add_argument("--no-browser", action="store_true", help="do not open a browser window")
    args = ap.parse_args(argv)
    from .docs import serve
    return serve(args.port, args.host, not args.no_browser)


def main(argv=None) -> int:
    argv = sys.argv[1:] if argv is None else list(argv)
    if argv[:1] == ["docs"] and not Path("docs").is_file():
        return _docs(argv[1:])
    ap = argparse.ArgumentParser(prog="specnu", description="Simulate, assign and fit "
                                 "rotationally resolved spectra in your browser.",
                                 epilog="python -m specnu docs shows the documentation.")
    ap.add_argument("file", nargs="?", type=Path,
                    help="a .json project or an old SpecView .svw file to open, or a data "
                    "file to load")
    ap.add_argument("--port", type=_port, default=0, metavar="N",
                    help="port to use (default: a free one)")
    ap.add_argument("--host", default="127.0.0.1", metavar="H",
                    help="address to listen on (default: 127.0.0.1, this computer only)")
    ap.add_argument("--no-browser", action="store_true", help="do not open a browser window")
    ap.add_argument("--no-cache", action="store_true",
                    help="do not read or save calculations on disk")
    ap.add_argument("--cache", action="store_true",
                    help="show where calculations are saved and how much space they use")
    ap.add_argument("--clear-cache", action="store_true", help="delete all saved calculations")
    ap.add_argument("--version", action="version", version=f"specnu {__version__}")
    args = ap.parse_args(argv)

    if args.no_cache:
        os.environ["SPECNU_CACHE"] = "0"
    if args.cache or args.clear_cache:
        return _manage_cache(args.clear_cache)

    session = None
    if args.file is not None:
        try:
            session = _open(args.file)
            for note in session.notes:
                print(f"Note: {note}".encode("ascii", "backslashreplace").decode())
        except OSError as e:
            return _fail(f"cannot open {args.file}: {e.strerror or e}")
        except (json.JSONDecodeError, UnicodeDecodeError, RecursionError):
            return _fail(f"cannot open {args.file}: the file is damaged or of the wrong type")
        except (ValueError, OverflowError) as e:
            known = args.file.name in str(e)        # the message already says which file
            return _fail(e if known else f"cannot open {args.file}: {e}")
        except KeyboardInterrupt:
            return 130

    from .core.blas import one_thread
    from .server import launch
    try:
        with one_thread():          # nothing else runs in this process
            launch(session, host=args.host, port=args.port, open_browser=not args.no_browser,
                   block=True)
    except OSError as e:
        return _fail(f"cannot listen on {args.host} port {args.port or '(any)'}: "
                     f"{e.strerror or e}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
