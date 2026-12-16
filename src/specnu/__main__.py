"""Command line: ``python -m specnu [file]``."""
from __future__ import annotations

import argparse
import json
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
    if path.suffix.lower() == ".json":
        return Session.load(path)
    session = Session()
    session.load_data(path)
    return session


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="specnu", description="Simulate, assign and fit "
                                 "rotationally resolved spectra in your browser.")
    ap.add_argument("file", nargs="?", type=Path,
                    help="a .json project to open, or a data file to load")
    ap.add_argument("--port", type=_port, default=0, metavar="N",
                    help="port to use (default: a free one)")
    ap.add_argument("--host", default="127.0.0.1", metavar="H",
                    help="address to listen on (default: 127.0.0.1, this computer only)")
    ap.add_argument("--no-browser", action="store_true", help="do not open a browser window")
    ap.add_argument("--version", action="version", version=f"specnu {__version__}")
    args = ap.parse_args(argv)

    session = None
    if args.file is not None:
        try:
            session = _open(args.file)
        except OSError as e:
            return _fail(f"cannot open {args.file}: {e.strerror or e}")
        except (json.JSONDecodeError, UnicodeDecodeError, RecursionError):
            return _fail(f"cannot open {args.file}: the file is damaged or of the wrong type")
        except (ValueError, OverflowError) as e:
            known = args.file.name in str(e)        # the message already says which file
            return _fail(e if known else f"cannot open {args.file}: {e}")
        except KeyboardInterrupt:
            return 130

    from .server import launch
    try:
        launch(session, host=args.host, port=args.port, open_browser=not args.no_browser,
               block=True)
    except OSError as e:
        return _fail(f"cannot listen on {args.host} port {args.port or '(any)'}: "
                     f"{e.strerror or e}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
