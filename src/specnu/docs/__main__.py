"""python -m specnu.docs: show the documentation in the browser."""
import sys

from ..__main__ import main

sys.exit(main(["docs", *sys.argv[1:]]))
