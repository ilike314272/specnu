import os
import pathlib
import sys

os.environ.setdefault("SPECNU_CACHE", "0")      # tests never touch the user's saved calculations
sys.path.insert(0, str(pathlib.Path(__file__).parents[1] / "src"))
