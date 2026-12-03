"""Allow running via ``python -m nonchalant_affect``."""

import sys

from nonchalant_affect.apps.cli import main

if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
