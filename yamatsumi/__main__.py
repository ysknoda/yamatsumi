"""Allow ``python -m yamatsumi``."""
import sys

from .cli import main

sys.exit(main())
