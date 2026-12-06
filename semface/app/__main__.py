"""`python -m semface.app ...` is the same as `python -m semface.app.client ...`."""
import sys

from .client import main

sys.exit(main())
