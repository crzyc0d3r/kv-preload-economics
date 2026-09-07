"""Allow ``python -m preload ...``."""
from .cli import main

raise SystemExit(main())
