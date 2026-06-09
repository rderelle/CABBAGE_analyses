"""Allow ``python -m benchmark.explainability`` as an alias for ``explain``."""

from .explain import main

if __name__ == "__main__":
    raise SystemExit(main())
