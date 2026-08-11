# Contributing

Use a focused branch and keep raw data out of Git. Public Python functions require
Python 3.11+ type hints and concise docstrings. Use `pathlib.Path`, named constants,
and explicit random seeds. Run `make verify` before opening a pull request.

Changes to scientific definitions, thresholds, atom selections, or replica
inclusion must update the relevant documentation and reference outputs. Do not
rewrite source data or checksums. Report patient or credential exposure
privately rather than in a public issue.
