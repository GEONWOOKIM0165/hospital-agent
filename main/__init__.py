"""HospitalAgent main package.

This file is intentionally lightweight.

Why it exists:
- Some execution environments (notably pytest import modes) may not reliably treat the
  `main/` directory as an importable package when it lacks `__init__.py`.
- Adding it improves reproducibility for local deployment without changing runtime behavior.
"""
