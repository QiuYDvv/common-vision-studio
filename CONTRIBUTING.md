# Contributing

Thank you for helping improve Common Vision Studio. By participating, you agree to
the [Code of Conduct](CODE_OF_CONDUCT.md) and license your contribution under
Apache-2.0.

## Development setup

```bash
python -m venv .venv
# Linux/macOS: source .venv/bin/activate
# Windows: .venv\Scripts\activate
python -m pip install -e ".[dev]"
python -m pytest -q
python -m ruff check .
python -m bandit -q -c pyproject.toml -r .
```

Use `common-vision --demo` for UI work. Default tests and pull requests must not
access a network, physical camera, serial port, motor, gimbal, or laser.

## Pull requests

- Keep changes focused and preserve existing imports and HTTP routes in v1.x.
- Add tests for behavior changes and update both English and Chinese onboarding
  when commands or public interfaces change.
- Never include model weights, datasets, recordings, credentials, calibration
  files, generated reports, or files over 10 MiB.
- Mark hardware-only tests with `hardware`; provide a redacted acceptance report
  instead of running them in public CI.
- Explain safety effects for changes to control, expiry, E-stop, authentication,
  uploads, or path handling.

Use Conventional Commit-style summaries when practical, such as `feat:`, `fix:`,
`docs:`, `test:`, or `chore:`. Maintainers may squash a pull request when merging.
