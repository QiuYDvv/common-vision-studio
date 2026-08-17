# Maintainer release guide

This repository builds release artifacts automatically, but repository-owner
settings must be configured once after the first push.

## GitHub repository settings

1. Enable Issues and Discussions, and enable private vulnerability reporting in
   **Settings → Security → Private vulnerability reporting**.
2. Upload `docs/assets/social-preview.png` in **Settings → General → Social preview**.
3. Add these topics: `computer-vision`, `opencv`, `raspberry-pi`, `edge-ai`,
   `robotics`, `camera-calibration`, `yolo`, `gimbal`, `flask`, and `python`.
4. Protect `main`: require pull requests, require the CI checks, dismiss stale
   approvals, require conversation resolution, and block force pushes/deletion.
5. Confirm Dependabot alerts and security updates are enabled.

The non-security settings can be applied with GitHub CLI after authentication:

```bash
gh repo edit QiuYDvv/common-vision-studio \
  --enable-issues --enable-discussions \
  --add-topic computer-vision,opencv,raspberry-pi,edge-ai,robotics,camera-calibration,yolo,gimbal,flask,python
```

## PyPI Trusted Publishing

Create the `common-vision-studio` project (or a pending publisher) on PyPI and
authorize repository `QiuYDvv/common-vision-studio`, workflow
`.github/workflows/release.yml`, environment `pypi`. No API token is stored in
GitHub.

## Release v1.2.0

From a clean `main` checkout, verify the version and tests before creating the
tag. Pushing the tag builds and checks wheel, sdist, deterministic ZIP, and
SHA-256 artifacts; it then creates the GitHub Release and publishes only the
wheel and sdist to PyPI.

```bash
python -m pytest -q -m "not native and not hardware"
python -m build
python -m twine check dist/*
git tag -a v1.2.0 -m "Common Vision Studio v1.2.0"
git push origin main v1.2.0
```

Do not reuse a published version. If the workflow fails after publishing to
PyPI, diagnose and release a new patch version rather than replacing artifacts.
