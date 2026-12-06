# Release Engineering

CADENCE maintains a single synchronized `MAJOR.MINOR.PATCH` version across Python packaging, Chrome Manifest V3 packaging, and scholarly citation metadata:

- `pyproject.toml` (`[project].version`)
- `src/cadence/__init__.py` (`__version__`)
- `extension/app/manifest.json` (`version`)
- `extension/package.json` and `extension/package-lock.json` (`version`)
- `CITATION.cff` (`version`)
- `CHANGELOG.md` (`## [X.Y.Z]`)

## Verification Before Tagging

```bash
python3 tools/ci/check_versions.py --tag v1.0.0
python3 tools/ci/scan_secrets.py
npm --prefix extension run package
```

Pushing a signed `vX.Y.Z` tag triggers [`.github/workflows/release.yml`](../.github/workflows/release.yml), which builds the wheel, sdist, and deterministic `cadence-trace-recorder-X.Y.Z.zip` archive, computes `SHA256SUMS`, attests build provenance, and drafts a GitHub Release from `CHANGELOG.md`.
