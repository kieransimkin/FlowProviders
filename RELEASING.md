# Releasing FlowProviders

The first version is `0.1.0` (distribution `FlowProviders`, import `flowproviders`).

1. Extract this repository archive into a new Git working tree. Confirm the intended
   project license before public distribution; no license grant was added during
   the extraction because the source snapshot did not specify one.
2. Run `python -m pip install '.[dev,encryption]'`, then `python -m pytest` and
   `python -m build`. Push the initial commit to the chosen GitHub repository.
3. On PyPI configure a pending Trusted Publisher for the exact GitHub owner and
   repository, workflow `release.yml`, environment `pypi`. Confirm ownership and
   availability of the project name (PyPI normalizes case). No token is needed.
4. Once CI passes, tag the commit `v0.1.0` and push the tag. Release CI checks the
   tag against the package metadata, builds and tests the wheel, publishes to PyPI,
   and attaches the same wheel and sdist to GitHub Releases with SHA-256 checksums.
5. Once the release is visible, verify `python -m pip install 'FlowProviders==0.1.0'`
   in a clean Python 3.12+ environment. Apply the Potbot consumer patch and run
   `uv lock`, `uv sync --locked --extra providers --extra security --dev`, and the
   provider regression tests before committing the patch and regenerated lock.

For subsequent releases, update the version and changelog before creating the
matching tag. Use the installed distribution for all integration testing.
