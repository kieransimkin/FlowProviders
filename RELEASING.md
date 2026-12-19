# Releasing FlowProviders

The prepared version is `0.2.0` (distribution `FlowProviders`, import
`flowproviders`). Version preparation does not publish a package or tag.

1. Review the intended source commit, version, changelog and licence before
   publication. This change does not add a new licence grant.
2. Install `.[dev,encryption]`, run `python scripts/check_checkout.py`,
   `python scripts/generate_provider_coverage.py --check`, and `python -m pytest`.
   The original Linux AF_UNIX probe requires an environment that allows local
   socket creation; report a denied socket capability separately from regressions.
3. Run `python -m build` and `python -m twine check --strict dist/*`. In a clean
   Python 3.12+ environment install the built wheel and verify package-data loading,
   `python -m flowproviders providers` and all 109 access offers.
4. Require the existing CI matrix on Linux, Windows and macOS / Python 3.12–3.14
   to pass. Confirm the configured PyPI Trusted Publisher matches the repository,
   `release.yml` workflow and `pypi` environment.
5. After release authorization, tag the reviewed commit `v0.2.0` and push the tag.
   Release CI checks metadata, builds/tests, publishes to PyPI and attaches the
   wheel/sdist and SHA-256 checksums to GitHub Releases.
6. Verify the published version in a clean environment. Consumers such as Potbot
   and RasterMoves update their dependency/lock independently and test against the
   installed distribution. Existing text integrations remain compatible; new
   operation types use `UniversalProviderClient`.

Provider contract tests use mocked HTTP and in-memory WSGI. Live quota eligibility,
account balances and real generation are separate account-specific checks and
are not silently exercised by release tests.
