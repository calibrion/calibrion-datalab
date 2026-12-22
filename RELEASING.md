# Releasing

Versions follow [Semantic Versioning](https://semver.org): `MAJOR.MINOR.PATCH`.
Patch for bug fixes, minor for new checks, fixes, selectors, or generators, major
for breaking changes. While the API is settling (before 1.0), minor bumps may break
things too. Pre-release and dev suffixes follow [PEP 440](https://peps.python.org/pep-0440/)
(`0.3.0a1`, `0.3.0rc1`, `0.3.0.dev0`). The bump command is
[`uv version`](https://docs.astral.sh/uv/guides/package/#updating-your-version).

## Bumping the version

```bash
uv version --short           # show the current version
uv version --bump patch      # 0.2.0 -> 0.2.1
uv version --bump minor      # 0.2.0 -> 0.3.0
uv version --bump major      # 0.2.0 -> 1.0.0
uv version 0.3.0a1           # set an explicit (pre-release) version
```

`uv version` edits `pyproject.toml` and the lockfile. That is the only place the
version lives; `calibrion_datalab.__version__` reads it from the installed package metadata.

## Publishing a release

```bash
uv version --bump patch      # or minor / major; edits pyproject.toml
git commit -am "Release v$(uv version --short)"
git tag "v$(uv version --short)"
git push && git push --tags  # the tag triggers .github/workflows/publish.yml
```

The publish workflow refuses to run if the tag and `pyproject.toml` disagree.
Pre-releases use PEP 440 suffixes: `uv version 0.3.0a1`, tag `v0.3.0a1`.

## One-time setup (Trusted Publishing)

1. On PyPI, open Publishing in your account settings and add a pending publisher for the
   project `calibrion-datalab` (it is not registered yet; once it exists, this is under
   the project's Manage, Publishing). Add a GitHub
   publisher: owner, repository, workflow `publish.yml`, environment `pypi`.
2. On GitHub, Settings, Environments, create `pypi`. Optionally require a reviewer,
   which makes every release a one-click approval.
3. Delete any account-wide PyPI API tokens. The workflow never needs one.
