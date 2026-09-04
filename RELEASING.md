# Releasing

Versions follow [SemVer](https://semver.org). While the API is settling, minor
bumps may break things; that stops at 1.0.

```bash
uv version --bump patch      # or minor / major; edits pyproject.toml
git commit -am "Release v$(uv version --short)"
git tag "v$(uv version --short)"
git push && git push --tags  # the tag triggers .github/workflows/publish.yml
```

The publish workflow refuses to run if the tag and `pyproject.toml` disagree.
Pre-releases use PEP 440 suffixes: `uv version 0.3.0a1`, tag `v0.3.0a1`.

## One-time setup (Trusted Publishing)

1. On PyPI, open the `calibrion` project, Manage, Publishing, and add a GitHub
   publisher: owner, repository, workflow `publish.yml`, environment `pypi`.
2. On GitHub, Settings, Environments, create `pypi`. Optionally require a reviewer,
   which makes every release a one-click approval.
3. Delete any account-wide PyPI API tokens. The workflow never needs one.
