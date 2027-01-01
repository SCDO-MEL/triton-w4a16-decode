# Governance

This document describes how **w4a16-triton** (`SCDO-MEL/triton-w4a16-decode`) is maintained and released.

## Maintainer Model

The project follows a lead-maintainer model.

| Role | Who | Responsibilities |
| --- | --- | --- |
| Project Maintainer | Ying Zhang ([@SCDO-MEL](https://github.com/SCDO-MEL)) | Roadmap, review and merging, security response, releases, and repository administration |
| Contributor | Anyone participating in the project | Bug reports, documentation, tests, benchmarks, reviews, and code changes |

The Project Maintainer is responsible for keeping access to repository administration and release settings limited to people who need it. Maintainers are expected to protect their GitHub accounts with multi-factor authentication.

## Decision-Making

Non-sensitive project decisions are made in public through [GitHub Issues](https://github.com/SCDO-MEL/triton-w4a16-decode/issues) and [pull requests](https://github.com/SCDO-MEL/triton-w4a16-decode/pulls).

- Minor fixes and documentation changes can be proposed directly as pull requests.
- Larger changes, new features, API deprecations, and changes to governance or security policy should start with an issue describing the motivation and proposed approach.
- Maintainers seek consensus among participants. If consensus cannot be reached, the Project Maintainer makes the final decision and records the reasoning in the relevant issue or pull request.
- Security vulnerabilities are handled privately according to [SECURITY.md](SECURITY.md).

## Path from Contributor to Maintainer

1. **Contributor:** Open issues or submit pull requests following [CONTRIBUTING.md](CONTRIBUTING.md).
2. **Regular contributor:** Contribute consistently over time through accepted changes, documentation, issue triage, or constructive reviews.
3. **Maintainer:** After a sustained record of high-quality contributions and adherence to the [Code of Conduct](CODE_OF_CONDUCT.md), a contributor may be nominated by the Project Maintainer or express interest in becoming a maintainer.
4. The Project Maintainer records the decision in a GitHub Issue or pull request. With the contributor's agreement, access is granted incrementally according to least privilege: triage first, then review and write access, with release permissions granted separately when needed.

Maintainers may step down at any time by notifying the Project Maintainer. Inactive maintainers may have their access reduced, and access may be revoked for serious violations of the Code of Conduct or security policy. If the Project Maintainer can no longer continue, they should designate a successor from among active maintainers.

## Release Process

1. Releases follow [Semantic Versioning](https://semver.org/): **MAJOR** for incompatible API changes, **MINOR** for backward-compatible features, and **PATCH** for backward-compatible fixes, including security fixes.
2. The Project Maintainer selects the changes for the release, updates the version in `pyproject.toml`, and documents user-visible changes in [CHANGELOG.md](CHANGELOG.md). Incompatible changes must follow the deprecation policy in [CONTRIBUTING.md](CONTRIBUTING.md).
3. Before release, the CPU test suite must pass, and changes affecting kernels or model execution must pass the relevant GPU verification described in [CONTRIBUTING.md](CONTRIBUTING.md). CI on the release commit must be successful.
4. The Project Maintainer creates a `vX.Y.Z` tag and publishes a [GitHub Release](https://github.com/SCDO-MEL/triton-w4a16-decode/releases).
5. Publishing the GitHub Release triggers [`.github/workflows/release.yml`](.github/workflows/release.yml), which reruns the CPU tests, builds the source distribution and wheel, checks package metadata, and attaches the distributions to the GitHub Release.
6. The publishing job uploads the distributions to [PyPI](https://pypi.org/project/w4a16-triton/) using **PyPI OIDC Trusted Publishing** through the `pypi` environment. Authentication uses short-lived GitHub Actions OIDC tokens; the project stores no long-lived PyPI API tokens.
7. Urgent security releases follow the same verification and publishing process, with details coordinated as described in [SECURITY.md](SECURITY.md).

## Dependency and Security Maintenance

Dependabot checks GitHub Actions and Python dependencies weekly, and CodeQL analyzes Python code on pushes and pull requests to `main` and on a weekly schedule. The maintainer reviews resulting pull requests and security alerts.
