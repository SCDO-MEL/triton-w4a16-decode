# Security Policy

The maintainers of **w4a16-triton** take the security of this project seriously. This policy describes how to report vulnerabilities and how we handle them.

## Supported Versions

| Version | Supported |
| --- | --- |
| `1.7.x` | ✓ Fully supported |
| `1.6.x` | Security fixes only |
| `< 1.6` | ✗ Unsupported |

Users on unsupported versions should upgrade to a supported release.

## Reporting a Vulnerability

**Please do not report security vulnerabilities through public GitHub Issues, pull requests, or discussions.**

Report privately using either of these channels:

- **Preferred:** [GitHub Private Vulnerability Reporting](https://github.com/SCDO-MEL/triton-w4a16-decode/security/advisories/new).
- **Email:** [zy2zy2009@gmail.com](mailto:zy2zy2009@gmail.com) with the subject line `[w4a16-triton] Security report`.

Please include as much of the following as you can:

- A description of the vulnerability and its potential impact.
- The affected version or commit, and details of the environment (operating system, Python, PyTorch, Triton, CUDA, and GPU where relevant).
- Steps to reproduce the issue, ideally with a minimal proof of concept.
- Any suggested fix or mitigation.
- How you would like to be credited, if at all.

Please remove credentials, personal data, and other sensitive information from reports and logs.

## Response Targets

| Step | Target |
| --- | --- |
| Acknowledge receipt of the report | Within 48 hours |
| Complete initial triage (validity, severity, and affected versions) | Within 5 business days |

These are response targets for acknowledgement and triage, not guaranteed fix times. The maintainer will keep the reporter informed of progress while the issue is being resolved.

## Coordinated Disclosure

1. The maintainer acknowledges the report and triages it privately with the reporter.
2. For a confirmed vulnerability, the maintainer prepares and tests a fix in private, using a private security advisory or temporary private fork where appropriate.
3. The maintainer and reporter agree on a disclosure timeline. We aim to disclose within 90 days of the initial report, or sooner once a fixed release is available. The timeline may be adjusted by mutual agreement if users would otherwise be put at risk.
4. A fixed release is published through the normal GitHub Release and PyPI release process. The maintainer then publishes a GitHub Security Advisory describing the affected and fixed versions, mitigations, and, where applicable, a CVE identifier.
5. The reporter is credited in the advisory unless they prefer to remain anonymous.

If a report concerns a third-party dependency, we will coordinate with the upstream maintainers as needed.

Please investigate in good faith: use systems and data you own or are authorized to test, avoid privacy violations and service disruption, and do not access or modify other users' data.

## Scope

The following are in scope:

- **Triton kernels** in `w4a16_triton.py`, including quantization and dequantization, memory access safety, input validation, and the loading of checkpoints and model data.
- **The `w4a16_serve.py` HTTP/SSE server**, including authentication and authorization, request and input handling, streaming behavior, and unintended disclosure of data.
- **Release and supply-chain integrity**, including GitHub Actions workflows, PyPI OIDC Trusted Publisher configuration, and the provenance of packages published to PyPI under `w4a16-triton`.

Out of scope are issues solely in unsupported versions, vulnerabilities that exist only in third-party dependencies or in the outputs of third-party models (unless this project introduces or amplifies the issue), attacks requiring an already compromised system, social engineering, and missing best practices without a demonstrated security impact. If you are unsure whether an issue is in scope, please report it privately anyway.

## Deployment Recommendations

When exposing `w4a16_serve.py` beyond a trusted local environment, enable authentication with `--api-key` and place the server behind a reverse proxy that terminates TLS. Load checkpoints and models only from trusted sources. Published packages are available from the official [PyPI project](https://pypi.org/project/w4a16-triton/) and [GitHub Releases](https://github.com/SCDO-MEL/triton-w4a16-decode/releases).
