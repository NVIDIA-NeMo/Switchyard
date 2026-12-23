# Release Workflow

Audience: Switchyard maintainers who need temporary artifacts or an official release.

Switchyard currently follows the OSS-style NeMo path for GitHub builds:

- regular CI runs tests, linting, type checks, Rust checks, and slim-install smoke checks;
- manual dev builds create one Linux x86_64 wheel as a one-day GitHub Actions artifact;
- manual dev matrix builds create the full sdist and wheel set as GitHub Actions artifacts;
- root `vMAJOR.MINOR.PATCH` tags run the complete release validation and wheel matrix;
- public PyPI, crates.io, npm, and GitHub publishing happens only from approved
  `vMAJOR.MINOR.PATCH` tag releases.

Wheel metadata uses the public distribution name `nemo-switchyard`, while the Python import and CLI
stay `switchyard`.

## Why Dev Builds Are Explicit Opt-In

GitHub dev builds are for validation and review. They should not publish from branch state, and
GitHub Packages is not a PyPI-compatible package index.

Because of those constraints, GitHub dev builds stay as short-lived artifacts. PyPI publishing is
reserved for tag-driven releases because PyPI versions are effectively immutable once uploaded.

## Manual Dev Artifact Build

Use the workflow-dispatch path in `.github/workflows/publish.yml`:

```text
Actions -> Build and publish release distributions -> Run workflow
```

Set:

| Input | Value |
|---|---|
| `build_dev_artifact` | `true` |
| `dev_version` | `0.0.1.dev0` |

The workflow:

1. Stamps build-local metadata to `version = "0.0.1.dev0"`.
2. Builds one manylinux x86_64 wheel.
3. Uploads `dev-wheel-linux-x86_64` with one-day retention.
4. Downloads the artifact again and verifies the wheel `Name` and `Version` metadata.

## Manual Dev Matrix Artifact Build

Use this to prove the complete release matrix before cutting an official tag:

| Input | Value |
|---|---|
| `build_dev_artifact` | `false` |
| `build_dev_matrix` | `true` |
| `dev_version` | `0.0.1.dev0` |

This path stamps the requested `.dev` version, runs the release checks, builds the sdist, builds the
full abi3 wheel matrix, and uploads the distributions as GitHub Actions artifacts. It does not
publish anything to PyPI.

## Official Release Build

Create a root `vMAJOR.MINOR.PATCH` tag only when a real release has been approved. Tag pushes run:

- Python release checks on Python 3.12 through 3.14;
- Rust fmt, clippy, and workspace tests;
- source distribution build;
- full abi3 wheel matrix for Linux x86_64, Linux aarch64, macOS x86_64, macOS arm64,
  Windows x86_64, and Windows arm64;
- native wheel smoke installs where the runner can execute the artifact.

CI and distribution builds use Python 3.12 or newer. Package metadata and the wheel's stable ABI
still target Python 3.10 or newer, but CI no longer tests Python 3.10 or 3.11.

The workflow rejects release tags that do not exactly match `pyproject.toml`'s package version. For
example, package version `0.2.0` must be released with the `v0.2.0` tag. The Rust workspace and
Python package versions must also match.

The official `publish` job uses `uv publish --trusted-publishing always`, so PyPI project creation
and uploads require a matching pending trusted publisher:

| Field | Value |
|---|---|
| Project | `nemo-switchyard` |
| Owner | `NVIDIA-NeMo` |
| Repository | `Switchyard` |
| Workflow | `publish.yml` |
| Environment | `pypi` |

Do not create a root release tag until the PyPI pending publisher and GitHub `pypi` environment are
ready.

The same tag publishes these crates to crates.io in dependency order:

1. `switchyard-protocol`
2. `switchyard-observability`
3. `switchyard-costs`
4. `switchyard-translation`
5. `switchyard-libsy`
6. `switchyard-llm-client`
7. `prefill-router`
8. `switchyard-runner`
9. `switchyard-server`

Add a repository Actions secret named `CARGO_REGISTRY_TOKEN` containing a crates.io API token that
can publish all nine crates and create new crates. The job waits for each version to reach the
crates.io index before publishing its dependents. If publication stops partway through, use
GitHub's **Re-run failed jobs** action so successful crate jobs are not repeated.

## Go Bindings

After a stable release publishes to PyPI and creates its GitHub Release, the same workflow
calls `go-packaging.yml` to build and test the matching Go distribution. Alpha releases and
manual Python development builds skip this step.

Go publication runs automatically after the packaged native and WASM consumer tests pass.
The workflow needs permission to create `bindings/go/v*` tags. No separate Go approval,
GitHub environment, or additional registry token is needed.

The Go workflow is called directly because GitHub Releases created with `GITHUB_TOKEN` do not
trigger another workflow. It uses the same source tag as the Python release. If Go publication
fails, rerun its failed jobs or use the manual recovery steps in the
[Go bindings README](../../bindings/go/README.md#publishing).

## Node Bindings

The **Node distributions** workflow builds and tests npm package artifacts on pull
requests and manual runs. Those runs do not publish packages or create release tags.
Stable root release tags also call this workflow before publishing to npm.
The Node package version in `bindings/typescript/package.json` must match the root
release version. Alpha releases skip Node publication.

Source metadata stays private to prevent publishing an incomplete source package.
Packaging creates a public JavaScript package and six matching native packages for
Linux GNU and musl x64/arm64 and macOS x64/arm64. Each native dependency is pinned
to the wrapper version. Windows is not part of this matrix.

Linux GNU builds target Debian Bookworm's glibc 2.36. Linux musl builds run in
Alpine and are tested in a fresh Node 24 Alpine container. Linux consumer tests
have no external network or Rust toolchain. Every platform installs the packed
packages into a clean consumer with install scripts disabled and checks routing,
translation, and TypeScript. The test also repeats `npm ci` offline using its
generated lockfile.

Node builds, primary tests, and publication use Node 24.24.0 and its bundled npm.
The package keeps its Node 22.19.0 minimum. One compatibility job installs the
Linux x64 GNU release package on that exact version without rebuilding it.

After the existing release checks and all Node package tests pass, `publish.yml`
publishes the native packages first and `@switchyard/libsy` last. It uses npm
Trusted Publishing with the GitHub `npm` environment and `id-token: write`.
There is no long-lived npm token in the workflow.

Before the first npm release:

1. Confirm NVIDIA controls the `@switchyard` npm scope and can publish all seven
   package names. Bootstrap new packages using an approved maintainer process;
   the workflow alone does not create npm ownership or trusted-publisher settings.
2. Create the GitHub `npm` environment with the team's release reviewers.
3. Configure a trusted publisher on the wrapper and each native package:
   owner `NVIDIA-NeMo`, repository `Switchyard`, workflow `publish.yml`, environment
   `npm`. Allow direct `npm publish`. Node 24.24.0 includes a compatible npm CLI.
4. Verify a manual artifact build before approving the next stable release tag.

The existing `v0.4.0` tag will not run the new workflow retroactively. Use the next
approved stable release rather than moving or recreating that tag. If npm
publication stops partway through, rerun the failed job. Existing versions are
skipped only when their registry integrity matches the local archive. A content
mismatch fails the job. Do not change the contents of a published version.

## Relay Plugin Bundles

Official Relay plugin bundles are built and distributed by
[NeMo Relay Plugins](https://github.com/NVIDIA/NeMo-Relay-Plugins/releases).
They contain the native library, completed manifest, schema, and license
notices. This delivery path does not require publishing
`switchyard-nemo-relay-plugin` to crates.io or adding it to the crate list above.

For Switchyard `0.3.0`, coordinate a plugin release pinned to the intended
Switchyard release commit. The plugin's `release.toml` records its own version
and `source.sha`. Versions can match, but the source pin establishes which
Switchyard code is bundled. Follow the plugin repository's
[release process](https://github.com/NVIDIA/NeMo-Relay-Plugins/blob/main/RELEASE.md)
to review and publish its draft. A Switchyard tag alone does not publish it.

Keep source-build validation and published-bundle validation as separate QA
results. Before publication, build and package the exact source revision under
test. Passing that path does not validate the eventual downloaded archive,
sidecars, or repository access. Keep published-bundle validation pending until
the official release is available.

After publication, validate the delivery path from
[the user installation guide](../../crates/switchyard-nemo-relay-plugin/README.md#install-a-released-bundle):

1. Confirm the intended users can access the published release. Verify the
   documented repository access and SSO/SAML requirements.
2. Download each supported platform's archive and matching `.sha256` and
   `.json` sidecars from that release. Verify the archive checksum and check
   the metadata's source commit, platform, and tested Relay version.
3. Extract the downloaded archive into a fresh installation directory. Follow
   the documented registration, deployment configuration, trust policy, and
   enablement steps using a supported official Relay runtime.
4. Restart Relay and run a routed-request smoke test with the installed bundle.
   Record the release tag, source commit, archive checksum, platform, Relay
   version, and result. A local rebuild is not a substitute for this check.

## Local Metadata Helper

To preview the metadata stamp locally:

```bash
python scripts/release/set_dev_wheel_version.py 0.0.1.dev0 --print-version
python scripts/release/set_dev_wheel_version.py 0.0.1.dev0
```

Do not commit the stamped package metadata unless the release process explicitly requires it.
