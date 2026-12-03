# Publishing and Maintaining the Repository

[Project overview](../README.md) · [Figure assets](../assets/figures/README.md) · [Reproducibility](reproducibility.md)

Repository: [Jamekais/SAGE](https://github.com/Jamekais/SAGE).

## Release Contents

The release includes source code, thirteen evaluated checkpoints, their reports and videos, figure data, and the README's display assets.

| Paths | Purpose |
| --- | --- |
| `agents/`, `cfgs/`, `envs/`, training entry points and utilities | Training and shared evaluation implementation |
| `evaluation/weights/`, `evaluation/results/`, `evaluation/tests/` | Thirteen policies, measured results, videos, and validation |
| `data/` | Released numerical figure data |
| `assets/figures/`, `assets/demos/` | Four SVG figures and the homepage GIF, with source manifests |
| `docs/`, `scripts/` | Installation and research guides, plus optional asset-generation tools |
| `rrl-dependencies/`, `rrl_local/` | Adroit runtime code and simulator assets |
| `mujoco210-linux-x86_64.tar.gz` | MuJoCo 2.1 archive used by the installation guide |
| `LICENSE`, `LICENSES/`, `THIRD_PARTY_NOTICES.md`, `CITATION.cff`, `SHA256SUMS` | Reuse terms, attribution, citation metadata, and artifact integrity |

Original plot PDFs and manuscript templates are archived separately. Historical upstream experiment logs, demonstration outputs, Python caches, generated package metadata, and unused wrappers are excluded from the working project.
Local training outputs remain excluded through [.gitignore](../.gitignore).

## Git LFS

The thirteen `.pt` files total approximately 1.22 GiB. [.gitattributes](../.gitattributes) stores them with Git LFS; the GIF, reports, videos, and figure data are regular Git files.
Install [Git LFS](https://git-lfs.com/) and configure it before adding weights:

```bash
git lfs install --local
git lfs ls-files
```

In an existing Git checkout, the LFS inventory should contain all thirteen exported weights.
Keep local training snapshots, replay buffers, and archives outside the published file list.

## Download and Verify Artifacts

After cloning the published repository, run from its root:

```bash
git lfs install --local
git lfs pull
sha256sum --check SHA256SUMS
```

[SHA256SUMS](../SHA256SUMS) covers four SVGs and their source manifest, the GIF and its configuration and manifest, six figure-data JSON files, thirteen weight files, thirteen evaluation reports, and thirteen videos.
Checksums verify file integrity; the [evaluation guide](../evaluation/README.md) describes the experimental protocol.

## Update an Existing Release

1. Prepare changed code or evaluation artifacts locally. Keep checkpoint reports and videos together, and record actual results in [evaluation/README.md](../evaluation/README.md).
2. If a displayed video changes, update [the demo configuration](../assets/demos/clips.json) and rebuild the GIF:

   ```bash
   python3 scripts/build_readme_demo.py
   ```

3. Update task counts and descriptions in the README and guides. Run the tests documented in [the evaluation guide](../evaluation/README.md#validation-and-extensions).
4. If any protected artifact changes, regenerate and verify the checksum manifest:

   ```bash
   sha256sum assets/figures/*.svg assets/figures/manifest.json assets/demos/*.gif assets/demos/clips.json assets/demos/manifest.json data/*.json evaluation/weights/*/*.pt evaluation/results/*/*.json evaluation/results/*/*.mp4 > SHA256SUMS
   sha256sum --check SHA256SUMS
   ```

5. In the Git checkout used for publication, review the changes and LFS inventory before committing:

   ```bash
   git add -A
   git lfs ls-files
   git diff --cached --stat
   git status --short
   ```

6. Commit and upload the reviewed changes:

   ```bash
   git commit -m "Describe the change"
   git push origin main
   ```

Local edits reach GitHub after a commit and push. Files matched by `.gitignore`, such as local training runs and replay buffers, remain local.
Run these commands from the existing repository folder; cloning creates a separate checkout.

After publishing, a fresh clone followed by `git lfs pull` and checksum verification checks the distributed artifacts.
The current release covers all thirteen benchmark tasks, including Humanoid Run.

## Figure Sources and Attribution

The README uses the four assembled SVG figures directly; it does not require the original PDF panels.
The [figure guide](../assets/figures/README.md) records source filenames and hashes and explains regeneration from a separately archived PDF directory.
The [demo guide](../assets/demos/README.md) records the source videos, temporal excerpts, and encoding settings for the GIF.

Keep all source copyright notices, [LICENSES/](../LICENSES/), and [THIRD_PARTY_NOTICES.md](../THIRD_PARTY_NOTICES.md) with the bundled dependencies.
[CITATION.cff](../CITATION.cff) provides software citation metadata and the repository URL; add the paper citation when available.
