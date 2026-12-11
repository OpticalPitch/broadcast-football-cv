# Licensing

Third-party licences and the rules for using code, models, data and footage. The previous
document is archived at `docs/archive/licensing.md` (historical; its tables of model
weights, datasets and footage are still the detailed record). This is an engineering
record, not legal advice.

## Operating model: research first (owner decision 2026-12-11)

OpticalPitch is developed as research (`docs/decisions.md`, D1). Commercial use,
distribution and packaging are deferred.

- **Research may use** copyleft or non-commercial code and models (Ultralytics, TVCalib's
  segmenter, SoccerNet-trained weights) and research datasets (SoccerNet under its NDA),
  each within its own terms. Research status does not authorise anything on its own.
- **Three tiers.** Core dependencies: permissive, always installed, checked in CI (below).
  Optional groups: `rfdetr`, `embedding`, `train`, `research` (Ultralytics, rtmlib,
  onnxruntime), `mediapipe`, and the external TVCalib environment. Data and weights:
  each carries its own permission row in the registry.
- **Adapters own restricted packages.** A restricted package is imported lazily and only
  in a listed adapter module, so shared algorithms stay usable without it
  (`tests/test_import_firewall.py`, D2).
- **Registry gate.** Every video source and weight file a run uses has a row in the local
  registry (`bfcv.registry`, D3) with its analysis, training and redistribution
  permission and the evidence for it. Unknown training permission blocks training. Each
  `run.json` lists the rows it used and a `commercial_status`.
- **No clearance claims.** Nothing built on research-only inputs is described as
  commercially cleared. Reassess when the capabilities are validated.
- **Unchanged.** Weights are local and pinned by SHA-256, nothing is downloaded at run
  time, nothing restricted is committed, footage is never fetched by repo code.

### Public repository

The repository is public and has no licence file, so it grants no reuse rights. As the
research line integrates more AGPL and NDA-bound tooling, publishing that integration code
raises questions under the AGPL's reading of combined works, and the docs record footage
decisions and legal readings. Recommendation (2026-12-11): make the repository private for
the research phase, or add an explicit licence decision and notice if it stays public. The
owner decides; visibility is not changed automatically.

## Set-piece application: distribution model

**Owner decision, 2026-12-05: OpticalPitch runs `bfcv` itself.** Clubs receive the outputs
(reports, briefings, PDFs, clips), not the software. Nothing below is cleared for handing
the software, the wheel or a container image to a club. If that changes, redo the native
library review below first.

## Python packages

- Product dependencies (core and the `rfdetr` group): permissive only (MIT, BSD, Apache
  2.0). `tests/test_import_firewall.py` checks that no AGPL package is in the locked
  product closure and that no product module imports research code.
- The wheel holds the product modules only (audit C2, `tests/test_wheel.py`).
- Licence allowlist and SBOM: CI job `licences` installs exactly the product groups (core,
  `rfdetr`, `embedding`) on Linux and runs `tools/licences.py check` against
  `tools/licence_policy.toml`; it fails on a licence off the list, a package without a
  readable licence, or an override read for another version. It uploads the CycloneDX 1.5
  SBOM (`sbom.cdx.json`, licences included) as the artifact `sbom`. Locally:
  `uv run python tools/licences.py check` (on macOS the Linux-only packages are skipped).
- Allowed (owner, 2026-12-05): MIT, MIT-CMU, BSD-2-Clause, BSD-3-Clause, Apache-2.0 (also
  with the LLVM exception), ISC, PSF-2.0, CNRI-Python, Matplotlib's licence, and MPL-2.0
  (`certifi`, `tqdm`; use unmodified, publish any change to an MPL file we distribute).
- Exception, self-operation only: the NVIDIA CUDA runtime (`nvidia-*`, `cuda-toolkit`,
  proprietary), which torch installs on Linux only. Not on the MacBook (MPS).
- 17 packages declare no SPDX licence in their metadata; their licence was read from the
  file they ship and is pinned to that version in the policy (`[override]`).

## Native libraries bundled in wheels (audit H3)

Python package metadata does not list the native libraries a wheel carries. Checked
2026-12-05 by listing the wheels' bundled libraries (`cv2/.dylibs`, `av/.dylibs`,
`*.libs/`):

| Package (version) | How it is installed | macOS arm64 wheel | Linux x86_64 wheel (manylinux_2_28) |
|---|---|---|---|
| `opencv-python` (4.13.0.92) | core dependency; used by the product to decode video and write clips | FFmpeg with **libx264 and libx265 (GPL-2.0+)** | FFmpeg without x264 or x265; Qt 5 (LGPL-3.0) |
| `av` / PyAV (18.1.1) | through `supervision` (`rfdetr`, `trackers`); not imported by `bfcv`, only lazily by `supervision`'s video helpers | FFmpeg with **libx264 and libx265 (GPL-2.0+)** | FFmpeg with **libx264 and libx265 (GPL-2.0+)** |

`numpy` and `scipy` wheels also bundle native runtime libraries (listed in their
`LICENSE.txt`), among them the GCC Fortran runtime under GPL-3.0 with the GCC Runtime
Library Exception, which permits this use.

The audit (2026-12-02) described both as LGPL FFmpeg. That holds for the Linux OpenCV wheel
only.

What this means under the distribution model above:

- The GPL's conditions attach to distributing the software. Running it ourselves and
  sending clubs its outputs does not distribute it, and the clips and reports are not
  covered by the GPL. So no change to the dependencies is needed while we operate `bfcv`
  ourselves.
- Shipping the software to a club (on-premises install, desktop app, container image)
  would distribute x264 and x265. That needs a legal review and probably different builds:
  `av` could likely be overridden out (only `supervision` imports it, lazily), but OpenCV
  would need a build without GPL codecs, and the golden tests pin the OpenCV build bit for
  bit.
- H.264 patent licensing is a separate question from copyright licences and is not covered
  here.

### Clip encoding differs by platform

`soccertrack_demo.open_writer` tries H.264 (`avc1`) and falls back to MPEG-4 Part 2
(`mp4v`). On macOS the OpenCV wheel's FFmpeg has an H.264 encoder (libx264 or
VideoToolbox), so clips are H.264 and play in a browser. The Linux OpenCV wheel has no
H.264 encoder, so on a Linux server clips would fall back to `mp4v`, which most browsers
do not play. Not yet tested on Linux. Resolve this before moving report generation to a
Linux server.

## Other notices

- Fonts in `src/bfcv/render/assets/`: Manrope and Saira, SIL Open Font License 1.1 (the
  `OFL-*.txt` files next to them).
- PDF rendering uses a local headless Chrome or Chromium (`render/pdf.py`), not shipped with
  `bfcv`. On a server, prefer Chromium (BSD).
