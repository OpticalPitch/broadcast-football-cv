# Licensing

Current state of the product's third-party licences. The previous document is archived at
`docs/archive/licensing.md` (historical). This is an engineering record, not legal advice.

## Distribution model

**Owner decision, 2026-12-05: OpticalPitch runs `bfcv` itself.** Clubs receive the outputs
(reports, briefings, PDFs, clips), not the software. Nothing below is cleared for handing
the software, the wheel or a container image to a club. If that changes, redo the native
library review below first.

## Python packages

- Product dependencies (core and the `rfdetr` group): permissive only (MIT, BSD, Apache
  2.0). `tests/test_import_firewall.py` checks that no AGPL package is in the locked
  product closure and that no product module imports research code.
- The wheel holds the product modules only (audit C2, `tests/test_wheel.py`).
- SBOM and licence allowlist: not yet in CI (planned, `docs/plans/ACTIVE.md` section 1).

## Native libraries bundled in wheels (audit H3)

Python package metadata does not list the native libraries a wheel carries. Checked
2026-12-05 by listing the wheels' bundled libraries (`cv2/.dylibs`, `av/.dylibs`,
`*.libs/`):

| Package (version) | How it is installed | macOS arm64 wheel | Linux x86_64 wheel (manylinux_2_28) |
|---|---|---|---|
| `opencv-python` (4.13.0.92) | core dependency; used by the product to decode video and write clips | FFmpeg with **libx264 and libx265 (GPL-2.0+)** | FFmpeg without x264 or x265; Qt 5 (LGPL-3.0) |
| `av` / PyAV (18.1.1) | through `supervision` (`rfdetr`, `trackers`); not imported by `bfcv`, only lazily by `supervision`'s video helpers | FFmpeg with **libx264 and libx265 (GPL-2.0+)** | FFmpeg with **libx264 and libx265 (GPL-2.0+)** |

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
