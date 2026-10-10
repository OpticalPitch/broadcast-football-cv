# broadcast-football-cv
Broadcast football CV: pitch control and ball-touch detection

## Demo

One set piece per page: the video frame next to the pitch view, with the detected touches, the first contact, the passes and the pressure at receipt against the hand labels.

```
uv run --group demo streamlit run src/bfcv/demo/app.py
```

It reads the tables named in `configs/demo.yaml` (written by `bfcv run` for the touch detector and the applications) and the SoccerNet GSR frames under `SOCCERNET_LOCAL_DIR`. It is served to this machine only (`.streamlit/config.toml`). The video frames are SoccerNet data: screenshots that show them are for research use, not for public or commercial material; the pitch view alone carries no such limit.

## Other video

`bfcv run` takes plain video files through a config with a `videos:` section; `configs/a5_roundtrip.yaml` is the worked example. Each entry is one continuous camera shot that starts on the dead ball of a set piece (`action_class: Corner` or `Direct free-kick`), or any shot with `action_class: none` for players, teams and positions without pitch control.

`.env` needs two more lines:

```
VIDEO_LOCAL_DIR=/path/to/videos
TVCALIB_DIR=/path/to/tvcalib
```

`TVCALIB_DIR` is a checkout of TVCalib (https://github.com/MM4SPA/tvcalib) with its own `.venv` and segmentation checkpoint, set up as for the thesis. Frames are cut to `outputs/<config>/frames/`, calibrated once per clip (about 3 s per frame on CPU) and then run like a SoccerNet clip. Only use footage you have the right to use; nothing is downloaded.
