# broadcast-football-cv
Broadcast football CV: pitch control and ball-touch detection

## Demo

One set piece per page: the video frame next to the pitch view, with the detected touches, the first contact, the passes and the pressure at receipt against the hand labels.

```
uv run --group demo streamlit run src/bfcv/demo/app.py
```

It reads the tables named in `configs/demo.yaml` (written by `bfcv run` for the touch detector and the applications) and the SoccerNet GSR frames under `SOCCERNET_LOCAL_DIR`. It is served to this machine only (`.streamlit/config.toml`). The video frames are SoccerNet data: screenshots that show them are for research use, not for public or commercial material; the pitch view alone carries no such limit.
