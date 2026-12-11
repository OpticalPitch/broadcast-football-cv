"""The ND chain (Project 2 plan, ND step B): each config and the original it is made from.

Shared by the config test and by nothing else; the configs themselves are committed.
"""

# Moves that hold for every ND config: the RF-DETR boxes, ball track and resting ball in
# place of the Soccana ones. Applied to the whole text, comments included.
SHARED = [
    ("touch_soccana_player_boxes", "touch_rfdetr_player_boxes"),
    ("touch_ball_track_stab", "touch_rfdetr_ball_track"),
    ("outputs/pipeline_ball_click_fallback/", "outputs/pipeline_rfdetr_s2/"),
    ("`bfcv run pipeline_ball_click_fallback`", "`bfcv run pipeline_rfdetr_s2`"),
    ("touch_soccana_window_teams", "touch_rfdetr_window_teams"),
]
STAGES = ["pose_trackball", "classifier_trackball", "classifier_trackball_kick", "attr_trackball"]
APPS = ["app_first_contact", "app_pass_reception", "app_pressure"]


def _arm(prefix: str, nb_prefix: str) -> dict[str, tuple[str, list[tuple[str, str]]]]:
    stage_moves = [(f"{nb_prefix}{s}", f"{prefix}{s}") for s in STAGES]
    # The applications read the attribution of their own arm.
    app_moves = [("touch_soccana_attr_trackball/", f"{prefix}attr_trackball/")] + [
        (f"touch_soccana_{a}", f"{prefix}{a}") for a in APPS
    ]
    chain = {f"{prefix}{s}": (f"{nb_prefix}{s}", SHARED + stage_moves) for s in STAGES}
    chain |= {f"{prefix}{a}": (f"touch_soccana_{a}", SHARED + app_moves) for a in APPS}
    return chain


# Body7 arm: the NB and NC chain; RF-DETR Keypoint arm: the chain of L1 pose round 2.
CHAIN = _arm("touch_rfdetr_", "touch_soccana_") | _arm(
    "touch_rfdetr_rfkpose_", "touch_soccana_rfkpose_"
)
CHAIN["touch_rfdetr_window_teams"] = ("touch_soccana_window_teams", SHARED)

# The fourth arm (ND step B, added by the owner on 2026-11-25): the RF-DETR players of ND
# with the Soccana ball track of the reference, both poses. Each config is its ND config
# with the ball track moved back and its own outputs.
FOURTH_SHARED = [("touch_rfdetr_ball_track", "touch_ball_track_stab")]


def _fourth(prefix: str, nd_prefix: str) -> dict[str, tuple[str, list[tuple[str, str]]]]:
    moves = FOURTH_SHARED + [(f"{nd_prefix}{s}", f"{prefix}{s}") for s in STAGES + APPS]
    return {f"{prefix}{s}": (f"{nd_prefix}{s}", moves) for s in STAGES + APPS}


FOURTH = _fourth("touch_rfdetr_soccanaball_", "touch_rfdetr_") | _fourth(
    "touch_rfdetr_soccanaball_rfkpose_", "touch_rfdetr_rfkpose_"
)
