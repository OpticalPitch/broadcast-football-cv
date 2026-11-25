"""The ND chain (Project 2 plan, ND step B): each config and the original it is made from.

Shared by the config test and by nothing else; the configs themselves are committed.
"""

# Moves that hold for every ND config: the RF-DETR boxes, ball track and resting ball in
# place of the Soccana ones. Applied to the whole text, comments included.
SHARED = [
    ("nb_player_boxes", "nd_player_boxes"),
    ("b3_ball_track_stab", "nd_ball_track"),
    ("outputs/a2_ball_fallback/", "outputs/l1_rfdetr_medium_a6/"),
    ("`bfcv run a2_ball_fallback`", "`bfcv run l1_rfdetr_medium_a6`"),
    ("nc_window_teams", "nd_window_teams"),
]
STAGES = ["pose_track", "touch_track", "touch_track_kick", "attr_track"]
APPS = ["first_contact", "pass_reception", "pressure"]


def _arm(prefix: str, nb_prefix: str) -> dict[str, tuple[str, list[tuple[str, str]]]]:
    stage_moves = [(f"{nb_prefix}{s}", f"{prefix}{s}") for s in STAGES]
    # The applications read the attribution of their own arm.
    app_moves = [("nb_attr_track/", f"{prefix}attr_track/")] + [
        (f"nc_{a}", f"{prefix}{a}") for a in APPS
    ]
    chain = {f"{prefix}{s}": (f"{nb_prefix}{s}", SHARED + stage_moves) for s in STAGES}
    chain |= {f"{prefix}{a}": (f"nc_{a}", SHARED + app_moves) for a in APPS}
    return chain


# Body7 arm: the NB and NC chain; RF-DETR Keypoint arm: the chain of L1 pose round 2.
CHAIN = _arm("nd_", "nb_") | _arm("nd_rfkp_", "nb_rfkp_")
CHAIN["nd_window_teams"] = ("nc_window_teams", SHARED)

# The fourth arm (ND step B, added by the owner on 2026-11-25): the RF-DETR players of ND
# with the Soccana ball track of the reference, both poses. Each config is its ND config
# with the ball track moved back and its own outputs.
FOURTH_SHARED = [("nd_ball_track", "b3_ball_track_stab")]


def _fourth(prefix: str, nd_prefix: str) -> dict[str, tuple[str, list[tuple[str, str]]]]:
    moves = FOURTH_SHARED + [(f"{nd_prefix}{s}", f"{prefix}{s}") for s in STAGES + APPS]
    return {f"{prefix}{s}": (f"{nd_prefix}{s}", moves) for s in STAGES + APPS}


FOURTH = _fourth("ndt_", "nd_") | _fourth("ndt_rfkp_", "nd_rfkp_")
