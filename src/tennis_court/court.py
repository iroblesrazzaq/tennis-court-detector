"""Court model: line names, keypoint names, and their positions in court meters.

Court frame: origin on the ground at the center of the net, +x to the right as
seen from the camera, +y toward the far baseline, units in meters (ITF
dimensions). "Near" and "far", "left" and "right" are relative to the camera.
"""

from __future__ import annotations

DOUBLES_HALF_WIDTH = 10.97 / 2
SINGLES_HALF_WIDTH = 8.23 / 2
HALF_LENGTH = 23.77 / 2
SERVICE_LINE = 6.40  # distance from the net

# Order matches the model's output channels.
LINE_NAMES = (
    "near_baseline",
    "far_baseline",
    "left_sideline",
    "right_sideline",
    "net",  # where the net meets the ground
    "center",  # center service line (collinear with the center marks)
    "left_singles",
    "right_singles",
    "near_service",
    "far_service",
    "net_top",  # the net tape; not on the ground, so not used for the homography
)
GROUND_LINES = LINE_NAMES[:10]

_W, _S, _L, _V = DOUBLES_HALF_WIDTH, SINGLES_HALF_WIDTH, HALF_LENGTH, SERVICE_LINE

# name: (line a, line b, (x, y) in court meters)
KEYPOINTS = {
    "near_left": ("near_baseline", "left_sideline", (-_W, -_L)),
    "near_right": ("near_baseline", "right_sideline", (_W, -_L)),
    "far_left": ("far_baseline", "left_sideline", (-_W, _L)),
    "far_right": ("far_baseline", "right_sideline", (_W, _L)),
    "near_singles_left": ("near_baseline", "left_singles", (-_S, -_L)),
    "near_singles_right": ("near_baseline", "right_singles", (_S, -_L)),
    "far_singles_left": ("far_baseline", "left_singles", (-_S, _L)),
    "far_singles_right": ("far_baseline", "right_singles", (_S, _L)),
    "near_service_left": ("near_service", "left_singles", (-_S, -_V)),
    "near_service_right": ("near_service", "right_singles", (_S, -_V)),
    "far_service_left": ("far_service", "left_singles", (-_S, _V)),
    "far_service_right": ("far_service", "right_singles", (_S, _V)),
    "near_t": ("near_service", "center", (0.0, -_V)),
    "far_t": ("far_service", "center", (0.0, _V)),
    "net_left": ("net", "left_sideline", (-_W, 0.0)),
    "net_right": ("net", "right_sideline", (_W, 0.0)),
}
KEYPOINT_NAMES = tuple(KEYPOINTS)

# Court-model segments (meters), used for drawing.
SEGMENTS = (
    ((-_W, -_L), (_W, -_L)),
    ((-_W, _L), (_W, _L)),
    ((-_W, -_L), (-_W, _L)),
    ((_W, -_L), (_W, _L)),
    ((-_S, -_L), (-_S, _L)),
    ((_S, -_L), (_S, _L)),
    ((-_S, -_V), (_S, -_V)),
    ((-_S, _V), (_S, _V)),
    ((0.0, -_V), (0.0, _V)),
    ((0.0, -_L), (0.0, -_L + 0.10)),
    ((0.0, _L), (0.0, _L - 0.10)),
    ((-_W, 0.0), (_W, 0.0)),
)
