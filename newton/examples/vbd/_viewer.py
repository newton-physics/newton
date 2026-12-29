# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

import numpy as np
import warp as wp


def _quat_rotate(q: np.ndarray, v: np.ndarray) -> np.ndarray:
    """Rotate vector v by quaternion q using the [x, y, z, w] convention."""
    x, y, z, w = q
    u = np.asarray([x, y, z], dtype=np.float64)
    return v + 2.0 * np.cross(u, np.cross(u, v) + w * v)


def node_xyz(body_q_row: np.ndarray, segment_length: float) -> np.ndarray:
    """Recover the start-node world position from a COM-centered capsule body state.

    The rod body origin sits at the capsule midpoint.
    The start node is half a segment length behind that origin along local +Z.
    """
    p = np.asarray(body_q_row[:3], dtype=np.float64)
    q = np.asarray(body_q_row[3:7], dtype=np.float64)
    return p - _quat_rotate(q, np.array([0.0, 0.0, 0.5 * segment_length], dtype=np.float64))


def com_from_node(node: np.ndarray, q: np.ndarray, segment_length: float) -> np.ndarray:
    """Compute the capsule COM position from a start-node point and orientation.

    Inverse of :func:`node_xyz`: given the start-node world position and the
    body orientation quaternion, returns the COM-centered body origin.
    """
    return np.asarray(node, dtype=np.float64) + _quat_rotate(
        np.asarray(q, dtype=np.float64),
        np.array([0.0, 0.0, 0.5 * segment_length], dtype=np.float64),
    )


def set_bag_view(viewer) -> None:
    """Select X-ray unless the user has already chosen a toolbar mode."""
    gui = getattr(viewer, "gui", None)
    if getattr(gui, "workspace_enabled", False) and gui.is_available:
        if gui.workspace is None:
            # Direct construction skips the launcher's first UI frame. Prepare it without presenting it.
            show_ui = gui.show_ui
            try:
                gui.show_ui = True
                gui.prepare_frame(update_fps=False)
            finally:
                gui.show_ui = show_ui
        controls = gui.workspace.viewport_controls
        if not controls._mode_chosen:
            controls.sync()
            controls.set_mode("xray")
    elif hasattr(viewer, "renderer"):
        viewer.renderer.draw_wireframe = True


def set_viewer_camera(
    viewer,
    *,
    pos: wp.vec3,
    target: wp.vec3,
    fov: float = 32.0,
    show_joints: bool | None = None,
    joint_scale: float | None = None,
) -> None:
    """Set an example camera and optional joint-axis visualization."""
    if show_joints is not None:
        viewer.show_joints = show_joints

    # These cable examples use Z-up. Aim backends without a Camera through
    # the existing pitch/yaw interface as well.
    direction = np.asarray(target) - np.asarray(pos)
    pitch = float(np.degrees(np.arctan2(direction[2], np.linalg.norm(direction[:2]))))
    yaw = float(np.degrees(np.arctan2(direction[1], direction[0])))
    viewer.set_camera(pos=pos, pitch=pitch, yaw=yaw)
    if hasattr(viewer, "camera"):
        viewer.camera.look_at(target)
        viewer.camera.fov = fov

    if joint_scale is not None and hasattr(viewer, "renderer"):
        viewer.renderer.joint_scale = joint_scale
