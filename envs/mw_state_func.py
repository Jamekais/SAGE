"""Extract privileged simulator state for the Meta-World benchmark tasks."""

import numpy as np

# Body indices match the task models used by the experiment environment.
DISASSEMBLE_NUT_BODY_ID = 33
DISASSEMBLE_ASSEMBLY_PEG_BODY_ID = 34
DISASSEMBLE_PEG_BODY_ID = 35

SOCCER_BALL_BODY_ID = 33
SOCCER_SECOND_BALL_BODY_ID = 34
SOCCER_GOAL_BODY_ID = 35
SOCCER_GOAL_MARKER_BODY_ID = 36

BASKETBALL_BODY_ID = 34
BASKETBALL_GOAL_BODY_ID = 35
BASKETBALL_HOOP_BODY_ID = 36
BASKETBALL_BACKBOARD_LINK_BODY_ID = 37
BASKETBALL_HOOP_LINK_BODY_ID = 38

HAND_INSERT_OBJECT_BODY_ID = 32


def _as_vec(value, size, default=0.0):
    """Flatten a vector and copy, truncate, or zero-pad it to the requested size."""
    if value is None:
        return np.full(size, default, dtype=np.float64)

    value = np.asarray(value, dtype=np.float64).ravel()
    if value.size >= size:
        return value[:size].copy()

    result = np.zeros(size, dtype=np.float64)
    result[: value.size] = value
    return result


def _get_base_components(task_env):
    """Copy the dynamic MuJoCo state and available control and mocap arrays."""
    data = task_env.data
    return {
        "qpos": data.qpos.ravel().copy(),
        "qvel": data.qvel.ravel().copy(),
        "ctrl": data.ctrl.ravel().copy()
        if hasattr(data, "ctrl")
        else np.zeros(0, dtype=np.float64),
        "mocap_pos": data.mocap_pos.ravel().copy()
        if hasattr(data, "mocap_pos")
        else np.zeros(3, dtype=np.float64),
        "mocap_quat": data.mocap_quat.ravel().copy()
        if hasattr(data, "mocap_quat")
        else np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64),
    }


def _pack_state(components, return_dict):
    """Concatenate components in insertion order into a float32 state vector."""
    state = np.concatenate(list(components.values())).astype(np.float32)
    return (state, components) if return_dict else state


def get_disassemble_state(env, return_dict=True):
    """Extract nut and peg state, optionally returning its ordered components."""
    task_env = env.unwrapped
    data = task_env.data
    components = _get_base_components(task_env)

    hand_pos = _as_vec(task_env.get_endeff_pos(), 3)
    target_pos = _as_vec(task_env._target_pos, 3)
    obj_pos = np.asarray(task_env._get_pos_objects(), dtype=np.float64).ravel()
    obj_quat = np.asarray(task_env._get_quat_objects(), dtype=np.float64).ravel()

    nut_pos = data.xpos[DISASSEMBLE_NUT_BODY_ID].copy()
    nut_quat = _as_vec(data.xquat[DISASSEMBLE_NUT_BODY_ID], 4)
    nut_vel = _as_vec(data.cvel[DISASSEMBLE_NUT_BODY_ID], 6)
    assembly_peg_pos = data.xpos[DISASSEMBLE_ASSEMBLY_PEG_BODY_ID].copy()
    peg_pos = data.xpos[DISASSEMBLE_PEG_BODY_ID].copy()

    components.update(
        {
            "hand_pos": hand_pos,
            "target_pos": target_pos,
            "obj_pos": obj_pos,
            "obj_quat": obj_quat,
            "round_nut_pos": nut_pos,
            "round_nut_quat": nut_quat,
            "round_nut_vel": nut_vel,
            "asmbly_peg_pos": assembly_peg_pos,
            "peg_pos": peg_pos,
            "hand_to_nut": nut_pos - hand_pos,
            "nut_to_peg": peg_pos - nut_pos,
            "nut_to_target": target_pos - nut_pos,
        }
    )
    return _pack_state(components, return_dict)


def get_soccer_state(env, return_dict=True):
    """Extract ball and goal state, optionally returning its ordered components."""
    task_env = env.unwrapped
    data = task_env.data
    components = _get_base_components(task_env)

    hand_pos = _as_vec(task_env.get_endeff_pos(), 3)
    target_pos = _as_vec(task_env._target_pos, 3)
    obj_pos = np.asarray(task_env._get_pos_objects(), dtype=np.float64).ravel()
    obj_quat = np.asarray(task_env._get_quat_objects(), dtype=np.float64).ravel()

    ball_pos = data.xpos[SOCCER_BALL_BODY_ID].copy()
    ball_quat = _as_vec(data.xquat[SOCCER_BALL_BODY_ID], 4)
    ball_vel = _as_vec(data.cvel[SOCCER_BALL_BODY_ID], 6)
    second_ball_pos = data.xpos[SOCCER_SECOND_BALL_BODY_ID].copy()
    goal_pos = data.xpos[SOCCER_GOAL_BODY_ID].copy()
    goal_marker_pos = data.xpos[SOCCER_GOAL_MARKER_BODY_ID].copy()

    assert np.allclose(goal_pos, goal_marker_pos), (
        "Goal body and marker positions differ."
    )
    assert np.allclose(goal_pos, target_pos), "Goal and target positions differ."
    assert np.allclose(second_ball_pos, ball_pos), "Soccer ball body positions differ."

    components.update(
        {
            "hand_pos": hand_pos,
            "target_pos": target_pos,
            "obj_pos": obj_pos,
            "obj_quat": obj_quat,
            "soccer_ball_pos": ball_pos,
            "soccer_ball_quat": ball_quat,
            "soccer_ball_vel": ball_vel,
            "goal_whole_pos": goal_pos,
            "hand_to_ball": ball_pos - hand_pos,
            "ball_to_goal": goal_pos - ball_pos,
            "hand_to_goal": goal_pos - hand_pos,
        }
    )
    return _pack_state(components, return_dict)


def get_basketball_state(env, return_dict=False):
    """Extract ball and basket state, optionally returning its ordered components."""
    task_env = env.unwrapped
    data = task_env.data
    components = _get_base_components(task_env)

    hand_pos = _as_vec(task_env.get_endeff_pos(), 3)
    target_pos = _as_vec(task_env._target_pos, 3)
    obj_pos = np.asarray(task_env._get_pos_objects(), dtype=np.float64).ravel()
    obj_quat = np.asarray(task_env._get_quat_objects(), dtype=np.float64).ravel()

    ball_pos = data.xpos[BASKETBALL_BODY_ID].copy()
    ball_quat = _as_vec(data.xquat[BASKETBALL_BODY_ID], 4)
    ball_vel = _as_vec(data.cvel[BASKETBALL_BODY_ID], 6)
    basket_pos = data.xpos[BASKETBALL_GOAL_BODY_ID].copy()
    hoop_pos = data.xpos[BASKETBALL_HOOP_BODY_ID].copy()
    backboard_link_pos = data.xpos[BASKETBALL_BACKBOARD_LINK_BODY_ID].copy()
    hoop_link_pos = data.xpos[BASKETBALL_HOOP_LINK_BODY_ID].copy()

    assert np.allclose(hoop_pos, basket_pos), "Hoop and basket goal positions differ."
    assert np.allclose(hoop_pos, backboard_link_pos), (
        "Hoop and backboard positions differ."
    )

    components.update(
        {
            "hand_pos": hand_pos,
            "target_pos": target_pos,
            "obj_pos": obj_pos,
            "obj_quat": obj_quat,
            "basketball_pos": ball_pos,
            "basketball_quat": ball_quat,
            "basketball_vel": ball_vel,
            "basket_goal_pos": basket_pos,
            "hooplink_pos": hoop_link_pos,
            "hand_to_ball": ball_pos - hand_pos,
            "ball_to_basket": basket_pos - ball_pos,
            "ball_to_target": target_pos - ball_pos,
            "hand_to_basket": basket_pos - hand_pos,
        }
    )
    return _pack_state(components, return_dict)


def get_hand_insert_state(env, return_dict=True):
    """Extract insertion-object state, optionally returning its ordered components."""
    task_env = env.unwrapped
    data = task_env.data
    components = _get_base_components(task_env)

    hand_pos = _as_vec(task_env.get_endeff_pos(), 3)
    target_pos = _as_vec(task_env._target_pos, 3)
    obj_pos = np.asarray(task_env._get_pos_objects(), dtype=np.float64).ravel()
    obj_quat = np.asarray(task_env._get_quat_objects(), dtype=np.float64).ravel()
    obj_vel = _as_vec(data.cvel[HAND_INSERT_OBJECT_BODY_ID], 6)

    components.update(
        {
            "hand_pos": hand_pos,
            "target_pos": target_pos,
            "obj_quat": obj_quat,
            "obj_pos": obj_pos,
            "obj_vel": obj_vel,
            "hand_to_obj": obj_pos - hand_pos,
            "obj_to_target": target_pos - obj_pos,
        }
    )
    return _pack_state(components, return_dict)
