"""Bounded commands for the opt-in RoboTwin simulator tool interface."""

TOOL_PROMPT = """
You may also call one tool instead of continuing with the policy. Use tools
only when the images show that a specific corrective motion is useful:
{"action":"tool","tool":{"name":"set_gripper","arm":"left","position":"close"}}
{"action":"tool","tool":{"name":"move_tcp","arm":"right","axis":"z","centimeters":2}}
Use arm left or right. Gripper position must be open or close. For move_tcp,
use world axis x, y or z (z is up), with signed centimeters -4, -2, 2 or 4.
A tool is a single movement, not proof of grasp, placement or task success.
Keep the current subgoal and review the outcome at the next progress check.
"""


# Editable guidance used by file-based harnesses; the JSON schema itself is
# always supplied by ``vlm_orchestrator.harness.TOOL_CONTRACT``.
TOOL_GUIDANCE = """
You may call one tool instead of continuing with the policy. Use a tool only
when the images show that a specific corrective motion is useful. Keep the
current subgoal and review the outcome at the next progress check.
"""


def validate_tool(value: object) -> dict | None:
    if not isinstance(value, dict) or value.get("arm") not in ("left", "right"):
        return None
    name, arm = value.get("name"), value["arm"]
    if name == "set_gripper" and value.get("position") in ("open", "close"):
        return {"name": name, "arm": arm, "position": value["position"]}
    if name == "move_tcp":
        axis, distance = value.get("axis"), value.get("centimeters")
        if axis in ("x", "y", "z") and type(distance) is int and distance in (-4, -2, 2, 4):
            return {"name": name, "arm": arm, "axis": axis, "centimeters": distance}
    return None
