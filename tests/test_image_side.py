"""图片上传接口必须保留用户选择的评估侧别，动作名中的侧别优先。"""
import pytest

import zitaishibie as zt


@pytest.mark.parametrize(
    "action, side, expected_side, expected_angle",
    [
        ("肩关节前屈", "left", "左侧", 90),
        ("肩关节前屈", "right", "右侧", 50),
        ("肩关节前屈", None, "右侧", 50),
        ("右臂上举", "left", "右侧", 50),
        ("左臂上举", "right", "左侧", 90),
    ],
)
def test_image_eval_side(client, db, monkeypatch, action, side, expected_side, expected_angle):
    angles = {"angle_left_shoulder": 90, "angle_right_shoulder": 50}
    monkeypatch.setattr(zt, "analyze_pose", lambda img, session_id=None: angles)
    db.push((action, '{"joint_angles":{"shoulder":[80,120]}}', "{}", "{}"))
    form = {"action_name": action}
    if side is not None:
        form["side"] = side
    result = client.post(
        "/api/pose/analyze_with_eval",
        data=form,
        files={"file": ("mock.jpg", b"fixture", "image/jpeg")},
    ).json()
    assert result["code"] == 200
    assert result["data"]["side_used"] == expected_side
    assert result["data"]["joint_evaluate"][0]["current_angle"] == expected_angle
