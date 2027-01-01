"""侧别能力的后续回归：严格校验 side、按侧别区间、按侧别隔离 DTW 模板。"""
import json
import math
import time

import pytest

import alps_lite
import zitaishibie as zt

ACTION = "侧别区间测试动作"
STANDARD_POSE = {
    "joint_angles": {"shoulder": [80, 120]},
    "side_joint_angles": {"left": {"shoulder": [30, 60]}},
}
ANGLES = {"angle_left_shoulder": 100.0, "angle_right_shoulder": 100.0}
LM = [[0.5, 0.5, 0.0] for _ in range(33)]
SIDE_ERROR = "side 只能为 left 或 right"


@pytest.fixture
def side_standard():
    recommendation = {"times_per_set": 10, "sets": 3, "rhythm": "慢", "breath": "均匀"}
    zt._eval_std_cache[ACTION] = (
        ACTION, json.dumps(STANDARD_POSE), "{}", json.dumps(recommendation))
    zt._ACTION_STD[ACTION] = {"shoulder": 100.0}
    zt._ACTION_STD_BY_SIDE[ACTION] = {
        "left": {"shoulder": 45.0}, "right": {"shoulder": 100.0}}
    zt._ACTION_STD_BUILT = True
    return ACTION


def _feature_seq(phase, n=16, dim=294):
    """合成一段相邻帧有明显变化、可直接做 DTW 的特征序列。"""
    return [[round(math.sin(phase + i * 0.31 + k * 0.07), 6) for k in range(dim)] for i in range(n)]


def _set_session(session_id, seq):
    with zt.alps_seq_lock:
        zt._alps_sessions[session_id] = {
            "seq": [list(row) for row in seq], "feature": None, "last_seen": time.monotonic()}


def _action_request(standard_pose):
    return zt.ActionLibRequest(
        name="侧别测试动作", body_part="肩", disease_stage="测试", target_muscles="三角肌",
        standard_points="测试", contraindications="无", standard_pose=json.dumps(standard_pose),
        error_pose="{}", recommendation="{}", difficulty=1)


def test_side_specific_range_is_used_and_reported(side_standard):
    left = zt.evaluate_action_internal(side_standard, ANGLES, None, "left")
    left_item = left["joint_evaluate"][0]
    assert left["side_used"] == "左侧" and left["side_source"] == "user"
    assert left_item["current_angle"] == 100.0
    assert left_item["standard_range"] == "30-60度"
    assert left_item["range_source"] == "left"
    assert left_item["is_standard"] is False and left["overall_standard"] is False

    right = zt.evaluate_action_internal(side_standard, ANGLES, None, "right")
    right_item = right["joint_evaluate"][0]
    assert right["side_used"] == "右侧" and right["side_source"] == "user"
    assert right_item["standard_range"] == "80-120度"
    assert right_item["range_source"] == "default"
    assert right_item["is_standard"] is True and right["overall_standard"] is True


def test_unspecified_side_defaults_right_and_reports_basis(side_standard):
    result = zt.evaluate_action_internal(side_standard, ANGLES, None, None)
    assert result["side_used"] == "右侧" and result["side_source"] == "default"
    assert result["joint_evaluate"][0]["range_source"] == "default"


def test_action_name_side_wins_and_reports_action_name_basis():
    assert zt._resolve_side_with_source("左臂上举", "right") == ("left", "action_name")
    assert zt._resolve_side_with_source("右臂上举", "left") == ("right", "action_name")


@pytest.mark.parametrize("bad", ["middle", "LEFT", " left", 0])
def test_normalize_side_rejects_invalid_values(bad):
    with pytest.raises(ValueError, match="left"):
        zt._normalize_side(bad)


def test_normalize_side_allows_auto():
    assert zt._normalize_side(None) is None
    assert zt._normalize_side("") is None


def test_analyze_landmarks_rejects_invalid_side_without_updating_window(client):
    r = client.post("/api/pose/analyze_landmarks", json={
        "landmarks": LM, "side": "middle", "session_id": "s-invalid", "include_alps": False})
    assert r.json()["code"] == 400 and SIDE_ERROR in r.json()["message"]
    assert zt.latest_alps_seq == []
    assert zt._alps_snapshot("s-invalid") == (None, [])


def test_evaluate_rejects_invalid_side(client):
    r = client.post("/api/rehab/evaluate", json={
        "action_name": ACTION, "angle_data": ANGLES, "side": "middle"})
    assert r.json()["code"] == 400 and SIDE_ERROR in r.json()["message"]


@pytest.mark.parametrize("path", ["/api/pose/analyze_with_eval", "/api/pose/analyze_frame"])
def test_image_endpoints_reject_invalid_side(client, path):
    r = client.post(path, data={"action_name": ACTION, "side": "middle"},
                    files={"file": ("x.jpg", b"not-an-image", "image/jpeg")})
    assert r.json()["code"] == 400 and SIDE_ERROR in r.json()["message"]


def test_sequence_score_and_capture_ref_reject_invalid_side(client):
    r = client.post("/api/rehab/sequence_score", json={"side": "middle"})
    assert r.json()["code"] == 400 and SIDE_ERROR in r.json()["message"]
    r = client.post("/api/rehab/capture_ref", params={"action_name": ACTION, "side": "middle"})
    assert r.json()["code"] == 400 and SIDE_ERROR in r.json()["message"]


def test_validate_action_payload_accepts_side_ranges():
    assert zt._validate_action_payload(_action_request(STANDARD_POSE)) is None


@pytest.mark.parametrize("pose", [
    {"joint_angles": {"shoulder": [80, 120]}, "side_joint_angles": {"middle": {"shoulder": [1, 2]}}},
    {"joint_angles": {"shoulder": [80, 120]}, "side_joint_angles": {"left": {"elbow": [1, 2]}}},
    {"joint_angles": {"shoulder": [80, 120]}, "side_joint_angles": {"left": {"shoulder": [120, 80]}}},
    {"joint_angles": {"shoulder": [80, 120]}, "side_joint_angles": {"left": [1, 2]}},
    {"joint_angles": {"shoulder": [80]}},
])
def test_validate_action_payload_rejects_bad_side_ranges(pose):
    err = zt._validate_action_payload(_action_request(pose))
    assert err and ("区间" in err or "side_joint_angles" in err)


def test_build_action_standards_keeps_side_targets(db):
    db.push((ACTION, json.dumps(STANDARD_POSE)))
    zt._build_action_standards()
    assert zt._ACTION_STD[ACTION] == {"shoulder": 100.0}
    assert zt._ACTION_STD_BY_SIDE[ACTION]["left"] == {"shoulder": 45.0}
    assert zt._ACTION_STD_BY_SIDE[ACTION]["right"] == {"shoulder": 100.0}
    left = zt._alps_augment(ACTION, False, 80.0, None, None, side="left")
    right = zt._alps_augment(ACTION, False, 80.0, None, None, side="right")
    assert left["standard"] == {"shoulder": 45.0} and left["standard_side"] == "left"
    assert right["standard"] == {"shoulder": 100.0} and right["standard_side"] == "right"


def test_dtw_reference_templates_are_isolated_by_side(monkeypatch, tmp_path):
    monkeypatch.setattr(zt, "_REF_FILE", str(tmp_path / "refs.json"))
    user, action = "alice", "手臂上举"
    left_ref, right_ref, patient = _feature_seq(0.2), _feature_seq(1.9), _feature_seq(0.2)
    zt._REF_STORE[zt._ref_key(user, action, "left")] = left_ref
    zt._REF_STORE[zt._ref_key(user, action, "right")] = right_ref
    zt._ACTION_STD[action] = {"shoulder": 100.0}
    zt._ACTION_STD_BUILT = True
    _set_session("s-side", patient)

    left = zt._alps_augment(action, False, 80.0, user, "s-side", side="left")
    right = zt._alps_augment(action, False, 80.0, user, "s-side", side="right")
    seq = zt._downsample_seq(zt._trim_idle_frames([list(row) for row in patient]))
    expect_left = alps_lite.evaluate_segment(
        zt._downsample_seq(left_ref), seq, penalty=0.2, top_percent=0.3)["similarity"]
    expect_right = alps_lite.evaluate_segment(
        zt._downsample_seq(right_ref), seq, penalty=0.2, top_percent=0.3)["similarity"]
    assert left["temporal_similarity"] == pytest.approx(expect_left)
    assert right["temporal_similarity"] == pytest.approx(expect_right)
    assert left["temporal_similarity"] > right["temporal_similarity"]


def test_legacy_shared_template_is_not_used(monkeypatch, tmp_path):
    monkeypatch.setattr(zt, "_REF_FILE", str(tmp_path / "refs.json"))
    action, user = "手臂上举", "alice"
    seq = _feature_seq(0.2)
    zt._REF_STORE[f"{user}::{action}"] = seq           # 旧版无侧别 key
    zt._ACTION_STD[action] = {"shoulder": 100.0}
    zt._ACTION_STD_BUILT = True
    _set_session("s-legacy", seq)
    out = zt._alps_augment(action, False, 80.0, user, "s-legacy", side="left")
    assert out["temporal_similarity"] is None


def test_auto_reference_is_saved_per_side(monkeypatch, tmp_path):
    ref_file = tmp_path / "refs.json"
    monkeypatch.setattr(zt, "_REF_FILE", str(ref_file))
    action, user = "手臂上举", "alice"
    zt._ACTION_STD[action] = {"shoulder": 100.0}
    zt._ACTION_STD_BUILT = True
    _set_session("s-save", _feature_seq(0.2))

    out = zt._alps_augment(action, True, 95.0, user, "s-save", side="left")
    assert out["auto_ref_saved"] is True
    left_key = zt._ref_key(user, action, "left")
    right_key = zt._ref_key(user, action, "right")
    assert left_key in zt._REF_STORE and right_key not in zt._REF_STORE
    assert left_key in json.loads(ref_file.read_text(encoding="utf-8"))


def test_short_sequence_does_not_become_reference(monkeypatch, tmp_path):
    monkeypatch.setattr(zt, "_REF_FILE", str(tmp_path / "refs.json"))
    action, user = "手臂上举", "alice"
    zt._ACTION_STD[action] = {"shoulder": 100.0}
    zt._ACTION_STD_BUILT = True
    _set_session("s-short", _feature_seq(0.2, n=1))
    out = zt._alps_augment(action, True, 95.0, user, "s-short", side="left")
    assert out["auto_ref_saved"] is False
    assert zt._REF_STORE == {}


def test_sequence_score_reference_action_uses_selected_side(client, db):
    action, user = "手臂上举", "alice"
    left_ref, right_ref = _feature_seq(0.2), _feature_seq(1.9)
    zt._REF_STORE[zt._ref_key(user, action, "left")] = left_ref
    zt._REF_STORE[zt._ref_key(user, action, "right")] = right_ref
    _set_session("s-score", left_ref)
    db.push(("alice", None))
    headers = {"Authorization": "Bearer test-token"}

    left_resp = client.post("/api/rehab/sequence_score", headers=headers, json={
        "reference_action": action, "session_id": "s-score", "side": "left"}).json()
    right_resp = client.post("/api/rehab/sequence_score", headers=headers, json={
        "reference_action": action, "session_id": "s-score", "side": "right"}).json()
    assert left_resp["code"] == right_resp["code"] == 200
    assert left_resp["data"]["similarity"] > right_resp["data"]["similarity"]


def test_capture_ref_stores_only_the_selected_side(client, db, monkeypatch, tmp_path):
    ref_file = tmp_path / "refs.json"
    monkeypatch.setattr(zt, "_REF_FILE", str(ref_file))
    action, user = "手臂上举", "alice"
    _set_session("s-capture", _feature_seq(0.2))
    db.push(("alice", None))
    r = client.post("/api/rehab/capture_ref", headers={"Authorization": "Bearer test-token"},
                    params={"action_name": action, "session_id": "s-capture", "side": "left"})
    body = r.json()
    assert body["code"] == 200 and body["data"]["side_used"] == "左侧"
    assert zt._ref_key(user, action, "left") in zt._REF_STORE
    assert zt._ref_key(user, action, "right") not in zt._REF_STORE
    stored = json.loads(ref_file.read_text(encoding="utf-8"))
    assert list(stored) == [zt._ref_key(user, action, "left")]


def test_image_eval_uses_its_own_session_window(client, db, monkeypatch, side_standard):
    action, user = side_standard, "alice"
    ref = _feature_seq(0.2)
    zt._REF_STORE[zt._ref_key(user, action, "left")] = ref
    _set_session("img-session", ref)
    seen_sessions = []

    def fake_analyze(img, session_id=None):
        seen_sessions.append(session_id)
        return ANGLES

    monkeypatch.setattr(zt, "analyze_pose", fake_analyze)
    db.push(("alice", None))
    r = client.post(
        "/api/pose/analyze_with_eval", headers={"Authorization": "Bearer test-token"},
        data={"action_name": action, "side": "left", "session_id": "img-session"},
        files={"file": ("mock.jpg", b"fixture", "image/jpeg")},
    )
    body = r.json()
    assert body["code"] == 200
    assert seen_sessions == ["img-session"]
    assert body["data"]["side_used"] == "左侧"
    assert body["data"]["temporal_similarity"] is not None
    assert body["data"]["temporal_similarity"] > 0.99
    assert zt.latest_alps_seq == []        # 不再写入全局兼容窗口
