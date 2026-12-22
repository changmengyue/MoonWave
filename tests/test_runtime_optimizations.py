"""实时窗口隔离、token 缓存、响应瘦身、静态资产与参考模板落盘等运行时优化测试。"""
import json

import pytest

import zitaishibie as zt

LM = [[0.5, 0.5, 0.0] for _ in range(33)]


def _moving_landmarks(t):
    """一帧肘部逐渐弯曲的 33 点，保证相邻帧特征有变化。"""
    lm = [list(p) for p in LM]
    lm[11] = [0.5, 0.30, 0.0]
    lm[13] = [0.5 + 0.02 * t, 0.45, 0.0]
    lm[15] = [0.5 + 0.05 * t, 0.60, 0.0]
    return lm


def _feed(zt_mod, frame, session_id):
    zt_mod._update_alps([zt_mod._LMK(*p) for p in frame], session_id)


def test_realtime_windows_are_isolated_by_session(client):
    assert client.post("/api/pose/analyze_landmarks", json={
        "landmarks": _moving_landmarks(1), "session_id": "tab-a", "include_alps": False,
    }).json()["code"] == 200
    for t in (2, 3, 4):
        r = client.post("/api/pose/analyze_landmarks", json={
            "landmarks": _moving_landmarks(t), "session_id": "tab-b", "include_alps": False,
        })
        assert r.json()["code"] == 200

    feat_a, seq_a = zt._alps_snapshot("tab-a")
    feat_b, seq_b = zt._alps_snapshot("tab-b")
    assert feat_a is not None and feat_b is not None
    assert len(seq_a) == 1 and len(seq_b) == 3
    # 带 session_id 的请求不再碰旧的全局窗口
    assert zt.latest_alps_seq == [] and zt.latest_alps_feature is None

    a = client.get("/api/pose/alps", params={"session_id": "tab-a"}).json()
    assert a["code"] == 200 and a["data"]["feature"] == seq_a[0]
    assert client.get("/api/pose/alps").json()["code"] == 404
    assert client.get("/api/pose/alps", params={"session_id": "tab-b"}).json()["code"] == 200
    assert client.get("/api/pose/alps", params={"session_id": "missing"}).json()["code"] == 404


def test_legacy_clients_without_session_keep_global_window(client):
    r = client.post("/api/pose/analyze_landmarks", json={"landmarks": LM})
    assert r.json()["code"] == 200
    assert "alps" in r.json()["data"]            # 默认响应形状保持兼容
    assert len(zt.latest_alps_seq) == 1
    assert zt.latest_alps_feature is not None
    assert client.get("/api/pose/alps").json()["code"] == 200


def test_session_store_is_bounded_and_lru(monkeypatch):
    monkeypatch.setattr(zt, "ALPS_MAX_SESSIONS", 2)
    _feed(zt, LM, "a")
    _feed(zt, LM, "b")
    zt._alps_snapshot("a")                        # 触摸 a → b 变成最久未用
    _feed(zt, LM, "c")
    assert zt._alps_snapshot("a")[0] is not None
    assert zt._alps_snapshot("b") == (None, [])
    assert zt._alps_snapshot("c")[0] is not None
    assert len(zt._alps_sessions) == 2


def test_token_lookup_is_cached_between_frames(client, db):
    db.push(("alice", None))
    headers = {"Authorization": "Bearer test-token"}
    for _ in range(5):
        r = client.get("/api/user/info", headers=headers)
        assert r.json()["code"] == 200 and r.json()["data"]["username"] == "alice"
    token_selects = [sql for sql in db.executed if "FROM user_tokens" in sql]
    assert len(token_selects) == 1                 # 后 4 次命中短 TTL 缓存，没有再查库


def test_rename_invalidates_token_cache(client, db):
    headers = {"Authorization": "Bearer test-token"}
    db.push(("alice", None))
    assert client.get("/api/user/info", headers=headers).json()["code"] == 200
    assert "test-token" in zt._token_cache

    db.push()                                      # 新用户名查重 → 不存在
    r = client.post("/api/user/update", json={"username": "bob"}, headers=headers)
    assert r.json()["code"] == 200
    assert zt._token_cache == {}

    db.push(("bob", None))                         # 缓存清掉后重新查库，拿到新用户名
    r = client.get("/api/user/info", headers=headers)
    assert r.json()["code"] == 200 and r.json()["data"]["username"] == "bob"


def test_sequence_score_downsamples_explicit_patient(client):
    frames = [_moving_landmarks(i) for i in range(120)]
    r = client.post("/api/rehab/sequence_score", json={"reference": frames, "patient": frames})
    body = r.json()
    assert body["code"] == 200, body
    assert body["data"]["n_ref"] <= zt.DTW_SEQ_CAP
    assert body["data"]["n_pat"] <= zt.DTW_SEQ_CAP
    assert body["data"]["n_ref"] == body["data"]["n_pat"] == zt.DTW_SEQ_CAP


def test_sequence_score_rejects_oversized_input(client):
    frames = [LM for _ in range(zt.MAX_SEQUENCE_FRAMES + 1)]
    r = client.post("/api/rehab/sequence_score", json={"reference": frames, "patient": [LM]})
    body = r.json()
    assert body["code"] == 400 and "最多" in body["message"]


@pytest.mark.parametrize("bad", ["NaN", "Infinity", "-Infinity"])
def test_analyze_landmarks_rejects_non_finite(client, bad):
    raw = '{"landmarks": [[' + bad + ', 0.5, 0.0]' + ', [0.5, 0.5, 0.0]' * 32 + ']}'
    r = client.post("/api/pose/analyze_landmarks", content=raw,
                    headers={"Content-Type": "application/json"})
    assert r.status_code == 200
    assert r.json()["code"] == 400


def test_include_alps_false_omits_duplicate_feature_vectors(client):
    action = "轻量响应测试动作"
    standard = {"joint_angles": {"elbow_flexion": [30, 150]}, "keypoints": {}}
    error = {"too_small": {"angle": "<30", "tip": "屈肘不足"}}
    rec = {"times_per_set": 10, "sets": 3, "rhythm": "慢", "breath": "均匀"}
    zt._eval_std_cache[action] = (
        action, json.dumps(standard, ensure_ascii=False),
        json.dumps(error, ensure_ascii=False), json.dumps(rec, ensure_ascii=False),
    )
    zt._ACTION_STD[action] = {"elbow_flexion": 90.0}
    zt._ACTION_STD_BUILT = True
    payload = {"landmarks": _moving_landmarks(2), "action_name": action}
    identity = {"Accept-Encoding": "identity"}

    full = client.post("/api/pose/analyze_landmarks",
                       json=dict(payload, session_id="full", include_alps=True), headers=identity)
    light = client.post("/api/pose/analyze_landmarks",
                        json=dict(payload, session_id="light", include_alps=False), headers=identity)
    full_body, light_body = full.json(), light.json()
    assert full_body["code"] == light_body["code"] == 200
    assert full_body["data"]["alps"] and full_body["data"]["eval"]["alps"]
    assert "alps" not in light_body["data"] and "alps" not in light_body["data"]["eval"]
    assert light_body["data"]["eval"]["score"] == full_body["data"]["eval"]["score"]
    assert len(light.content) < len(full.content) / 2


def test_gzip_for_html_and_api_but_not_binary_assets(client):
    html = client.get("/", headers={"Accept-Encoding": "gzip"})
    assert html.status_code == 200
    assert html.headers.get("content-encoding") == "gzip"
    assert "<!DOCTYPE html>" in html.text

    api = client.post("/api/pose/analyze_landmarks", json={"landmarks": LM},
                      headers={"Accept-Encoding": "gzip"})
    assert api.json()["code"] == 200
    assert api.headers.get("content-encoding") == "gzip"

    plain = client.post("/api/pose/analyze_landmarks", json={"landmarks": LM},
                        headers={"Accept-Encoding": "identity"})
    assert plain.headers.get("content-encoding") is None

    js = client.get("/mediapipe/vision_bundle.mjs", headers={"Accept-Encoding": "gzip"})
    assert js.status_code == 200 and "javascript" in js.headers["content-type"]
    assert js.headers.get("content-encoding") == "identity"     # wasm/js 不再被无谓 gzip
    logo = client.get("/logo1.jpg", headers={"Accept-Encoding": "gzip"})
    assert logo.status_code == 200 and logo.headers.get("content-encoding") == "identity"


def test_mediapipe_assets_are_served_with_correct_mime(client):
    js = client.get("/mediapipe/vision_bundle.mjs")
    assert js.status_code == 200 and "javascript" in js.headers["content-type"]
    wasm = client.get("/mediapipe/vision_wasm_internal.wasm")
    assert wasm.status_code == 200 and wasm.headers["content-type"].split(";")[0] == "application/wasm"
    assert len(wasm.content) > 1_000_000
    model = client.get("/mediapipe/pose_landmarker_lite.task")
    assert model.status_code == 200
    assert model.headers["content-type"].split(";")[0] == "application/octet-stream"
    assert len(model.content) > 1_000_000
    for bad in ("nope.wasm", "../requirements.txt", "..%2Frequirements.txt"):
        assert client.get(f"/mediapipe/{bad}").status_code == 404


def test_refs_are_written_atomically(monkeypatch, tmp_path):
    target = tmp_path / "refs.json"
    monkeypatch.setattr(zt, "_REF_FILE", str(target))
    zt._REF_STORE["alice::动作"] = [[0.1, 0.2, 0.3]]
    zt._save_refs()
    assert json.loads(target.read_text(encoding="utf-8")) == {"alice::动作": [[0.1, 0.2, 0.3]]}
    assert [p.name for p in tmp_path.iterdir()] == ["refs.json"]   # 临时文件已原子替换掉
