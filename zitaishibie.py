# zitaishibie.py
# 运动康复智能指导系统后端
# 运行命令：python zitaishibie.py
#
# 说明: 服务端摄像头/MJPEG 视频流链路已移除(前端改为浏览器本地 getUserMedia
# + MediaPipe 姿态估计, 回退为逐帧上传), 静态文件改为白名单方式提供。

# ========== 导入模块 ==========
from fastapi import FastAPI, File, UploadFile, Form, Request
from fastapi.responses import FileResponse, JSONResponse
from fastapi.concurrency import run_in_threadpool
from fastapi.middleware.cors import CORSMiddleware
from starlette.middleware.gzip import GZipMiddleware
from pydantic import BaseModel
from typing import Dict
import numpy as np
import pymysql
from datetime import datetime, timedelta
from collections import OrderedDict
from contextlib import asynccontextmanager
import uuid
import hashlib
import hmac
import json
import math
import os
import re
import time
import alps_lite
from threading import Lock, RLock
import uvicorn
import threading
import webbrowser

BASE_DIR = os.path.dirname(os.path.abspath(__file__))


@asynccontextmanager
async def _lifespan(_app):
    # 启动时只做数据库与方案校验；cv2 / mediapipe 改为首次用到时再加载。
    init_db()
    _validate_protocol_refs()
    yield


# ========== FastAPI 应用初始化 ==========
app = FastAPI(title="运动康复智能指导系统后端", lifespan=_lifespan)

# 认证走 Authorization 头而非 Cookie, 不需要 credentials
# CORS 来源: 默认 "*" 便于本地开发。生产环境请用环境变量收紧为实际域名, 例如:
#   CORS_ALLOW_ORIGINS="https://your-domain.example,https://www.your-domain.example"
_cors_env = os.getenv("CORS_ALLOW_ORIGINS", "*").strip()
_cors_origins = ["*"] if _cors_env in ("", "*") else [o.strip() for o in _cors_env.split(",") if o.strip()]
app.add_middleware(
    CORSMiddleware,
    allow_origins=_cors_origins,
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)
# 压缩 JSON 与 HTML；/mediapipe 的 wasm/模型等二进制响应显式带
# Content-Encoding: identity，不会被无用压缩。
app.add_middleware(GZipMiddleware, minimum_size=1024, compresslevel=5)

from talma_lite_api import router as talma_router
app.include_router(talma_router)

# ========== Pydantic 模型 ==========
class EvaluateRequest(BaseModel):
    action_name: str
    angle_data: Dict[str, float]
    side: str = None   # 无侧别动作的评估侧别(left/right), 缺省自动

class UserAuthRequest(BaseModel):
    username: str
    password: str

class UserUpdateRequest(BaseModel):
    username: str = None
    avatar: str = None

class SaveRecordRequest(BaseModel):
    action: str
    score: float
    detail: dict = None   # 关节数值/时序相似度等明细(可选)

class ActionLibRequest(BaseModel):
    name: str
    body_part: str
    disease_stage: str
    target_muscles: str
    standard_points: str
    contraindications: str
    standard_pose: str
    error_pose: str
    recommendation: str
    difficulty: int
    reference_source: str = None   # 标准来源/审核人(选填, 用于标注阈值出处)

class SequenceScoreRequest(BaseModel):
    reference: list = None          # 参考(标准/教练) landmark 序列
    reference_action: str = None    # 或给定动作名, 自动读取当前用户已保存模板
    patient: list = None            # 患者序列(可选; 缺省用实时滚动窗口)
    use_rolling: bool = True
    penalty: float = 0.2
    top_percent: float = 0.3
    session_id: str = None
    side: str = None                # 无左右之分的动作所选的患侧(left/right)

# ========== OpenCV / MediaPipe: 延迟加载 ==========
# 主路径 A′ 由浏览器做姿态估计，服务器根本不需要 cv2/mediapipe。把这两个
# 重依赖（以及 mediapipe Pose 模型）推迟到真正走到图片/回退接口时再加载，
# 可以缩短启动时间、在只走主路径时不占这部分内存。
_cv2_module = None
_pose_engine = None
_cv2_lock = Lock()
_pose_init_lock = Lock()
pose_lock = Lock()   # MediaPipe 单例并发保护(图片/逐帧接口共享)


def _get_cv2():
    global _cv2_module
    if _cv2_module is None:
        with _cv2_lock:
            if _cv2_module is None:
                import cv2
                _cv2_module = cv2
    return _cv2_module


def _get_pose_engine():
    global _pose_engine
    if _pose_engine is None:
        with _pose_init_lock:
            if _pose_engine is None:
                # TALMA: headless 服务器强制 CPU, 避免无 GPU 环境 GL/EGL 崩溃
                os.environ.setdefault('MEDIAPIPE_DISABLE_GPU', '1')
                import mediapipe as mp
                _pose_engine = mp.solutions.pose.Pose(
                    static_image_mode=False,
                    model_complexity=0,          # 0=最快档(已内置lite模型)
                    min_detection_confidence=0.5,
                    min_tracking_confidence=0.5
                )
    return _pose_engine

# ========== 全局变量 ==========
# ========== TALMA-on-ALPS 轻量版: 实时 ALPS 特征缓存 ==========
latest_alps_seq = []            # 无 session_id 的旧客户端（兼容路径）
latest_alps_feature = None      # 无 session_id 的旧客户端（兼容路径）
alps_seq_lock = Lock()
ALPS_SEQ_LEN = 120              # 滚动窗口帧数(约 4 秒 @30fps)
DTW_SEQ_CAP = 40                # DTW 对齐前降采样上限帧数(40x40 代替 120x120, 约10倍提速)
MIN_TEMPLATE_FRAMES = 5         # 参考模板至少要有这么多帧，单张图片/偶发一帧不配当模板
MAX_SEQUENCE_FRAMES = 600       # 单次请求的原始序列上限，防止超大 JSON 拖垮服务
ALPS_SESSION_TTL = float(os.getenv("ALPS_SESSION_TTL_SECONDS", "300"))
ALPS_MAX_SESSIONS = max(1, int(os.getenv("ALPS_MAX_SESSIONS", "32")))
_ALPS_SESSION_MAX_ID_LEN = 64
_alps_sessions = OrderedDict()  # session_id -> {"seq", "feature", "last_seen"}


def _clean_session_id(value):
    """前端每次启动摄像头生成的会话 id；无效/过长时退回旧的无会话路径。"""
    if isinstance(value, str):
        value = value.strip()
        if 0 < len(value) <= _ALPS_SESSION_MAX_ID_LEN:
            return value
    return None


def _purge_alps_sessions_locked(now):
    if ALPS_SESSION_TTL <= 0:
        return
    expired = [sid for sid, state in _alps_sessions.items()
               if now - state["last_seen"] > ALPS_SESSION_TTL]
    for sid in expired:
        del _alps_sessions[sid]


def _alps_snapshot(session_id=None):
    """取 (最新 ALPS 特征, 滚动窗口副本)。有 session_id 时只读该会话自己的窗口。"""
    sid = _clean_session_id(session_id)
    with alps_seq_lock:
        if not sid:
            return latest_alps_feature, list(latest_alps_seq)
        state = _alps_sessions.get(sid)
        if state is None:
            return None, []
        state["last_seen"] = time.monotonic()
        _alps_sessions.move_to_end(sid)
        return state["feature"], list(state["seq"])


def _downsample_seq(seq, cap=DTW_SEQ_CAP):
    """等间隔降采样到最多 cap 帧, 控制 DTW 计算量。"""
    if not seq or len(seq) <= cap:
        return list(seq or [])
    step = -(-len(seq) // cap)   # 向上取整, 保证采样后不超过 cap
    return seq[::step]


def _trim_idle_frames(seq, min_len=5, thr=0.005):
    """剔除滚动窗口首尾的静止(空闲)帧。

    滚动窗口固定 120 帧, 动作前后往往是静止站立, 直接做 DTW 会让
    时序相似度系统性偏高(静止帧互相"白送"相似度)。此处按相邻帧特征
    变化找出有运动的区段, 只保留首尾运动帧之间的部分; 运动过少则
    原样返回。"""
    if not seq or len(seq) <= min_len:
        return list(seq or [])
    try:
        arr = np.asarray(seq, dtype=np.float64)
        diff = arr[1:] - arr[:-1]
        deltas = np.empty(len(seq), dtype=np.float64)
        deltas[0] = 0.0
        deltas[1:] = np.sqrt(np.einsum("ij,ij->i", diff, diff))
        deltas = deltas.tolist()
    except Exception:
        def _delta(a, b):
            return math.sqrt(sum((x - y) ** 2 for x, y in zip(a, b)))
        deltas = [0.0] + [_delta(seq[i], seq[i - 1]) for i in range(1, len(seq))]
    moving = [i for i, d in enumerate(deltas) if d > thr]
    if len(moving) < min_len:
        return list(seq)
    start = max(min(moving) - 1, 0)
    end = min(max(moving) + 1, len(seq) - 1)
    trimmed = seq[start:end + 1]
    return trimmed if len(trimmed) >= min_len else list(seq)


VALID_SIDES = ("left", "right")
SIDE_VALIDATION_MESSAGE = "side 只能为 left 或 right"


def _normalize_side(side):
    """空值表示“自动”；其余只接受 left/right，非法值直接拒绝而不是默认右侧。"""
    if side is None or side == "":
        return None
    if not isinstance(side, str) or side not in VALID_SIDES:
        raise ValueError(SIDE_VALIDATION_MESSAGE)
    return side


def _resolve_side_with_source(action_name: str, side: str = None):
    """返回 (最终侧别, 依据)：动作名 > 用户选择 > 历史默认右侧。"""
    side = _normalize_side(side)
    if "左" in action_name:
        return "left", "action_name"
    if "右" in action_name:
        return "right", "action_name"
    if side is not None:
        return side, "user"
    return "right", "default"


def _resolve_side(action_name: str, side: str = None) -> str:
    return _resolve_side_with_source(action_name, side)[0]


def _joint_ranges_for_side(standard_pose, side):
    """统一区间为底；side_joint_angles[side] 覆盖对应关节，返回依据用于回显。"""
    generic = standard_pose.get("joint_angles") or {}
    if not isinstance(generic, dict):
        return []
    overrides = standard_pose.get("side_joint_angles") or {}
    selected = overrides.get(side) if isinstance(overrides, dict) else None
    if not isinstance(selected, dict):
        selected = {}
    return [(joint, selected[joint] if joint in selected else standard_range,
             side if joint in selected else "default")
            for joint, standard_range in generic.items()]


def _update_alps(landmarks, session_id=None):
    """把当前帧 MediaPipe landmark 的 ALPS 特征写入该会话自己的滚动缓存。"""
    global latest_alps_feature
    try:
        pts = [(float(lm.x), float(lm.y), float(lm.z)) for lm in landmarks]
        feat = alps_lite.compute_alps_feature(pts)
        sid = _clean_session_id(session_id)
        now = time.monotonic()
        with alps_seq_lock:
            if not sid:
                # 旧客户端没有 session_id，保持原来的全局滚动行为。
                latest_alps_feature = feat
                latest_alps_seq.append(feat["feature"])
                if len(latest_alps_seq) > ALPS_SEQ_LEN:
                    del latest_alps_seq[: len(latest_alps_seq) - ALPS_SEQ_LEN]
                return
            state = _alps_sessions.get(sid)
            if state is None:
                _purge_alps_sessions_locked(now)
                while len(_alps_sessions) >= ALPS_MAX_SESSIONS:
                    _alps_sessions.popitem(last=False)   # 淘汰最久未用的会话
                state = {"seq": [], "feature": None, "last_seen": now}
                _alps_sessions[sid] = state
            else:
                _alps_sessions.move_to_end(sid)
            state["feature"] = feat
            state["seq"].append(feat["feature"])
            if len(state["seq"]) > ALPS_SEQ_LEN:
                del state["seq"][: len(state["seq"]) - ALPS_SEQ_LEN]
            state["last_seen"] = now
    except Exception:
        pass


# 数据库连接: 全部通过环境变量配置(切勿把真实密码写进代码或提交到仓库)
DB_CONFIG = {
    'host': os.getenv('DB_HOST', 'localhost'),
    'user': os.getenv('DB_USER', 'rehab_user'),
    'password': os.getenv('DB_PASS', ''),            # 由环境变量 DB_PASS 提供
    'database': os.getenv('DB_NAME', 'rehab_db'),
    'charset': 'utf8mb4',
    'port': int(os.getenv('DB_PORT', '3306')),
    'autocommit': True
}

def get_db_connection():
    return pymysql.connect(**DB_CONFIG)


# ========== 认证: token 落库 + 7 天过期 ==========
TOKEN_TTL_DAYS = 7
PASSWORD_HASH_ITERATIONS = max(10000, int(os.getenv("PASSWORD_HASH_ITERATIONS", "600000")))
# 实时评估约 15 帧/秒，每帧都开连接查一次 token 表是热路径上最大的无谓数据库
# 往返。短 TTL 缓存(默认 30 秒)把查询降到约 2 次/分钟；过期时间仍逐次校验，
# 改用户名时立即清空缓存。设 TOKEN_CACHE_SECONDS=0 可完全关闭缓存。
TOKEN_CACHE_SECONDS = max(0.0, float(os.getenv("TOKEN_CACHE_SECONDS", "30")))
_token_cache = {}      # token -> (cached_until_monotonic, expires_at_datetime|None, username)
_token_cache_lock = Lock()


def _invalidate_token_cache():
    with _token_cache_lock:
        _token_cache.clear()

def hash_password(password: str, salt: str = None) -> str:
    """PBKDF2-HMAC-SHA256 慢哈希。旧版 sha256(salt+password) 仍可校验，登录成功后自动升级。"""
    salt_text = salt or uuid.uuid4().hex
    digest = hashlib.pbkdf2_hmac(
        "sha256", password.encode("utf-8"), salt_text.encode("utf-8"), PASSWORD_HASH_ITERATIONS)
    return f"pbkdf2_sha256${PASSWORD_HASH_ITERATIONS}${salt_text}${digest.hex()}"

def verify_password(password: str, stored: str) -> bool:
    try:
        if stored.startswith("pbkdf2_sha256$"):
            _, iterations, salt_text, expected = stored.split("$", 3)
            digest = hashlib.pbkdf2_hmac(
                "sha256", password.encode("utf-8"), salt_text.encode("utf-8"), int(iterations))
            return hmac.compare_digest(digest.hex(), expected)
        salt, stored_hash = stored.split('$', 1)
        # 仅用于校验旧账号；校验成功后 _needs_password_rehash 会立即升级为 PBKDF2。
        # codeql[py/weak-sensitive-data-hashing]
        legacy = hashlib.sha256((salt + password).encode('utf-8')).hexdigest()  # codeql[py/weak-sensitive-data-hashing]
        return hmac.compare_digest(legacy, stored_hash)
    except Exception:
        return False


def _needs_password_rehash(stored: str) -> bool:
    if not stored.startswith("pbkdf2_sha256$"):
        return True
    try:
        return int(stored.split("$", 3)[1]) < PASSWORD_HASH_ITERATIONS
    except Exception:
        return True

def create_token(username: str) -> str:
    token = uuid.uuid4().hex
    try:
        conn = get_db_connection()
        c = conn.cursor()
        expires_at = (datetime.now() + timedelta(days=TOKEN_TTL_DAYS)).strftime("%Y-%m-%d %H:%M:%S")
        c.execute("REPLACE INTO user_tokens (token, username, created_at, expires_at) VALUES (%s, %s, %s, %s)",
                  (token, username, datetime.now().strftime("%Y-%m-%d %H:%M:%S"), expires_at))
        conn.close()
    except Exception as e:
        print(f"保存 token 失败：{e}")
    return token

def get_username_by_token(token: str):
    if not token:
        return None
    now_mono = time.monotonic()
    now_dt = datetime.now()
    if TOKEN_CACHE_SECONDS > 0:
        with _token_cache_lock:
            entry = _token_cache.get(token)
            if entry is not None:
                cached_until, cached_expiry, cached_username = entry
                if cached_until > now_mono and (cached_expiry is None or cached_expiry > now_dt):
                    return cached_username
                _token_cache.pop(token, None)
    try:
        conn = get_db_connection()
        c = conn.cursor()
        c.execute("SELECT username, expires_at FROM user_tokens WHERE token = %s", (token,))
        row = c.fetchone()
        if not row:
            conn.close()
            return None
        username, expires_at = row[0], row[1]
        # 旧数据无过期时间视为有效; 已过期则删除并拒绝
        expiry_dt = None
        if expires_at:
            try:
                expiry_dt = datetime.strptime(str(expires_at), "%Y-%m-%d %H:%M:%S")
                if expiry_dt < now_dt:
                    c.execute("DELETE FROM user_tokens WHERE token = %s", (token,))
                    conn.close()
                    return None
            except Exception:
                expiry_dt = None
        conn.close()
        if TOKEN_CACHE_SECONDS > 0:
            with _token_cache_lock:
                _token_cache[token] = (time.monotonic() + TOKEN_CACHE_SECONDS, expiry_dt, username)
        return username
    except Exception as e:
        print(f"查询 token 失败：{e}")
        return None

def parse_authorization(request: Request):
    auth_value = request.headers.get('authorization') or request.headers.get('Authorization')
    if not auth_value:
        return None
    auth_value = auth_value.strip()
    if auth_value.lower().startswith('bearer '):
        return auth_value[7:].strip()
    return auth_value

def get_current_user(request: Request):
    token = parse_authorization(request)
    return get_username_by_token(token) if token else None

# ========== 角度计算函数 ==========
def calc_angle(a, b, c):
    ba = (a[0] - b[0], a[1] - b[1])
    bc = (c[0] - b[0], c[1] - b[1])
    cosine_angle = (ba[0]*bc[0] + ba[1]*bc[1]) / (math.hypot(*ba) * math.hypot(*bc) + 1e-6)
    cosine_angle = max(min(cosine_angle, 1.0), -1.0)
    angle = math.acos(cosine_angle)
    return math.degrees(angle)

# ========== 数据库初始化 ==========
def _ensure_column(c, table: str, column: str, ddl: str):
    """补列(兼容 MySQL/MariaDB): information_schema 判断列是否存在, 缺失再 ALTER。"""
    c.execute(
        "SELECT COUNT(*) FROM information_schema.COLUMNS "
        "WHERE TABLE_SCHEMA = DATABASE() AND TABLE_NAME = %s AND COLUMN_NAME = %s",
        (table, column))
    if c.fetchone()[0] == 0:
        c.execute(f"ALTER TABLE `{table}` ADD COLUMN `{column}` {ddl}")


def init_db():
    conn = get_db_connection()
    c = conn.cursor()

    c.execute('''CREATE TABLE IF NOT EXISTS records
                 (`user` VARCHAR(255), action VARCHAR(255), score DOUBLE, time VARCHAR(255), detail MEDIUMTEXT)''')

    c.execute('''CREATE TABLE IF NOT EXISTS users
                 (id INT AUTO_INCREMENT PRIMARY KEY,
                  username VARCHAR(255) NOT NULL UNIQUE,
                  password_hash VARCHAR(255) NOT NULL,
                  created_at VARCHAR(255) NOT NULL,
                  avatar MEDIUMTEXT)''')
    # 兼容已存在的旧表: 补 avatar / expires_at / detail 列
    try:
        _ensure_column(c, 'users', 'avatar', 'MEDIUMTEXT')
        _ensure_column(c, 'user_tokens', 'expires_at', 'VARCHAR(255)')
        _ensure_column(c, 'records', 'detail', 'MEDIUMTEXT')
        _ensure_column(c, 'rehab_action_lib', 'reference_source', 'VARCHAR(255)')
    except Exception as e:
        print(f"补列跳过: {e}")

    c.execute('''CREATE TABLE IF NOT EXISTS user_tokens
                 (token VARCHAR(64) PRIMARY KEY,
                  username VARCHAR(255) NOT NULL,
                  created_at VARCHAR(255) NOT NULL,
                  expires_at VARCHAR(255))''')

    c.execute('''CREATE TABLE IF NOT EXISTS rehab_action_lib
                 (id VARCHAR(36) PRIMARY KEY,
                  name VARCHAR(255) NOT NULL UNIQUE,
                  body_part VARCHAR(255) NOT NULL,
                  disease_stage VARCHAR(255) NOT NULL,
                  target_muscles TEXT NOT NULL,
                  standard_points TEXT NOT NULL,
                  contraindications TEXT NOT NULL,
                  standard_pose TEXT NOT NULL,
                  error_pose TEXT NOT NULL,
                  recommendation TEXT NOT NULL,
                  difficulty INT NOT NULL,
                  create_time VARCHAR(255) NOT NULL,
                  reference_source VARCHAR(255))''')

    default_actions = []

    arm_lift_id = str(uuid.uuid4())
    arm_lift_standard_pose = {
        "joint_angles": {"elbow": [30, 160], "shoulder": [20, 140]},
        "keypoints": {"shoulder": [11, 13], "elbow": [13, 15], "wrist": [15]}
    }
    arm_lift_error_pose = {
        "elbow_too_high": {"angle": ">160", "tip": "手臂不要抬过高，避免肩关节拉伤"},
        "elbow_too_low": {"angle": "<30", "tip": "手臂抬升不足，达不到康复效果"}
    }
    arm_lift_recommendation = {
        "times_per_set": 15, "sets": 3,
        "rhythm": "2秒上举，1秒停留，2秒放下",
        "breath": "上举呼气，放下吸气"
    }
    default_actions.append((
        arm_lift_id, "手臂上举", "肩", "肩周炎/肩关节术后恢复期（1-3个月）",
        "三角肌、斜方肌、肱二头肌",
        "1. 身体直立，双脚与肩同宽；2. 手臂缓慢上举，肘部微屈；3. 举至最高点停留1秒；4. 缓慢放下",
        "1. 肩关节脱位史禁用；2. 急性肩周炎发作期禁用",
        json.dumps(arm_lift_standard_pose, ensure_ascii=False),
        json.dumps(arm_lift_error_pose, ensure_ascii=False),
        json.dumps(arm_lift_recommendation, ensure_ascii=False),
        2, datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    ))

    knee_bend_id = str(uuid.uuid4())
    knee_bend_standard_pose = {
        "joint_angles": {"knee": [70, 120], "hip": [60, 100]},
        "keypoints": {"hip": [23], "knee": [25], "ankle": [27]}
    }
    knee_bend_error_pose = {
        "knee_too_bent": {"angle": ">120", "tip": "膝盖弯曲过度，易损伤半月板"},
        "knee_not_bent_enough": {"angle": "<70", "tip": "膝盖弯曲不足，康复效果差"}
    }
    knee_bend_recommendation = {
        "times_per_set": 20, "sets": 4,
        "rhythm": "3秒屈膝，2秒停留，3秒伸直",
        "breath": "屈膝呼气，伸直吸气"
    }
    default_actions.append((
        knee_bend_id, "屈膝训练", "膝", "膝关节滑膜炎/半月板修复术后（2-6个月）",
        "股四头肌、腘绳肌、腓肠肌",
        "1. 背靠墙站立，双脚离墙30cm；2. 缓慢屈膝，膝盖不超过脚尖；3. 屈膝至90度停留2秒",
        "1. 膝关节积液期禁用；2. 骨质疏松患者避免屈膝超过90度",
        json.dumps(knee_bend_standard_pose, ensure_ascii=False),
        json.dumps(knee_bend_error_pose, ensure_ascii=False),
        json.dumps(knee_bend_recommendation, ensure_ascii=False),
        3, datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    ))

    knee_flex_id = str(uuid.uuid4())
    knee_flex_standard = {
        "joint_angles": {"main_joint": [0, 90]},
        "keypoints": [23, 25, 27]
    }
    knee_flex_error = {
        "below_std": {"angle": "<0", "tip": "屈膝未达标"},
        "above_std": {"angle": ">90", "tip": "屈膝过度"}
    }
    knee_flex_recommend = {
        "times_per_set": 15, "sets": 3,
        "rhythm": "2秒完成一次动作，1秒停留",
        "breath": "发力呼气，放松吸气"
    }
    default_actions.append((
        knee_flex_id, "膝关节屈曲", "膝", "膝关节术后康复",
        "下肢肌群", "髋-膝-踝夹角<90°", "暂无明确禁忌（遵医嘱）",
        json.dumps(knee_flex_standard, ensure_ascii=False),
        json.dumps(knee_flex_error, ensure_ascii=False),
        json.dumps(knee_flex_recommend, ensure_ascii=False),
        2, datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    ))

    left_leg_raise_id = str(uuid.uuid4())
    left_leg_raise_standard = {
        "joint_angles": {"main_joint": [165, 180]},
        "keypoints": [24, 26, 28]
    }
    left_leg_raise_error = {
        "below_std": {"angle": "<165", "tip": "左腿未抬直"},
        "above_std": {"angle": ">180", "tip": "左腿过伸"}
    }
    left_leg_raise_recommend = {
        "times_per_set": 10, "sets": 3,
        "rhythm": "2秒抬起，1秒停留",
        "breath": "抬起呼气，放下吸气"
    }
    default_actions.append((
        left_leg_raise_id, "左腿直腿抬高", "髋/膝", "膝关节术后康复",
        "股四头肌", "髋-膝-踝夹角>165°", "暂无明确禁忌",
        json.dumps(left_leg_raise_standard, ensure_ascii=False),
        json.dumps(left_leg_raise_error, ensure_ascii=False),
        json.dumps(left_leg_raise_recommend, ensure_ascii=False),
        2, datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    ))

    right_arm_raise_id = str(uuid.uuid4())
    right_arm_raise_standard = {
        "joint_angles": {"main_joint": [140, 200]},
        "keypoints": [11, 13, 15]
    }
    right_arm_raise_error = {
        "below_std": {"angle": "<140", "tip": "右臂未举过肩"},
        "above_std": {"angle": ">200", "tip": "右臂上举过度"}
    }
    right_arm_raise_recommend = {
        "times_per_set": 15, "sets": 3,
        "rhythm": "2秒上举，1秒停留",
        "breath": "上举呼气，放下吸气"
    }
    default_actions.append((
        right_arm_raise_id, "右臂上举", "肩/臂", "脑卒中上肢康复",
        "上肢肌群", "肩-肘-腕角>140°", "暂无明确禁忌",
        json.dumps(right_arm_raise_standard, ensure_ascii=False),
        json.dumps(right_arm_raise_error, ensure_ascii=False),
        json.dumps(right_arm_raise_recommend, ensure_ascii=False),
        2, datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    ))

    for side, side_cn in [("left", "左"), ("right", "右")]:
        kp_shoulder, kp_elbow, kp_wrist = (11,13,15) if side=="left" else (12,14,16)
        standard_pose = {
            "joint_angles": {"shoulder_flexion": [20, 180]},
            "keypoints": {"shoulder": [kp_shoulder], "elbow": [kp_elbow], "wrist": [kp_wrist]}
        }
        error_pose = {
            "flexion_too_small": {"angle": "<10", "tip": "患侧上肢未能抬起或活动范围小于10°"},
            "flexion_too_large": {"angle": ">180", "tip": "肩关节前屈超过正常范围"}
        }
        recommendation = {
            "times_per_set": 10, "sets": 5,
            "rhythm": "抬起3秒，末端维持3-5秒，放下3-5秒",
            "breath": "抬起时呼气，放下时吸气"
        }
        default_actions.append((
            str(uuid.uuid4()), f"{side_cn}肩关节仰卧被动前屈", "肩",
            "肩关节术后/肩周炎恢复期（早期康复）",
            "三角肌前束、胸大肌、肱二头肌",
            "1. 仰卧于床；2. 健侧手握住患侧手腕；3. 患侧上肢不发力，健侧手缓慢举起；4. 达最大范围维持3-5秒",
            "1. 急性炎症期禁用；2. 骨折未愈合禁用",
            json.dumps(standard_pose, ensure_ascii=False),
            json.dumps(error_pose, ensure_ascii=False),
            json.dumps(recommendation, ensure_ascii=False),
            1, datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        ))

    for side, side_cn in [("left", "左"), ("right", "右")]:
        kp_shoulder, kp_elbow, kp_wrist = (11,13,15) if side=="left" else (12,14,16)
        standard_pose = {
            "joint_angles": {"elbow_flexion": [30, 150]},
            "keypoints": {"shoulder": [kp_shoulder], "elbow": [kp_elbow], "wrist": [kp_wrist]}
        }
        error_pose = {
            "flexion_insufficient": {"angle": "<90", "tip": "肘关节屈曲不足90°"},
            "hyperextension": {"angle": ">180", "tip": "肘关节过伸"}
        }
        recommendation = {
            "times_per_set": 12, "sets": 3,
            "rhythm": "屈曲3秒，末端维持2-3秒，伸直3秒",
            "breath": "屈曲时吸气，伸直时呼气"
        }
        default_actions.append((
            str(uuid.uuid4()), f"{side_cn}肘关节坐位主动屈伸", "肘",
            "肘关节骨折术后/关节炎恢复期",
            "肱二头肌、肱肌",
            "1. 坐于靠背椅；2. 缓慢屈肘将手掌向肩部靠拢；3. 保持2-3秒后伸直",
            "1. 骨折未愈合禁用；2. 急性炎症禁用",
            json.dumps(standard_pose, ensure_ascii=False),
            json.dumps(error_pose, ensure_ascii=False),
            json.dumps(recommendation, ensure_ascii=False),
            2, datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        ))

    for side, side_cn in [("left", "左"), ("right", "右")]:
        kp_hip, kp_knee, kp_ankle = (23,25,27) if side=="left" else (24,26,28)
        standard_pose = {
            "joint_angles": {"knee_flexion": [0, 150]},
            "keypoints": {"hip": [kp_hip], "knee": [kp_knee], "ankle": [kp_ankle]}
        }
        error_pose = {
            "flexion_insufficient": {"angle": "<90", "tip": "膝关节屈曲不足90°"},
            "hyperextension": {"angle": ">190", "tip": "膝关节过伸"}
        }
        recommendation = {
            "times_per_set": 15, "sets": 3,
            "rhythm": "屈曲4秒，维持5-10秒，伸直3秒",
            "breath": "屈曲时呼气，伸直时吸气"
        }
        default_actions.append((
            str(uuid.uuid4()), f"{side_cn}膝关节坐位主动屈伸", "膝",
            "膝关节术后/骨关节炎恢复期",
            "股四头肌、腘绳肌",
            "1. 坐于高凳；2. 患侧脚底放水瓶辅助滑动；3. 缓慢屈膝至最大角度维持5-10秒；4. 缓慢伸直",
            "1. 置换术后早期禁用；2. 急性创伤禁用",
            json.dumps(standard_pose, ensure_ascii=False),
            json.dumps(error_pose, ensure_ascii=False),
            json.dumps(recommendation, ensure_ascii=False),
            2, datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        ))

    for side, side_cn in [("left", "左"), ("right", "右")]:
        kp_knee, kp_ankle, kp_heel, kp_toe = (25,27,29,31) if side=="left" else (26,28,30,32)
        standard_pose = {
            "joint_angles": {
                "ankle_dorsiflexion": [0, 20],
                "ankle_plantarflexion": [0, 45]
            },
            "keypoints": {
                "knee": [kp_knee], "ankle": [kp_ankle],
                "heel": [kp_heel], "toe": [kp_toe]
            }
        }
        error_pose = {
            "dorsiflexion_insufficient": {"angle": "dorsiflexion<5", "tip": "勾脚不足"},
            "plantarflexion_insufficient": {"angle": "plantarflexion<20", "tip": "绷脚不足"}
        }
        recommendation = {
            "times_per_set": 15, "sets": 5,
            "rhythm": "勾脚尖2-3秒，维持2-3秒，绷脚尖2-3秒",
            "breath": "勾脚尖吸气，绷脚尖呼气"
        }
        default_actions.append((
            str(uuid.uuid4()), f"{side_cn}踝关节坐位勾脚与绷脚尖", "踝",
            "踝关节扭伤后/跟腱术后恢复期",
            "胫骨前肌、小腿三头肌",
            "1. 坐位伸腿；2. 用力勾脚尖维持2-3秒；3. 用力绷脚尖维持2-3秒",
            "1. 急性扭伤肿胀期禁用；2. 跟腱断裂术后急性期禁用",
            json.dumps(standard_pose, ensure_ascii=False),
            json.dumps(error_pose, ensure_ascii=False),
            json.dumps(recommendation, ensure_ascii=False),
            2, datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        ))

    # 内置动作(显式列名插入, 避免表结构增列后位置错位)
    c.executemany(
        "INSERT IGNORE INTO rehab_action_lib "
        "(id, name, body_part, disease_stage, target_muscles, standard_points, "
        "contraindications, standard_pose, error_pose, recommendation, difficulty, create_time) "
        "VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s)", default_actions)

    # 导入 action_seed.json(方案数据引用的动作, 此前该文件从未被加载)
    try:
        seed_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "action_seed.json")
        if os.path.exists(seed_path):
            with open(seed_path, "r", encoding="utf-8") as f:
                seeds = json.load(f)
            seed_rows = [(
                s["id"], s["name"], s["body_part"], s["disease_stage"],
                s["target_muscles"], s["standard_points"], s["contraindications"],
                s["standard_pose"], s["error_pose"], s["recommendation"],
                int(s["difficulty"]), s["create_time"], s.get("reference_source")
            ) for s in seeds]
            c.executemany(
                "INSERT IGNORE INTO rehab_action_lib "
                "(id, name, body_part, disease_stage, target_muscles, standard_points, "
                "contraindications, standard_pose, error_pose, recommendation, difficulty, create_time, reference_source) "
                "VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s)", seed_rows)
    except Exception as e:
        print(f"导入 action_seed.json 失败: {e}")

    conn.close()


def _validate_protocol_refs():
    """启动校验: rehab_protocols.json 引用的动作是否都存在于动作库, 缺失则打印警告。"""
    try:
        conn = get_db_connection()
        c = conn.cursor()
        c.execute("SELECT name FROM rehab_action_lib")
        known = {r[0] for r in c.fetchall()}
        conn.close()
        missing = set()
        for prob, info in (_PROTOCOLS or {}).items():
            for p in info.get("plans", []):
                for a in p.get("actions", []):
                    if a.get("action") not in known:
                        missing.add(a["action"])
            for a in info.get("solo_actions", []):
                if a not in known:
                    missing.add(a)
        if missing:
            print(f"警告: 以下方案引用的动作不在动作库中, 对其评估将返回404: {', '.join(sorted(missing))}")
    except Exception as e:
        print(f"校验方案引用失败: {e}")


# ========== 用户接口 ==========
@app.post("/api/user/register")
def register_user(req: UserAuthRequest):
    if not req.username or not req.password:
        return {"code": 400, "message": "用户名和密码不能为空", "data": None}
    try:
        conn = get_db_connection()
        c = conn.cursor()
        password_hash = hash_password(req.password)
        c.execute("INSERT INTO users (username, password_hash, created_at) VALUES (%s, %s, %s)",
                  (req.username, password_hash, datetime.now().strftime("%Y-%m-%d %H:%M:%S")))
        conn.close()
        return {"code": 200, "message": "注册成功", "data": {"username": req.username}}
    except pymysql.IntegrityError:
        return {"code": 400, "message": "用户名已存在", "data": None}
    except Exception as e:
        return {"code": 500, "message": f"注册失败：{str(e)}", "data": None}

@app.post("/api/user/login")
def login_user(req: UserAuthRequest):
    if not req.username or not req.password:
        return {"code": 400, "message": "用户名和密码不能为空", "data": None}
    try:
        conn = get_db_connection()
        c = conn.cursor()
        c.execute("SELECT password_hash FROM users WHERE username = %s", (req.username,))
        row = c.fetchone()
        conn.close()
        if not row:
            return {"code": 404, "message": "用户名不存在", "data": None}
        if not verify_password(req.password, row[0]):
            return {"code": 401, "message": "密码错误", "data": None}
        if _needs_password_rehash(row[0]):
            # 老用户无需重置密码：本次校验通过后透明升级为新格式。
            try:
                new_hash = hash_password(req.password)
                conn = get_db_connection()
                c = conn.cursor()
                c.execute("UPDATE users SET password_hash = %s WHERE username = %s",
                          (new_hash, req.username))
                conn.close()
            except Exception as e:
                print(f"升级密码哈希失败：{e}")
        token = create_token(req.username)
        return {"code": 200, "message": "登录成功", "data": {"token": token, "username": req.username}}
    except Exception as e:
        return {"code": 500, "message": f"登录失败：{str(e)}", "data": None}


@app.post("/api/user/logout")
def logout_user(request: Request):
    """清除浏览器本地登录态之外，同时撤销数据库里的 token 和短 TTL 缓存。"""
    token = parse_authorization(request)
    if not token:
        return {"code": 200, "message": "已退出", "data": None}
    try:
        conn = get_db_connection()
        c = conn.cursor()
        c.execute("DELETE FROM user_tokens WHERE token = %s", (token,))
        conn.close()
    except Exception as e:
        print(f"退出失败：{e}")
        return {"code": 500, "message": "退出失败，请稍后重试", "data": None}
    with _token_cache_lock:
        _token_cache.pop(token, None)
    return {"code": 200, "message": "已退出", "data": None}


@app.get("/api/user/info")
def user_info(request: Request):
    username = get_current_user(request)
    if not username:
        return {"code": 401, "message": "Token 无效或已过期，请重新登录", "data": None}
    return {"code": 200, "message": "用户信息获取成功", "data": {"username": username}}

@app.get("/api/user/profile")
def user_profile(request: Request):
    username = get_current_user(request)
    if not username:
        return {"code": 401, "message": "Token 无效或已过期，请重新登录", "data": None}
    try:
        conn = get_db_connection(); c = conn.cursor()
        c.execute("SELECT avatar FROM users WHERE username = %s", (username,))
        row = c.fetchone(); conn.close()
        avatar = row[0] if row and row[0] else None
        return {"code": 200, "message": "用户资料获取成功", "data": {"username": username, "avatar": avatar}}
    except Exception as e:
        return {"code": 500, "message": f"获取资料失败：{str(e)}", "data": None}

@app.post("/api/user/update")
def update_user(req: UserUpdateRequest, request: Request):
    username = get_current_user(request)
    if not username:
        return {"code": 401, "message": "Token 无效或已过期，请重新登录", "data": None}
    try:
        conn = get_db_connection(); c = conn.cursor()
        new_name = (req.username or "").strip() if req.username else None
        new_avatar = req.avatar
        has_change = False
        if new_name and new_name != username:
            c.execute("SELECT username FROM users WHERE username = %s", (new_name,))
            if c.fetchone():
                conn.close(); return {"code": 400, "message": "用户名已存在", "data": None}
            c.execute("UPDATE users SET username = %s WHERE username = %s", (new_name, username))
            c.execute("UPDATE user_tokens SET username = %s WHERE username = %s", (new_name, username))
            username = new_name
            has_change = True
            _invalidate_token_cache()
        if new_avatar is not None:
            # 限制头像 base64 大小, 防止超大值
            if len(new_avatar) > 2_000_000:
                conn.close(); return {"code": 400, "message": "头像文件过大", "data": None}
            c.execute("UPDATE users SET avatar = %s WHERE username = %s", (new_avatar, username))
            has_change = True
        conn.close()
        if not has_change:
            return {"code": 200, "message": "无修改", "data": {"username": username, "avatar": new_avatar}}
        return {"code": 200, "message": "更新成功", "data": {"username": username, "avatar": new_avatar}}
    except Exception as e:
        return {"code": 500, "message": f"更新失败：{str(e)}", "data": None}

# ========== 辅助函数 ==========
def get_landmark_coords(landmark, w, h):
    return [landmark.x * w, landmark.y * h]

def analyze_pose(img, session_id=None):
    cv2 = _get_cv2()
    pose = _get_pose_engine()
    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    with pose_lock:
        results = pose.process(img_rgb)
    if not results.pose_landmarks:
        return None
    landmarks = results.pose_landmarks.landmark
    _update_alps(landmarks, session_id)   # TALMA-on-ALPS 轻量版: 写入所属会话的 ALPS 窗口
    h, w = img.shape[:2]

    def coords(idx):
        return get_landmark_coords(landmarks[idx], w, h)

    left_shoulder = coords(11); left_elbow = coords(13); left_wrist = coords(15)
    left_hip = coords(23); left_knee = coords(25); left_ankle = coords(27); left_heel = coords(29); left_toe = coords(31)
    right_shoulder = coords(12); right_elbow = coords(14); right_wrist = coords(16)
    right_hip = coords(24); right_knee = coords(26); right_ankle = coords(28); right_heel = coords(30); right_toe = coords(32)

    angle_left_elbow = calc_angle(left_shoulder, left_elbow, left_wrist)
    angle_right_elbow = calc_angle(right_shoulder, right_elbow, right_wrist)
    angle_left_knee = calc_angle(left_hip, left_knee, left_ankle)
    angle_right_knee = calc_angle(right_hip, right_knee, right_ankle)
    angle_left_shoulder = calc_angle(left_hip, left_shoulder, left_elbow)
    angle_right_shoulder = calc_angle(right_hip, right_shoulder, right_elbow)
    angle_left_hip = calc_angle(left_shoulder, left_hip, left_knee)
    angle_right_hip = calc_angle(right_shoulder, right_hip, right_knee)
    angle_left_ankle_dorsiflexion = calc_angle(left_knee, left_ankle, left_toe)
    angle_right_ankle_dorsiflexion = calc_angle(right_knee, right_ankle, right_toe)
    angle_left_ankle_plantarflexion = calc_angle(left_knee, left_ankle, left_heel)
    angle_right_ankle_plantarflexion = calc_angle(right_knee, right_ankle, right_heel)
    angle_left_ankle = angle_left_ankle_dorsiflexion   # TALMA: 与dorsiflexion同公式, 复用免重复计算
    angle_right_ankle = angle_right_ankle_dorsiflexion

    return {
        "angle_left_elbow": angle_left_elbow,
        "angle_right_elbow": angle_right_elbow,
        "angle_left_knee": angle_left_knee,
        "angle_right_knee": angle_right_knee,
        "angle_left_shoulder": angle_left_shoulder,
        "angle_right_shoulder": angle_right_shoulder,
        "angle_left_hip": angle_left_hip,
        "angle_right_hip": angle_right_hip,
        "angle_left_ankle_dorsiflexion": angle_left_ankle_dorsiflexion,
        "angle_right_ankle_dorsiflexion": angle_right_ankle_dorsiflexion,
        "angle_left_ankle_plantarflexion": angle_left_ankle_plantarflexion,
        "angle_right_ankle_plantarflexion": angle_right_ankle_plantarflexion,
        "angle_left_ankle": angle_left_ankle,
        "angle_right_ankle": angle_right_ankle
    }

# ========== 评估标准缓存(此前每帧评估都查一次库) ==========
_eval_std_cache = {}
_eval_std_lock = Lock()

def _get_eval_standard(action_name: str):
    """按动作名缓存 (name, standard_pose, error_pose, recommendation), 避免每帧连 MySQL。"""
    if not action_name:
        return None
    with _eval_std_lock:
        if action_name in _eval_std_cache:
            return _eval_std_cache[action_name]
    try:
        conn = get_db_connection()
        c = conn.cursor()
        c.execute("SELECT name, standard_pose, error_pose, recommendation FROM rehab_action_lib WHERE name = %s", (action_name,))
        res = c.fetchone()
        conn.close()
    except Exception as e:
        print(f"读取动作标准失败：{e}")
        return None
    with _eval_std_lock:
        _eval_std_cache[action_name] = res
    return res


def _invalidate_eval_std(action_name: str):
    with _eval_std_lock:
        _eval_std_cache.pop(action_name, None)


def _match_error_tip(cond: str, current_angle: float) -> bool:
    """解析错误条件里的比较式, 支持 '>160' / '<30' / 'dorsiflexion<5' 等写法。"""
    m = re.search(r'(>=|<=|>|<)\s*([0-9]+(?:\.[0-9]+)?)', cond or '')
    if not m:
        return False
    op, val = m.group(1), float(m.group(2))
    if op == '>':
        return current_angle > val
    if op == '<':
        return current_angle < val
    if op == '>=':
        return current_angle >= val
    if op == '<=':
        return current_angle <= val
    return False

# ========== 内部评估函数（平滑评分优化版） ==========
def evaluate_action_internal(action_name: str, angle_data: dict, username: str = None, side: str = None,
                             session_id: str = None):
    """内部调用评估逻辑，返回字典结果（评分平滑版）。
    username 用于按用户隔离 DTW 参考模板; side 用于无侧别动作的患侧选择;
    session_id 用于取对应浏览器会话自己的实时 ALPS 窗口。"""
    side = _normalize_side(side)
    try:
        res = _get_eval_standard(action_name)
        if not res:
            return None

        action_name_db, standard_pose, error_pose, recommendation = res
        standard_pose = json.loads(standard_pose)
        error_pose = json.loads(error_pose)
        recommendation = json.loads(recommendation)

        evaluate_results = []
        overall_standard = True
        side, side_source = _resolve_side_with_source(action_name, side)
        side_cn = "左" if side == "left" else "右"

        joint_scores = []  # 存储每个关节的得分（0~100）

        for joint, std_range, range_source in _joint_ranges_for_side(standard_pose, side):
            # 确定角度key
            if joint == "main_joint":
                if "臂上举" in action_name or "肩" in action_name:
                    angle_key = f"angle_{side}_shoulder"
                elif "屈膝" in action_name or "膝" in action_name:
                    angle_key = f"angle_{side}_knee"
                elif "肘" in action_name:
                    angle_key = f"angle_{side}_elbow"
                elif "髋" in action_name:
                    angle_key = f"angle_{side}_hip"
                elif "踝" in action_name:
                    angle_key = f"angle_{side}_ankle"   # TALMA: 修复 踝被错误映射为膝角度
                else:
                    angle_key = f"angle_{side}_shoulder"
            elif "knee" in joint.lower():
                angle_key = f"angle_{side}_knee"
            elif "elbow" in joint.lower():
                angle_key = f"angle_{side}_elbow"
            elif "shoulder" in joint.lower():
                angle_key = f"angle_{side}_shoulder"
            elif "hip" in joint.lower():
                angle_key = f"angle_{side}_hip"
            elif "ankle_dorsiflexion" in joint.lower():
                angle_key = f"angle_{side}_ankle_dorsiflexion"
            elif "ankle_plantarflexion" in joint.lower():
                angle_key = f"angle_{side}_ankle_plantarflexion"
            elif "ankle" in joint.lower():
                angle_key = f"angle_{side}_ankle"
            else:
                angle_key = f"angle_{joint}"

            current_angle = round(angle_data.get(angle_key, 0), 1)
            min_angle, max_angle = std_range
            is_standard = min_angle <= current_angle <= max_angle
            if not is_standard:
                overall_standard = False

            # 计算单关节得分（平滑版）
            mid = (min_angle + max_angle) / 2
            half = (max_angle - min_angle) / 2
            if half == 0:
                half = 1  # 避免除零

            if is_standard:
                # 范围内：得分 100 - 15 * (偏离中值的比例)
                deviation_ratio = abs(current_angle - mid) / half
                joint_score = 100 - 15 * deviation_ratio
            else:
                # 范围外：计算距离边界的绝对差值
                if current_angle < min_angle:
                    diff = min_angle - current_angle
                else:
                    diff = current_angle - max_angle
                # 最大偏差阈值 100°，超过则 30 分，否则线性扣分
                max_diff = 100.0
                if diff >= max_diff:
                    joint_score = 30.0
                else:
                    joint_score = 85.0 - 55.0 * (diff / max_diff)
                joint_score = max(30.0, joint_score)  # 确保不低于30

            joint_score = round(max(0, min(100, joint_score)), 1)
            joint_scores.append(joint_score)

            # 生成错误提示
            error_tip = "动作标准✅" if is_standard else "动作不标准，请调整"
            if not is_standard:
                for error_type, error_info in error_pose.items():
                    if _match_error_tip(error_info.get("angle", ""), current_angle):
                        error_tip = error_info["tip"]
                        break

            evaluate_results.append({
                "joint": joint,
                "current_angle": current_angle,
                "standard_range": f"{min_angle}-{max_angle}度",
                "range_source": range_source,
                "is_standard": is_standard,
                "error_tip": error_tip
            })

        # 总分取所有关节得分的平均值
        if joint_scores:
            overall_score = round(sum(joint_scores) / len(joint_scores), 1)
        else:
            overall_score = 0.0

        result = {
            "action_name": action_name_db,
            "overall_standard": overall_standard,
            "score": overall_score,
            "side_used": side_cn + "侧",
            "side_source": side_source,
            "joint_evaluate": evaluate_results,
            "recommendation": recommendation,
            "feedback": "动作达标，继续保持！" if overall_standard else "动作不标准，请按提示调整"
        }
        # TALMA-on-ALPS 轻量版: 自动增强(机位鲁棒 ALPS 描述子 + 时序一致性 + 统一质量分)
        aug = _alps_augment(action_name_db, overall_standard, overall_score, username, session_id, side=side)
        result.update(aug)
        # score 直接用增强后的 quality(无参考时 quality==score, 不改变行为);
        # 原始瞬时角度分放到 score_frame 作为兜底。
        result["score_frame"] = overall_score
        result["score"] = aug.get("quality", overall_score)
        return result
    except Exception as e:
        print(f"内部评估错误：{e}")
        return None

# ========== API 接口 ==========

@app.post("/api/pose/analyze_with_eval")
async def analyze_image_with_eval(request: Request, file: UploadFile = File(...), action_name: str = Form(...),
                                  side: str = Form(None), session_id: str = Form(None)):
    """图片分析并评估（增强接口）。CV/DB 为阻塞操作, 丢线程池执行避免卡事件循环。"""
    try:
        try:
            side = _normalize_side(side)
        except ValueError:
            return {"code": 400, "message": SIDE_VALIDATION_MESSAGE, "data": None}
        session_id = _clean_session_id(session_id)
        contents = await file.read()
        username = get_current_user(request)

        def _work():
            cv2 = _get_cv2()
            img = cv2.imdecode(np.frombuffer(contents, np.uint8), cv2.IMREAD_COLOR)
            if img is None:
                return ("decode", None)
            angle_data = analyze_pose(img, session_id)
            if not angle_data:
                return ("nopose", None)
            return ("ok", evaluate_action_internal(
                action_name, angle_data, username, side=side, session_id=session_id))

        tag, payload = await run_in_threadpool(_work)
        if tag == "decode":
            return {"code": 400, "message": "无法解码图片", "data": None}
        if tag == "nopose":
            return {"code": 400, "message": "未识别到人体姿态", "data": None}
        if not payload:
            return {"code": 404, "message": f"未找到动作 {action_name} 的评估标准", "data": None}
        return {"code": 200, "message": "评估成功", "data": payload}
    except Exception as e:
        return {"code": 500, "message": f"分析评估失败：{str(e)}", "data": None}

@app.post("/api/pose/analyze_frame")
async def analyze_frame(request: Request, file: UploadFile = File(...), action_name: str = Form(None),
                        side: str = Form(None), session_id: str = Form(None),
                        include_alps: bool = Form(True)):
    """方案1: 前端逐帧上传图片 -> 返回 角度 + landmark(供前端画骨架) + ALPS + 可选评估。"""
    try:
        try:
            side = _normalize_side(side)
        except ValueError:
            return {"code": 400, "message": SIDE_VALIDATION_MESSAGE, "data": None}
        contents = await file.read()
        username = get_current_user(request)
        session_id = _clean_session_id(session_id)

        def _work():
            cv2 = _get_cv2()
            pose = _get_pose_engine()
            img = cv2.imdecode(np.frombuffer(contents, np.uint8), cv2.IMREAD_COLOR)
            if img is None:
                return None
            with pose_lock:
                results = pose.process(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
            if not results.pose_landmarks:
                return None
            lm = results.pose_landmarks.landmark
            h, w = img.shape[:2]

            def coords(idx):
                return get_landmark_coords(lm[idx], w, h)

            # 归一化 landmark(供前端画骨架)
            landmarks = [(round(float(p.x), 4), round(float(p.y), 4), round(float(p.z), 4)) for p in lm]
            angle_data = {
                "angle_left_elbow": round(calc_angle(coords(11), coords(13), coords(15)), 1),
                "angle_right_elbow": round(calc_angle(coords(12), coords(14), coords(16)), 1),
                "angle_left_knee": round(calc_angle(coords(23), coords(25), coords(27)), 1),
                "angle_right_knee": round(calc_angle(coords(24), coords(26), coords(28)), 1),
                "angle_left_shoulder": round(calc_angle(coords(23), coords(11), coords(13)), 1),
                "angle_right_shoulder": round(calc_angle(coords(24), coords(12), coords(14)), 1),
                "angle_left_hip": round(calc_angle(coords(11), coords(23), coords(25)), 1),
                "angle_right_hip": round(calc_angle(coords(12), coords(24), coords(26)), 1),
                "angle_left_ankle_dorsiflexion": round(calc_angle(coords(25), coords(27), coords(31)), 1),
                "angle_right_ankle_dorsiflexion": round(calc_angle(coords(26), coords(28), coords(32)), 1),
                "angle_left_ankle_plantarflexion": round(calc_angle(coords(25), coords(27), coords(29)), 1),
                "angle_right_ankle_plantarflexion": round(calc_angle(coords(26), coords(28), coords(30)), 1),
                "angle_left_ankle": round(calc_angle(coords(25), coords(27), coords(31)), 1),
                "angle_right_ankle": round(calc_angle(coords(26), coords(28), coords(32)), 1),
            }
            _update_alps(lm, session_id)   # 写入该会话自己的滚动缓存(方案1 也生效)
            return landmarks, angle_data

        work_res = await run_in_threadpool(_work)
        if not work_res:
            return {"code": 400, "message": "未检测到人体姿态", "data": None}
        landmarks, angle_data = work_res
        alps, _ = _alps_snapshot(session_id)
        eval_result = None
        if action_name:
            eval_result = evaluate_action_internal(action_name, angle_data, username, side, session_id)
        data = {"angles": angle_data, "landmarks": landmarks, "eval": eval_result}
        if include_alps:
            data["alps"] = alps
        elif isinstance(eval_result, dict):
            eval_result.pop("alps", None)
        return {"code": 200, "message": "OK", "data": data}
    except Exception as e:
        return {"code": 500, "message": f"分析失败：{str(e)}", "data": None}

from collections import namedtuple
_LMK = namedtuple("_LMK", "x y z")


def _coerce_landmark_points(lms):
    """校验 33 个 [x,y,z] 并转成有限浮点三元组；不合法时抛 ValueError。"""
    if not isinstance(lms, (list, tuple)) or len(lms) < 33:
        raise ValueError("landmarks 需为 33 个 [x,y,z]")
    pts = []
    for p in lms[:33]:
        if not isinstance(p, (list, tuple)) or len(p) < 3:
            raise ValueError("landmarks 需为 33 个 [x,y,z]")
        try:
            x, y, z = float(p[0]), float(p[1]), float(p[2])
        except (TypeError, ValueError):
            raise ValueError("landmarks 需为 33 个 [x,y,z]") from None
        if not (math.isfinite(x) and math.isfinite(y) and math.isfinite(z)):
            raise ValueError("landmarks 不能包含 NaN/Infinity")
        pts.append((x, y, z))
    return pts


@app.post("/api/pose/analyze_landmarks")
def analyze_landmarks(payload: dict, request: Request):
    """
    A′(客户端姿态估计): 前端在浏览器算出 landmark(33个归一化 [x,y,z])后,
    交给后端做 判定(角度/ALPS/DTW/评分)。landmark 很小, 判定往返极快。
    同步 def 由 FastAPI 自动放入线程池, 不阻塞事件循环。
    """
    try:
        lms = payload.get("landmarks")
        action_name = payload.get("action_name")
        side = payload.get("side")
        session_id = _clean_session_id(payload.get("session_id"))
        include_alps = payload.get("include_alps", True) is not False
        try:
            side = _normalize_side(side)
        except ValueError:
            return {"code": 400, "message": SIDE_VALIDATION_MESSAGE, "data": None}
        try:
            pts = _coerce_landmark_points(lms)
        except ValueError:
            return {"code": 400, "message": "landmarks 需为 33 个有限数值 [x,y,z]", "data": None}

        def coords(idx):
            return [pts[idx][0], pts[idx][1]]   # 归一化坐标算角度与像素一致(角度对缩放不变)

        angle_data = {
            "angle_left_elbow": round(calc_angle(coords(11), coords(13), coords(15)), 1),
            "angle_right_elbow": round(calc_angle(coords(12), coords(14), coords(16)), 1),
            "angle_left_knee": round(calc_angle(coords(23), coords(25), coords(27)), 1),
            "angle_right_knee": round(calc_angle(coords(24), coords(26), coords(28)), 1),
            "angle_left_shoulder": round(calc_angle(coords(23), coords(11), coords(13)), 1),
            "angle_right_shoulder": round(calc_angle(coords(24), coords(12), coords(14)), 1),
            "angle_left_hip": round(calc_angle(coords(11), coords(23), coords(25)), 1),
            "angle_right_hip": round(calc_angle(coords(12), coords(24), coords(26)), 1),
            "angle_left_ankle_dorsiflexion": round(calc_angle(coords(25), coords(27), coords(31)), 1),
            "angle_right_ankle_dorsiflexion": round(calc_angle(coords(26), coords(28), coords(32)), 1),
            "angle_left_ankle_plantarflexion": round(calc_angle(coords(25), coords(27), coords(29)), 1),
            "angle_right_ankle_plantarflexion": round(calc_angle(coords(26), coords(28), coords(30)), 1),
            "angle_left_ankle": round(calc_angle(coords(25), coords(27), coords(31)), 1),
            "angle_right_ankle": round(calc_angle(coords(26), coords(28), coords(32)), 1),
        }
        # _update_alps 需要带 .x/.y/.z 的对象
        _update_alps([_LMK(x, y, z) for x, y, z in pts], session_id)
        alps, _ = _alps_snapshot(session_id)
        username = get_current_user(request)
        eval_result = (evaluate_action_internal(action_name, angle_data, username, side, session_id)
                       if action_name else None)
        data = {"angles": angle_data, "eval": eval_result}
        if include_alps:
            data["alps"] = alps
        elif isinstance(eval_result, dict):
            eval_result.pop("alps", None)
        return {"code": 200, "message": "OK", "data": data}
    except Exception as e:
        return {"code": 400, "message": f"判定失败: {str(e)}", "data": None}

# ====================== TALMA-on-ALPS 轻量版: 时序得分接口 ======================
# 参考模板按 用户 + 动作 + 侧别 隔离，避免别人的模板或另一侧的动作混入 DTW。
_REF_STORE = {}            # ref_key -> 特征序列(参考模板)
_REF_FILE = os.path.join(BASE_DIR, "talma_refs.json")
_REF_LOCK = RLock()


def _ref_key(username, action_name, side):
    return f"{username or '_anon'}::{action_name}::{side}"


def _lm33(frame):
    """把 [[x,y,z] x 33] 规整为 [(x,y,z) x 33], 不足 33 补 0。"""
    out = [(float(p[0]), float(p[1]), float(p[2])) for p in frame]
    while len(out) < 33:
        out.append((0.0, 0.0, 0.0))
    return out[:33]


def _load_ref(username, name, side):
    """按 (用户, 动作名, 侧别) 加载参考特征序列; 旧版未分侧别的 key 不再使用。"""
    if not name:
        return None
    with _REF_LOCK:
        return _REF_STORE.get(_ref_key(username, name, side))


def _save_refs_locked():
    """写临时文件后原子替换，避免并发请求或中途崩溃把模板文件写坏。"""
    tmp_path = f"{_REF_FILE}.{os.getpid()}.{threading.get_ident()}.tmp"
    try:
        with open(tmp_path, "w", encoding="utf-8") as f:
            json.dump(_REF_STORE, f, ensure_ascii=False)
        os.replace(tmp_path, _REF_FILE)
    except Exception as e:
        print(f"保存参考模板失败: {e}")
        try:
            if os.path.exists(tmp_path):
                os.remove(tmp_path)
        except OSError:
            pass  # 清理临时文件失败不影响已写入/未写入的结果


def _save_refs():
    """持久化参考模板到 JSON 文件。"""
    with _REF_LOCK:
        _save_refs_locked()


def _set_ref(key, seq):
    with _REF_LOCK:
        _REF_STORE[key] = seq
        _save_refs_locked()


def _load_refs():
    """启动时从 JSON 文件加载参考模板。

    旧版 ``user::action`` 模板没有记录侧别，无法判断左右；保留在原文件中但不再参与
    评估，避免继续左右混用。下一次某侧达标时会自动采集新的分侧别模板。
    """
    global _REF_STORE
    with _REF_LOCK:
        try:
            if os.path.exists(_REF_FILE):
                with open(_REF_FILE, "r", encoding="utf-8") as f:
                    _REF_STORE = json.load(f)
        except Exception:
            pass  # 参考模板文件缺失或损坏时按“无模板”启动


# 方案2: 从 rehab_action_lib 的 standard_pose 为每个动作推导"标准目标", 让判定从第一次就有基准
_ACTION_STD = {}
_ACTION_STD_BY_SIDE = {}
_ACTION_STD_BUILT = False
_action_std_lock = RLock()


def _build_action_standards():
    """读取动作库 standard_pose，为每个动作/侧别计算有效标准目标角度(中值)。"""
    global _ACTION_STD, _ACTION_STD_BY_SIDE, _ACTION_STD_BUILT
    if _ACTION_STD_BUILT:
        return
    with _action_std_lock:
        if _ACTION_STD_BUILT:
            return
        new_std = {}
        new_std_by_side = {}
        try:
            conn = get_db_connection()
            c = conn.cursor()
            c.execute("SELECT name, standard_pose FROM rehab_action_lib")
            rows = c.fetchall()
            conn.close()
            for name, sp_json in rows:
                try:
                    sp = json.loads(sp_json)
                    ja = sp.get("joint_angles", {})
                    targets = {}
                    for j, rng in ja.items():
                        if isinstance(rng, (list, tuple)) and len(rng) >= 2:
                            targets[j] = round((float(rng[0]) + float(rng[1])) / 2.0, 1)
                    if targets:
                        new_std[name] = targets
                        overrides = sp.get("side_joint_angles") or {}
                        if not isinstance(overrides, dict):
                            overrides = {}
                        by_side = {}
                        for side in VALID_SIDES:
                            merged = dict(targets)
                            side_ranges = overrides.get(side)
                            if isinstance(side_ranges, dict):
                                for j, rng in side_ranges.items():
                                    if (j in merged and isinstance(rng, (list, tuple)) and len(rng) >= 2):
                                        merged[j] = round((float(rng[0]) + float(rng[1])) / 2.0, 1)
                            by_side[side] = merged
                        new_std_by_side[name] = by_side
                except Exception:
                    continue
            _ACTION_STD = new_std
            _ACTION_STD_BY_SIDE = new_std_by_side
        except Exception as e:
            print(f"构建动作标准目标失败: {e}")
        _ACTION_STD_BUILT = True


def _invalidate_action_standards():
    """动作库增删改后让标准目标在下一次评估时重建，避免沿用旧区间。"""
    global _ACTION_STD_BUILT
    with _action_std_lock:
        _ACTION_STD_BUILT = False


def _angle_fit(angle, target, soft=12.0):
    """当前角度与标准目标角的接近度(0~1), soft 为允许偏差。"""
    try:
        diff = abs(float(angle) - float(target))
        return max(0.0, min(1.0, 1.0 - diff / soft))
    except Exception:
        return 0.0


# 方案数据层: "病症 -> 训练方案(有序动作序列+组次数)"
_PROTOCOLS = {}


def _load_protocols():
    global _PROTOCOLS
    try:
        with open(os.path.join(BASE_DIR, "rehab_protocols.json"), "r", encoding="utf-8") as f:
            _PROTOCOLS = json.load(f)
    except Exception as e:
        print(f"加载康复方案失败: {e}")


def _alps_augment(action_name, is_standard, base_score, username=None, session_id=None, side=None):
    """
    评估结果自动增强(在 evaluate_action_internal 内被调用):
      - alps               : 当前帧机位/缩放鲁棒的 ALPS 姿态描述子(自动附加)
      - temporal_similarity: 实时窗口与"当前用户"该动作参考模板的 DTW 时序一致度(0~1, 无模板则 None)
      - quality            : 统一质量分(0~100), 有时序参考时=0.7*角度分+0.3*时序*100, 否则=角度分
      - auto_ref_saved     : 本次是否自动采集了该动作的参考模板
      - temporal_note      : 说明文字
    参考模板按 (用户, 动作, 侧别) 隔离；序列降采样后对齐，只读当前会话自己的窗口。
    """
    out = {
        "alps": None,
        "temporal_similarity": None,
        "auto_ref_saved": False,
        "temporal_note": None,
        "standard": None,
        "standard_side": None,
        "standard_fit": round(float(base_score) / 100.0, 3),
        "quality": round(float(base_score), 1),
    }
    try:
        side = _resolve_side(action_name, side)
        out["standard_side"] = side
        # 方案2: 从动作库为标准推导/预置每个动作的标准目标(判定从第一次就有基准)
        if not _ACTION_STD_BUILT:
            _build_action_standards()
        side_targets = (_ACTION_STD_BY_SIDE.get(action_name) or {}).get(side)
        out["standard"] = side_targets or _ACTION_STD.get(action_name)
        # 锁内只做 O(1) 的窗口快照，耗时的裁剪/降采样放到锁外，避免阻塞收帧。
        feat, raw_seq = _alps_snapshot(session_id)
        seq = _downsample_seq(_trim_idle_frames(raw_seq))
        if feat is not None:
            out["alps"] = feat
        if username:
            ref = _load_ref(username, action_name, side)
            if ref and len(seq) >= MIN_TEMPLATE_FRAMES:
                ref = _downsample_seq(ref)
                sim = alps_lite.evaluate_segment(ref, seq, penalty=0.2, top_percent=0.3)["similarity"]
                out["temporal_similarity"] = sim
                out["quality"] = round(0.7 * float(base_score) + 0.3 * sim * 100.0, 1)
            # 首次达标且该侧无模板: 自动采集当前滚动窗口为该用户该动作该侧的参考
            if is_standard and len(seq) >= MIN_TEMPLATE_FRAMES and not ref:
                _set_ref(_ref_key(username, action_name, side), seq)
                out["auto_ref_saved"] = True
                out["temporal_note"] = (
                    f"已自动采集本次达标动作（{'左' if side == 'left' else '右'}侧）为您的个人参考模板, "
                    "后续同侧评估将自动做时序对比。")
    except Exception:
        pass
    return out


_load_refs()
_load_protocols()


@app.get("/api/pose/alps")
def get_current_alps(session_id: str = None):
    """返回当前帧的 ALPS 姿态特征(机位鲁棒描述子)。"""
    feat, _ = _alps_snapshot(session_id)
    if feat is None:
        return {"code": 404, "message": "暂无姿态数据，请确保摄像头工作", "data": None}
    return {"code": 200, "message": "获取成功", "data": feat}


@app.get("/api/rehab/protocols")
def rehab_protocols():
    """返回所有"病症->训练方案"数据层(有序动作序列+组次数)。"""
    return {"code": 200, "message": "OK", "data": _PROTOCOLS}


@app.post("/api/rehab/sequence_score")
def sequence_score(req: SequenceScoreRequest, request: Request):
    """TALMA 轻量版: DTW 对齐 参考序列与患者序列(或实时窗口), 返回匹配+时序相似度。"""
    try:
        username = get_current_user(request)
        try:
            side = _normalize_side(req.side)
        except ValueError:
            return {"code": 400, "message": SIDE_VALIDATION_MESSAGE, "data": None}
        if req.reference and len(req.reference) > MAX_SEQUENCE_FRAMES:
            return {"code": 400, "message": f"reference 最多 {MAX_SEQUENCE_FRAMES} 帧", "data": None}
        if req.patient and len(req.patient) > MAX_SEQUENCE_FRAMES:
            return {"code": 400, "message": f"patient 最多 {MAX_SEQUENCE_FRAMES} 帧", "data": None}
        ref_seq = None
        if req.reference:
            ref_seq = alps_lite.sequence_features([_lm33(f) for f in req.reference])
        elif req.reference_action:
            ref_side = _resolve_side(req.reference_action, side)
            saved = _load_ref(username, req.reference_action, ref_side)
            if saved:
                ref_seq = saved
        if not ref_seq:
            return {"code": 400, "message": "缺少参考序列(reference 或 reference_action)", "data": None}

        if req.use_rolling and not req.patient:
            _, raw_seq = _alps_snapshot(req.session_id)
            pat_seq = _downsample_seq(_trim_idle_frames(raw_seq))
        else:
            # 显式传入的 patient 也要走同样的降采样上限，否则 120 帧会做 O(120×m) 的 DTW。
            pat_seq = _downsample_seq(
                alps_lite.sequence_features([_lm33(f) for f in (req.patient or [])]))
        if not pat_seq:
            return {"code": 400, "message": "缺少患者序列(patient 或实时数据)", "data": None}

        res = alps_lite.evaluate_segment(_downsample_seq(ref_seq), _downsample_seq(pat_seq),
                                         penalty=req.penalty, top_percent=req.top_percent)
        return {"code": 200, "message": "OK", "data": res}
    except Exception as e:
        return {"code": 500, "message": f"时序打分失败: {e}", "data": None}


@app.post("/api/rehab/capture_ref")
def capture_ref(request: Request, action_name: str, session_id: str = None, side: str = None):
    """把当前实时滚动窗口保存为当前用户某动作的参考模板, 供 sequence_score 复用。"""
    try:
        side = _normalize_side(side)
    except ValueError:
        return {"code": 400, "message": SIDE_VALIDATION_MESSAGE, "data": None}
    username = get_current_user(request)
    if not username:
        return {"code": 401, "message": "请先登录后采集参考模板", "data": None}
    _, raw_seq = _alps_snapshot(session_id)
    seq = _downsample_seq(_trim_idle_frames(raw_seq))
    if not seq:
        return {"code": 400, "message": "当前没有采集到姿态序列", "data": None}
    side = _resolve_side(action_name, side)
    side_cn = "左" if side == "left" else "右"
    _set_ref(_ref_key(username, action_name, side), seq)
    return {"code": 200, "message": f"已保存动作 [{action_name}] 的{side_cn}侧个人参考序列",
            "data": {"len": len(seq), "side_used": side_cn + "侧"}}


# ========== 康复记录: 保存(含明细) + 查询 ==========
@app.post("/api/rehab/save")
def save_record(request: Request, req: SaveRecordRequest):
    username = get_current_user(request)
    if not username:
        return {"code": 401, "message": "请先登录后保存记录", "data": None}
    try:
        conn = get_db_connection()
        c = conn.cursor()
        current_time = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        detail_json = json.dumps(req.detail, ensure_ascii=False) if req.detail else None
        c.execute("INSERT INTO records (`user`, action, score, time, detail) VALUES (%s, %s, %s, %s, %s)",
                  (username, req.action, req.score, current_time, detail_json))
        conn.close()
        return {"code": 200, "message": "记录保存成功", "data": {"time": current_time}}
    except Exception as e:
        return {"code": 500, "message": f"保存失败：{str(e)}", "data": None}

@app.get("/api/rehab/query")
def query_record(request: Request):
    username = get_current_user(request)
    if not username:
        return {"code": 401, "message": "请先登录后查询记录", "data": None}
    try:
        conn = get_db_connection()
        c = conn.cursor()
        c.execute("SELECT action, score, time, detail FROM records WHERE `user` = %s ORDER BY time DESC", (username,))
        records = []
        for r in c.fetchall():
            detail = None
            if r[3]:
                try:
                    detail = json.loads(r[3])
                except Exception:
                    detail = None
            records.append({"action": r[0], "score": r[1], "time": r[2], "detail": detail})
        conn.close()
        return {"code": 200, "message": "查询成功", "data": records}
    except Exception as e:
        return {"code": 500, "message": f"查询失败：{str(e)}", "data": None}

# ========== 动作库: 查询 / 详情 / 新增 / 修改 / 删除(写操作需登录) ==========
_SUPPORTED_JOINTS = {
    "shoulder", "elbow", "wrist", "hip", "knee", "ankle",
    "ankle_dorsiflexion", "ankle_plantarflexion",
    "main_joint", "shoulder_flexion", "elbow_flexion", "knee_flexion"
}


def _valid_angle_range(value):
    if not isinstance(value, (list, tuple)) or len(value) != 2:
        return False
    try:
        low, high = float(value[0]), float(value[1])
    except (TypeError, ValueError):
        return False
    return math.isfinite(low) and math.isfinite(high) and low <= high


def _validate_action_payload(payload: ActionLibRequest):
    """校验 JSON 字段与关节类型; 返回错误信息或 None。"""
    try:
        standard_pose = json.loads(payload.standard_pose)
        json.loads(payload.error_pose)
        json.loads(payload.recommendation)
    except Exception:
        return "标准角度、错误提示或训练建议 JSON 格式错误"
    if not isinstance(standard_pose, dict):
        return "standard_pose 需为 JSON 对象"
    joint_angles = standard_pose.get("joint_angles", {})
    if not isinstance(joint_angles, dict):
        return "joint_angles 需为 JSON 对象"
    unsupported = [j for j in joint_angles.keys() if j not in _SUPPORTED_JOINTS]
    if unsupported:
        return f"不支持的关节类型：{','.join(unsupported)}"
    for joint, angle_range in joint_angles.items():
        if not _valid_angle_range(angle_range):
            return f"{joint} 的标准区间需为 [最小角度, 最大角度] 数值，且最小值不大于最大值"
    side_joint_angles = standard_pose.get("side_joint_angles")
    if side_joint_angles is not None:
        if not isinstance(side_joint_angles, dict):
            return "side_joint_angles 需为 JSON 对象"
        bad_sides = [side for side in side_joint_angles if side not in VALID_SIDES]
        if bad_sides:
            return "side_joint_angles 只能包含 left 和 right"
        for side, side_ranges in side_joint_angles.items():
            if not isinstance(side_ranges, dict):
                return f"side_joint_angles.{side} 需为 JSON 对象"
            unknown = [joint for joint in side_ranges if joint not in joint_angles]
            if unknown:
                return f"side_joint_angles.{side} 引用了 joint_angles 中不存在的关节：{','.join(unknown)}"
            for joint, angle_range in side_ranges.items():
                if not _valid_angle_range(angle_range):
                    return f"side_joint_angles.{side}.{joint} 的标准区间格式或范围无效"
    return None


def _action_row_to_dict(r):
    return {
        "id": r[0], "name": r[1], "body_part": r[2], "disease_stage": r[3],
        "target_muscles": r[4], "standard_points": r[5], "contraindications": r[6],
        "standard_pose": json.loads(r[7]), "error_pose": json.loads(r[8]),
        "recommendation": json.loads(r[9]), "difficulty": r[10], "create_time": r[11],
        "reference_source": (r[12] if len(r) > 12 else None)
    }


@app.get("/api/action_lib/list")
def list_action_lib(body_part: str = None):
    try:
        conn = get_db_connection()
        c = conn.cursor()
        if body_part:
            c.execute("SELECT * FROM rehab_action_lib WHERE body_part = %s", (body_part,))
        else:
            c.execute("SELECT * FROM rehab_action_lib")
        actions = [_action_row_to_dict(r) for r in c.fetchall()]
        conn.close()
        return {"code": 200, "message": "查询成功", "data": actions}
    except Exception as e:
        return {"code": 500, "message": f"查询失败：{str(e)}", "data": None}

@app.get("/api/action_lib/detail/{action_id}")
def get_action_detail(action_id: str):
    try:
        conn = get_db_connection()
        c = conn.cursor()
        c.execute("SELECT * FROM rehab_action_lib WHERE id = %s", (action_id,))
        r = c.fetchone()
        conn.close()
        if not r:
            return {"code": 404, "message": "动作不存在", "data": None}
        return {"code": 200, "message": "查询成功", "data": _action_row_to_dict(r)}
    except Exception as e:
        return {"code": 500, "message": f"查询失败：{str(e)}", "data": None}

@app.post("/api/action_lib/add")
def add_action(req: ActionLibRequest, request: Request):
    username = get_current_user(request)
    if not username:
        return {"code": 401, "message": "请先登录后管理动作库", "data": None}
    err = _validate_action_payload(req)
    if err:
        return {"code": 400, "message": err, "data": None}
    try:
        action_id = str(uuid.uuid4())
        create_time = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        conn = get_db_connection()
        c = conn.cursor()
        c.execute("""
            INSERT INTO rehab_action_lib
            (id, name, body_part, disease_stage, target_muscles, standard_points,
             contraindications, standard_pose, error_pose, recommendation, difficulty, create_time, reference_source)
            VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s)
        """, (action_id, req.name, req.body_part, req.disease_stage, req.target_muscles,
              req.standard_points, req.contraindications, req.standard_pose,
              req.error_pose, req.recommendation, req.difficulty, create_time, req.reference_source))
        conn.close()
        _invalidate_eval_std(req.name)
        _invalidate_action_standards()
        return {"code": 200, "message": "新增动作成功", "data": {"action_id": action_id}}
    except pymysql.IntegrityError:
        return {"code": 400, "message": "同名动作已存在", "data": None}
    except Exception as e:
        return {"code": 500, "message": f"新增失败：{str(e)}", "data": None}

@app.put("/api/action_lib/update/{action_id}")
def update_action(action_id: str, req: ActionLibRequest, request: Request):
    username = get_current_user(request)
    if not username:
        return {"code": 401, "message": "请先登录后管理动作库", "data": None}
    err = _validate_action_payload(req)
    if err:
        return {"code": 400, "message": err, "data": None}
    try:
        conn = get_db_connection()
        c = conn.cursor()
        c.execute("SELECT name FROM rehab_action_lib WHERE id = %s", (action_id,))
        row = c.fetchone()
        if not row:
            conn.close()
            return {"code": 404, "message": "动作不存在", "data": None}
        old_name = row[0]
        if req.name != old_name:
            c.execute("SELECT id FROM rehab_action_lib WHERE name = %s AND id != %s", (req.name, action_id))
            if c.fetchone():
                conn.close()
                return {"code": 400, "message": "同名动作已存在", "data": None}
        c.execute("""
            UPDATE rehab_action_lib
            SET name=%s, body_part=%s, disease_stage=%s, target_muscles=%s,
                standard_points=%s, contraindications=%s, standard_pose=%s,
                error_pose=%s, recommendation=%s, difficulty=%s, reference_source=%s
            WHERE id=%s
        """, (req.name, req.body_part, req.disease_stage, req.target_muscles,
              req.standard_points, req.contraindications, req.standard_pose,
              req.error_pose, req.recommendation, req.difficulty, req.reference_source, action_id))
        conn.close()
        _invalidate_eval_std(old_name)
        _invalidate_eval_std(req.name)
        _invalidate_action_standards()
        return {"code": 200, "message": "修改动作成功", "data": {"action_id": action_id}}
    except Exception as e:
        return {"code": 500, "message": f"修改失败：{str(e)}", "data": None}

@app.delete("/api/action_lib/delete/{action_id}")
def delete_action(action_id: str, request: Request):
    username = get_current_user(request)
    if not username:
        return {"code": 401, "message": "请先登录后管理动作库", "data": None}
    try:
        conn = get_db_connection()
        c = conn.cursor()
        c.execute("SELECT name FROM rehab_action_lib WHERE id = %s", (action_id,))
        row = c.fetchone()
        if not row:
            conn.close()
            return {"code": 404, "message": "动作不存在", "data": None}
        c.execute("DELETE FROM rehab_action_lib WHERE id = %s", (action_id,))
        conn.close()
        _invalidate_eval_std(row[0])
        _invalidate_action_standards()
        return {"code": 200, "message": f"已删除动作 {row[0]}", "data": {"action_id": action_id}}
    except Exception as e:
        return {"code": 500, "message": f"删除失败：{str(e)}", "data": None}


@app.post("/api/rehab/evaluate")
def evaluate_action(req: EvaluateRequest, request: Request):
    try:
        side = _normalize_side(req.side)
    except ValueError:
        return {"code": 400, "message": SIDE_VALIDATION_MESSAGE, "data": None}
    eval_result = evaluate_action_internal(req.action_name, req.angle_data, get_current_user(request), side)
    if not eval_result:
        return {"code": 404, "message": f"未找到{req.action_name}的康复标准", "data": None}
    return {"code": 200, "message": "动作评估成功", "data": eval_result}


# ========== 静态文件白名单(不再把整个项目目录暴露为站点) ==========
_ALLOWED_STATIC = {"index.html", "login.html", "logo1.jpg"}
# 本地直接 `python zitaishibie.py` 时也把前端姿态资产按白名单发给浏览器；
# 字典 key 精确匹配请求文件名，真正参与拼路径的是这里写死的常量文件名，
# 用户输入不会进入文件系统路径。生产环境仍可由 nginx 直接托管。
_ALLOWED_MEDIAPIPE = {
    "vision_bundle.mjs": ("vision_bundle.mjs", "application/javascript"),
    "vision_wasm_internal.js": ("vision_wasm_internal.js", "application/javascript"),
    "vision_wasm_internal.wasm": ("vision_wasm_internal.wasm", "application/wasm"),
    "vision_wasm_nosimd_internal.js": ("vision_wasm_nosimd_internal.js", "application/javascript"),
    "vision_wasm_nosimd_internal.wasm": ("vision_wasm_nosimd_internal.wasm", "application/wasm"),
    "pose_landmarker_lite.task": ("pose_landmarker_lite.task", "application/octet-stream"),
}

def _serve_static(name: str):
    path = os.path.join(BASE_DIR, name)
    if name not in _ALLOWED_STATIC or not os.path.exists(path):
        return JSONResponse(status_code=404,
                            content={"code": 404, "message": "Not Found", "data": None})
    if name == "login.html" or name == "index.html":
        return FileResponse(path, headers={"Cache-Control": "no-cache"})
    # jpg 已压缩，别再过 gzip；显式 identity 让 GZipMiddleware 跳过。
    return FileResponse(path, headers={"Cache-Control": "public, max-age=86400",
                                       "Content-Encoding": "identity"})

@app.get("/")
def serve_index():
    return _serve_static("index.html")

@app.get("/index.html")
def serve_index_html():
    return _serve_static("index.html")

@app.get("/login.html")
def serve_login_html():
    return _serve_static("login.html")

@app.get("/logo1.jpg")
def serve_logo():
    return _serve_static("logo1.jpg")


@app.get("/mediapipe/{filename}")
def serve_mediapipe(filename: str):
    allowed = _ALLOWED_MEDIAPIPE.get(filename)
    if allowed is None:
        return JSONResponse(status_code=404,
                            content={"code": 404, "message": "Not Found", "data": None})
    stored_name, media_type = allowed
    path = os.path.join(BASE_DIR, "mediapipe", stored_name)
    if not os.path.isfile(path):
        return JSONResponse(status_code=404,
                            content={"code": 404, "message": "Not Found", "data": None})
    # wasm/模型是二进制大文件：identity 告诉 GZipMiddleware 不要每次压缩，长缓存可减少重拉。
    return FileResponse(path, media_type=media_type,
                        headers={"Cache-Control": "public, max-age=86400",
                                 "Content-Encoding": "identity"})

# ====================== 一键启动 + 自动打开前端 ======================
if __name__ == "__main__":
    HOST = "127.0.0.1"
    PORT = 8000

    def _open_browser():
        try:
            webbrowser.open(f"http://{HOST}:{PORT}/")
        except Exception:
            pass

    if os.getenv('NO_BROWSER', '0') != '1':
        threading.Timer(2.0, _open_browser).start()

    uvicorn.run(app, host=HOST, port=PORT, log_level="error")
