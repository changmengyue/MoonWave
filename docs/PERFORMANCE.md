# 性能与运行时优化记录（2026-12-21）

基线：`main` @ `dbb8bd2`（远端最新，已有 40 个 pytest）。
优化分支：`perf/runtime-20261221`。
下面全部是**本机实测**（Windows、Python 3.11.4、numpy 2.4.3、Node 26.13.1），
同一台机器、同一虚拟环境、同一份基准脚本前后对比；**没有在云服务器或公网压测**，
不能把本机数字直接当成线上承载能力。

## 一句话结论

最贵的热路径是「有个人参考模板后，每次姿态上报都跑一遍 40×40×294 的纯 Python DTW」。
把它向量化后，单次评估热路径从约 **50 ms 降到 2.7 ms**；同时把每帧响应从约 **11.4 KB
降到约 1 KB**，把约 **15 MB** 的前端姿态资产从首屏改为按需加载，并让只走浏览器主路径时
后端不再在启动时加载 cv2 / mediapipe（本机冷启动 import 中位数 14.98 s → 0.65 s）。

## 微基准（`benchmarks/bench_hotpath.py`，中位数 ms）

同一对 `--repeat 10` 运行，暖机后取中位数；微基准会受本机负载影响，看量级而非小数末位。

| 用例 | 基线 main | 优化后 | 约提速 |
|---|---:|---:|---:|
| `compute_alps_feature` 单帧 | 0.117 | 0.049 | 2.4× |
| `sequence_features` 40 帧 | 4.927 | 2.055 | 2.4× |
| `dtw_align` 40×40 | 44.642 | 1.374 | 32.5× |
| `evaluate_segment` 40×40 | 47.486 | 1.897 | 25.0× |
| `_trim_idle_frames` 120×294 | 2.789 | 0.718 | 3.9× |
| 裁剪 + 降采样滚动窗口 | 2.767 | 0.715 | 3.9× |
| **`evaluate_action_internal` 完整热路径** | **49.983** | **2.699** | **18.5×** |

做了什么：

- `alps_lite.py`：有 numpy 时，成对余弦用归一化矩阵乘法一次算完；没装 numpy 仍走
  纯标准库回退，并预计算每帧模长。ALPS 的 14×14 全身矩阵只算上三角并镜像，左右臂
  直接取全身子矩阵，不再重复算 2×49 个点积。
- `zitaishibie.py`：`_trim_idle_frames` 用 numpy 求相邻帧差；裁剪/降采样前只在锁内
  做窗口快照，耗时计算移出锁；标准目标表在动作库增删改后失效重建。

等价性由 `tests/test_alps_engine.py` 锁定：200 组随机骨骼（含零向量）逐值对比旧的
直接实现；向量化与纯 Python 回退的 DTW 路径、成本和 top-N 相似度一致（成本浮点差 <1e-9，
相似度保留 4 位小数一致）。

## 接口热路径（进程内 TestClient，假 DB，n=30 中位数）

| 场景 | 耗时 ms | 响应体 bytes |
|---|---:|---:|
| 基线：带 token + 动作名 + 已有参考模板的 `analyze_landmarks` | 47.38 | 11393 |
| 优化后：同一请求（默认参数，保持兼容） | 6.33 | 11393 |
| 优化后：新前端实际请求（`session_id` + `include_alps:false`） | 4.93 | **991** |

- 无动作名的纯角度请求基本不变（2.76 → 2.74 ms），说明常量开销没有变差。
- 新前端每帧响应体从 11393 bytes 降到 991 bytes（约 **−91%**，11.5× 更小）：后端内部
  仍计算 ALPS/时序分，但不再把两份 294 维特征 JSON 回传给页面（页面从未使用它们）。
- 这是假 DB 的进程内测量，不含真实 MySQL/网络/摄像头；令牌查询此前每帧一次，现在
  默认 `TOKEN_CACHE_SECONDS=30` 内最多一次（`tests/test_runtime_optimizations.py` 用
  SQL 计数验证），因此真实环境的收益还包含省下的数据库连接与往返。

## 启动与首屏

| 指标 | 基线 main | 优化后 | 说明 |
|---|---:|---:|---|
| 冷进程 `import zitaishibie`（4 次中位数） | 14.98 s | 0.65 s | 本机实际安装 cv2/mediapipe；基线在 import 时创建 MediaPipe Pose |
| 首页加载的 MediaPipe 资产 | 约 15 MB | 0（进入实时评估才下载） | 模型 5.78 MB + wasm 9.42 MB + loader/bundle ≈ 15.5 MB |

- 后端把 `import cv2` / `import mediapipe` 与 `Pose(...)` 初始化延迟到图片评估或逐帧
  回退接口首次被调用时。实测新进程 import 后 `sys.modules` 里没有 `cv2` / `mediapipe`。
- 前端 `ensurePoseReady()` 在进入「实时评估」页时才动态 import MediaPipe 模块；
  GPU 初始化失败仍会降级 CPU，失败仍回退服务端逐帧推理。Node 运行时测试验证了
  「只执行模块脚本不会触发 import，重复调用只初始化一次」。
- 真实无头 Edge 159（CDP + 假 DB）实测：首页登录后只请求 `/logo1.jpg`、`/api/user/info`、
  `/api/user/profile`；点「肩周炎」渲染出 4 张方案卡片，期间 `/mediapipe/` 请求为 0；
  执行 `switchTab('core')` 后才出现 4 个姿态资产请求（bundle / wasm loader / wasm / model，
  `encodedBodySize` 合计 15,548,428 bytes），`window.__mpPoseReady === true`，控制台错误 0。

## 前端每帧开销

- 只在拿到新 landmarks 时绘制骨架：从 60 次/秒的 rAF 清屏 + 重绘，降为约 15 次/秒的新结果绘制。
- canvas 只在视频尺寸变化时改 `width/height`（赋值会重置画布）；16 条连线合并成一条 path
  一次 stroke，33 个点一次 fill。
- 结果 DOM 合并重绘：最多 5 次/秒，内容相同不重绘；语音只在动作或达标状态切换时播报
  （另有 1.5 s 冷却），不再每帧 `speechSynthesis.cancel() + speak()`。
- 本地检测或判定请求在途时不再发起下一帧；停止摄像头/切页后用 run id 丢弃旧回包；
  服务端回退上传同样同一时刻最多一帧在途。
- gzip 中间件压缩 HTML/JSON（>1 KB）；`/mediapipe/` 的 wasm/模型和 jpg 显式
  `Content-Encoding: identity`，不会被无用压缩；后端也按白名单直接提供 `/mediapipe/`，
  本地 `python zitaishibie.py` 不再依赖 nginx 才能走浏览器本地姿态估计。

## 正确性与安全顺带修复

- **实时窗口隔离**：此前所有用户共用一个 `latest_alps_seq`/`latest_alps_feature`，多人同时练
  会互相混帧，auto_ref 甚至可能把别人的动作存成自己的模板。新前端每次启动摄像头生成
  `session_id`；后端按会话保存窗口，默认 TTL 300 s、最多 32 个（LRU 淘汰）。
  不传 `session_id` 的旧客户端仍走原全局窗口，保持兼容。
- 动作库增删改后同步失效 `_ACTION_STD`，不再用启动时的旧目标表。
- 参考模板 JSON 原子写入 + 可重入锁、按用户/动作/侧别隔离；`talma_refs.json` 加入 `.gitignore`。
- 密码从单轮 `sha256(salt+password)` 升级为 PBKDF2-HMAC-SHA256（默认 600,000 次，
  `hmac.compare_digest` 比较）；旧哈希在登录成功后透明升级。新增 `POST /api/user/logout`
  真正删除 token 并使缓存立即失效（前端退出时调用）。
- `analyze_landmarks` 校验有限数值；显式 `patient` 序列也走 40 帧降采样；原始序列上限
  600 帧，防止超大请求把 DTW 拖死。
- lifespan 替代已弃用的 `@app.on_event("startup")`，启动不再产生 FastAPI 弃用告警。

## 可调参数

| 环境变量 | 默认 | 作用 |
|---|---:|---|
| `TOKEN_CACHE_SECONDS` | 30 | token 查询短缓存；0 关闭。直接改数据库撤销 token 最多滞后该秒数，登出/改名会立即清缓存 |
| `ALPS_SESSION_TTL_SECONDS` | 300 | 会话窗口过期时间；≤0 不按时间过期（仍受容量上限约束） |
| `ALPS_MAX_SESSIONS` | 32 | 会话窗口容量上限（LRU） |
| `PASSWORD_HASH_ITERATIONS` | 600000 | 新密码哈希的 PBKDF2 迭代次数（下限 10000，改大后旧哈希登录时自动升级） |

## 复现

```bash
python benchmarks/bench_hotpath.py --repeat 10
python benchmarks/bench_hotpath.py --repeat 30 --json
python -m pytest -q -p no:cacheprovider
node --test tests/frontend_runtime.test.mjs
```

- `pytest` 在检测到 Node 18+ 时会自动执行前端运行时测试；没有 Node 则跳过该一条。
- 基线数字用 detached worktree 检出 `dbb8bd2` 后运行同一份 `benchmarks/bench_hotpath.py`
  得到；基线硬依赖 cv2/mediapipe，基准过程用 MagicMock 替身避免把模型初始化耗时混入
  算法计时（不改变纯 Python 算法结果）。
- 启动 import 对比没有使用替身，直接使用本机实际安装的 cv2/mediapipe。
- 本次没有做：真实摄像头完整训练链路的人工验收、真实 MySQL/云服务器压测、线上发布。
