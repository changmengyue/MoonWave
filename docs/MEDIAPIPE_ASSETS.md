# 前端姿态资产（MediaPipe）

浏览器端姿态估计依赖以下 MediaPipe 资产。它们**不是本项目的代码**，版权归 Google（Apache-2.0），随仓库分发时请遵守其许可证。

## 需要的文件

放在项目根目录的 `mediapipe/` 下：

| 文件 | 大小(约) | 说明 |
|---|---|---|
| `pose_landmarker_lite.task` | 5.7 MB | 姿态关键点模型（lite） |
| `vision_bundle.mjs` | 137 KB | MediaPipe Tasks-Vision 的 ES Module 打包文件 |
| `vision_wasm_internal.js` | 205 KB | SIMD 版 wasm 加载器 |
| `vision_wasm_internal.wasm` | 9.4 MB | SIMD 版 wasm 运行时 |
| `vision_wasm_nosimd_internal.js` | 205 KB | 非 SIMD 版加载器 |
| `vision_wasm_nosimd_internal.wasm` | 9.3 MB | 非 SIMD 版运行时 |

## 版本说明

| 组件 | 版本 | 备注 |
|---|---|---|
| 后端 Python 包 `mediapipe` | **0.10.9** | 与本仓库联调通过（`requirements.txt` 限定 `>=0.10,<0.11`） |
| 前端 JS 资产（`vision_bundle.mjs` + wasm） | **`@mediapipe/tasks-vision` 0.10.x** | 打包文件已压缩，**未内嵌可读的版本号**，无法精确到补丁号；按 0.10 线选取 |
| 模型 `pose_landmarker_lite.task` | 与上述 tasks-vision **同期** | Pose Landmarker lite 模型 |

> 由于压缩产物里没有版本字符串，这里只能标注到 **0.10.x**。若你需要精确版本，建议直接以官方最新 **0.10.x** 重新拉取并覆盖 `mediapipe/`（前后端保持在 0.10 线即可），或与后端 `mediapipe` 版本保持一致。

### 如何更新到最新 0.10.x

```bash
# 1) 取前端 JS 资产(以 npm 包为例)
npm pack @mediapipe/tasks-vision@0.10
tar -xzf mediapipe-tasks-vision-0.10.*.tgz
# package/vision_bundle.mjs 与 package/wasm/vision_wasm_*_internal.{js,wasm} 即为所需文件

# 2) 取姿态模型(官方模型库中的 pose_landmarker_lite.task)

# 3) 覆盖本仓库 mediapipe/ 下的同名文件即可
```

## 前端如何引用

`index.html` 中的模块脚本：

```js
const { FilesetResolver, PoseLandmarker } = await import('/mediapipe/vision_bundle.mjs');
const vision = await FilesetResolver.forVisionTasks('/mediapipe');   // 注意：不带结尾斜杠
window.__mpPoseLandmarker = await PoseLandmarker.createFromOptions(vision, {
  baseOptions: { modelAssetPath: '/mediapipe/pose_landmarker_lite.task', delegate: 'GPU' },
  runningMode: 'VIDEO',
  numPoses: 1,
  /* ... */
});
```

> `FilesetResolver.forVisionTasks(base)` 会拼接 `${base}/vision_wasm_internal.(js|wasm)`，因此 `base` 传 `/mediapipe`（不要带结尾斜杠）。

## Web 服务器要求（重要）

浏览器会因 MIME 类型不正确而拒绝加载。请确保：

| 扩展名 | 需返回的 `Content-Type` |
|---|---|
| `.mjs` | `application/javascript` |
| `.wasm` | `application/wasm` |
| `.task` | `application/octet-stream` 即可（前端用 `fetch` 取二进制） |

nginx 示例片段：

```nginx
location /mediapipe/ {
    alias /path/to/MoonWave/mediapipe/;
    types {
        application/javascript mjs;
        application/wasm       wasm;
    }
    default_type application/octet-stream;
}
```

前端只在进入「实时评估」页时才加载这些资产（首页/方案/动作库不下载，约 15 MB）。
如果本地直接用 `python zitaishibie.py` 或 `uvicorn zitaishibie:app` 启动，不需要再配 nginx：
后端也提供按文件名白名单的 `/mediapipe/{file}` 路由，并返回正确 MIME 与 `Cache-Control`。
生产环境仍推荐上面的 nginx 直出方式，减少 Python 进程转发大文件的开销。

## 从哪里获取

这些资产来自 Google 的 MediaPipe Tasks-Vision：

1. **`vision_bundle.mjs` 与 wasm 运行时**：来自 npm 包 `@mediapipe/tasks-vision`（解包后 `vision_bundle.mjs` 及 `wasm/` 目录下的 `vision_wasm_internal.*`、`vision_wasm_nosimd_internal.*`）。
2. **姿态模型 `pose_landmarker_lite.task`**：MediaPipe Pose Landmarker 的模型文件（官方模型库 / Tasks-Vision 模型页提供）。

> 建议**自托管**这些文件（放在本站 `mediapipe/` 下），而不是依赖第三方 CDN，以避免网络不可达导致姿态功能失效。

## 回退机制

若浏览器端无法加载上述资产（或初始化失败），前端会自动回退到**逐帧上传图片 → 服务端 MediaPipe 推理**的方式。此时需要服务端也安装并可运行 `mediapipe`（见 `requirements.txt`）。
