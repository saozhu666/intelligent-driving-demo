# MS-ADAS Cockpit — First-Person Multisensory Perception & Uncertainty-Aware Takeover (TOR) Demo

> **Live demo: [saozhu666.github.io/intelligent-driving-demo](https://saozhu666.github.io/intelligent-driving-demo/multisensory_adas_demo.html)** · [MIT License](LICENSE)

**One question drives this project: under what conditions should an assisted-driving system hand control back to the human — and how much time does the driver actually have left?**

MS-ADAS Cockpit is an interactive demo and analysis tool for first-person, multisensory road perception and uncertainty-aware human-machine takeover requests (TOR). It pairs a controllable in-browser simulation sandbox with an offline analyzer for real dashcam footage; both sides share the same fusion/gating formulas and the same JSON contract, so decisions made in the sandbox can be compared frame-by-frame with decisions replayed from real video.

## Highlights

- **Four-modality sensor fusion** — vision, audio, kinematics and driver monitoring (DMS) unified in one validated `MultiSensoryFrame` contract (range-checked confidence, visibility, friction, attention and azimuth fields).
- **Uncertainty gating with a dynamic takeover time budget** — a fused confidence score `C_total` (vision/audio/friction weighted, with a cross-modal conflict penalty) drives TOR triggering; the time budget adapts to driver attention: `T_budget = 4.00 + (100 − attention) × 0.03` seconds.
- **Visible four-state machine** — `CRUISE_ASSIST → ADVISORY_ACTION → TOR_WARNING → MANUAL_TAKEOVER`, with minimum-risk maneuver (MRM) braking if the driver does not respond in time, and a post-run safety debrief (reaction time, min TTC, max G).
- **Three scripted edge-case scenarios** — blind-spot cut-in at an urban intersection, rain-night glare on a low-friction surface, and a construction detour with a distracted driver.
- **Real dashcam pipeline** — `tools/dashcam_multimodal_tor_analyzer.py` extracts real optical metrics with OpenCV (brightness, overexposure ratio, Laplacian sharpness, frame-difference motion), audio features with FFmpeg (RMS/peak levels, 1.5–4.5 kHz band energy), and VLM semantic inference, then exports a `*_tor_analysis.json` that the web demo replays through the exact same dashboard and state machine.

## Tech

Single-file front end (vanilla HTML/CSS/JavaScript, zero build, zero external dependencies) + Python 3 / OpenCV / FFmpeg offline analysis scripts.

## Author

Built by Lingjun Zhu ([@saozhu666](https://github.com/saozhu666)), a transportation engineering undergraduate at Harbin Institute of Technology (Weihai), exploring how AI agents can build real, verifiable engineering simulations.

---

中文文档在下方 · Full documentation (in Chinese) below.

# MS-ADAS Cockpit · 第一视角多感官路况识别与 TOR 接管演示

> 单文件前端（原生 HTML / CSS / JavaScript，零构建、零外部依赖）+ 离线视频分析脚本（Python 3 / OpenCV / FFmpeg）。
> 面向一个问题：**辅助驾驶在什么条件下应当把控制权交还给人，以及驾驶员还剩多少时间。**

[**在线打开演示**](https://saozhu666.github.io/intelligent-driving-demo/multisensory_adas_demo.html) · [MIT License](LICENSE)

## 项目简介

面向智能驾驶第一视角多感官路况识别与**不确定性感知人机接管（TOR, Takeover Request）**的交互式演示与实拍分析工具。

仓库包含两条互补链路：浏览器内的**可控交互沙盒**（参数可调、剧本可复现、状态机可见），以及**实拍行车记录仪视频的离线分析脚本**（真实光学指标 + 声学峰值 + 视觉语言模型推理）。两者共用同一套 `C_total` / `T_budget` 公式与同一份 JSON 契约，因此沙盒里的状态机行为与真实片段回放时的判定可以逐项对照（冲突判定在两侧按各自可得的信号实现，差异见下表）。

---

## 核心亮点与技术架构

### 1. 四模态感知融合

统一的数据包契约是 `MultiSensoryFrame`：视觉 / 听觉 / 运动学 / DMS 四组字段，附带 `scene` 场景上下文。`MultiSensoryFrame.validate()` 对关键量纲做区间校验（`visibility_score`、`lane_confidence`、`confidence` ∈ [0,1]；`azimuth_deg` ∈ [0,360]；`intensity_db` ∈ [30,100]；`road_friction_mu` ∈ [0.2,0.9]；`attention_score` ∈ [0,100]；`dominant_event` 与 `state` 为固定枚举）。

| 模态 | 沙盒数据源（`SensorSimEngine`） | 实拍数据源（`dashcam_multimodal_tor_analyzer.py`） | 关键字段 |
| --- | --- | --- | --- |
| 视觉 / VISION | 剧本参数化的能见度、车道置信度、ODD 状态与目标列表 | VLM 语义输出 + 真实光学指标：平均亮度、过曝占比（灰度 ≥ 245）、Laplacian 方差（清晰度）、帧间平均绝对差（运动强度） | `visibility_score` `lane_confidence` `odd_in_domain` `hazards[]` |
| 听觉 / AUDIO | 剧本事件：S01 右前 45° 鸣笛（86 dB 附近）、S02 胎啸（352°）、S03 低置信环境声 | FFmpeg 抽 16 kHz 单声道音轨 → RMS / 峰值 / 波峰因子 / 1.5–4.5 kHz 频段能量占比 | `dominant_event` `azimuth_deg` `intensity_db` `confidence` |
| 运动学 / KINEMATICS | 简化纵向/横向物理：车速、纵向与横向 G、路面附着 μ、最小 TTC | μ 取 VLM 的 `road_friction_est`；运动强度用帧间像素差作代理 | `road_friction_mu` `min_ttc_sec` `speed_kmh` `accel_long_g` `accel_lat_g` |
| DMS / 驾驶员 | 注意力分值派生视线与握持状态（含正弦眨眼扰动），受底部滑块实时调节 | 单值 `attention_score`（`--dms-attention`，默认 80）→ `state` 阈值映射 | `attention_score` `state` `gaze_on_road` `hands_on_wheel` |

声学事件在 UI 上以**按方位角旋转的雷达指针**呈现（`azimuth_deg` 直接驱动 `rotate()`），分贝值决定频谱条高度，事件类型（非 `none`）驱动 `ALERT` 标签。

### 2. 不确定性门控与动态接管时间窗

融合置信度（前端 `FusionAndGateCore.computeFusion` 与脚本 `evaluate_uncertainty_and_tor` 的三项权重与罚分完全一致，只有冲突信号来源不同）：

```text
C_total = 0.45 · visibility_score · lane_confidence
        + 0.25 · audio_conf
        + 0.30 · min(1, road_friction_mu / 0.8)
        − Penalty

audio_conf = 0.85（有音轨） / 0.60（无音轨）
Penalty    = 0.35（存在严重跨模态冲突，前端与脚本一致）
```

动态接管时间窗（秒），驾驶员越分心窗口越长：

```text
T_budget = 4.00 + (100 − DMS_attention) × 0.03
```

例：`DMS_attention = 82 → T_budget = 4.54 s`；`60 → 5.20 s`；`35 → 5.95 s`。

| 判定项 | 前端（沙盒） | 分析脚本（实拍） |
| --- | --- | --- |
| 视觉-听觉冲突 | 视觉清晰（`vis ≥ 0.68` 且 `lane ≥ 0.62` 且无 glare/surface 类目标）但持续存在强声学告警（事件非 `none`、`intensity_db ≥ 82`、`confidence ≥ 0.70`），张力累计 **≥ 1.2 s** 后成立 | 出现 `audio_spike` 且 `estimated_spl_db ≥ 76` 且视觉无高危目标（`risk_level` 非 high 且类型非 `other`） |
| 附着 / 动力学冲突 | `μ ≤ 0.38` 且相对基线的 `Δμ ≥ 0.18`（基线随 `μ > 0.55` 时的当前值缓慢回归） | 无独立项（改用下方光学自检） |
| 光学自检冲突 | 无独立项（眩光以 `hazards` 中 `glare` 类型参与判定） | VLM 声称 `visibility_score ≥ 0.80`，但底层 `glare_ratio ≥ 0.18` |
| 严重冲突（计入 −0.35） | 上述任一成立 | 上述任一成立 |
| TOR 触发条件 | `C_total < 0.65` **或** `odd_in_domain === false` **或** 严重冲突 | 同左；另加 VLM 主动返回 `ai_can_handle = false` |
| 状态退出门限 | 硬不确定消失并持续 **0.9 s** 才撤销接管请求；`C_total < 0.78` 或存在声学事件 → 降级到 ADVISORY，否则回 CRUISE | `tor_reasons` 为空时：有目标或有声学峰值 → ADVISORY，否则 CRUISE |
| ADVISORY 保持条件 | `C_total < 0.79` 或声学事件非 `none` 或存在目标 或 `attention < 55` 或 `lane_confidence < 0.55` | 更窄：`tor_reasons` 为空且（存在 `hazards` 或 `audio_spike`）→ ADVISORY，否则 CRUISE_ASSIST |

状态机为四态：`CRUISE_ASSIST`（巡航辅助）→ `ADVISORY_ACTION`（建议动作）→ `TOR_WARNING`（接管警告，倒计时 = `T_budget`）→ `MANUAL_TAKEOVER`（人工接管）；`TOR_WARNING` 中倒计时归零即进入 `MANUAL_TAKEOVER` 且 `manualSource = 'timeout'`。

### 3. 两种运行模式

**① 交互仿真沙盒**（默认模式，`交互仿真`）

- 3 个长尾高风险剧本：`S01` 城市路口盲区鬼探头（12.0 s）、`S02` 雨夜眩光低附着路面（10.5 s）、`S03` 临时施工改道 + 驾驶员分心（12.0 s），初始参数见「快速开始」中的剧本表。
- 第一视角 canvas 场景：透视路面与车道线、雨幕、眩光光斑、锥桶、前视目标框（标签含距离与 TTC）、规划走廊轨迹带、G-G 圆、暗角与扫描线。
- 纯 Web Audio 合成座舱告警：S01 双音鸣笛（440 / 554 Hz sawtooth，双脉冲）、S02 带通噪声胎啸（2450 → 1750 Hz）叠加 2300 Hz 单音、TOR 双频蜂鸣（880 / 1320 Hz，1.25 s 间隔），主增益 0.24，`AudioContext` 在首次交互后解锁。
- 人工接管双通道：键盘按住 `A/S/D` 或 `←/↓/→`，或按住屏幕虚拟按钮（左偏 / 刹车 / 右偏）；刹车减速度 5.6 m/s²，滑行 0.55 m/s²。
- 接管超时 → **MRM 最小风险制动**：清空操控输入后以 5.8 m/s² 自动减速至停稳，随后自动弹出复盘卡。
- 事后安全复盘报告：RESULT GRADE（安全避险 / 惊险通过 / 接管超时（MRM），判定阈值为 `maxG > 0.55 g` 或 `min-TTC < 0.8 s`）、反应时间（对照 2.0–4.0 s 常见人因区间）、过程最小 TTC、最大 G。
- 底部 DEBUG 抽屉可实时查看当前 `MultiSensoryFrame` 与门控快照的 JSON。

**② 真实视频 + 多模态 JSON 同步回放**（`真实视频复盘`）

- 顶部胶囊切换；切入时暂停仿真时钟、隐藏虚拟操控与底部滑块，退出时恢复 3 剧本与键盘接管，互不干扰。
- 通过文件选择或拖拽导入本地 `.mp4/.webm` 视频（`URL.createObjectURL`）与 `*_tor_analysis.json`；支持只导入 JSON（此时用代理行车画面渲染）。
- `VideoReplayController` 以 `video.currentTime` 找最近邻 `frames[i]`，适配成 `(frame, gateSnapshot, evaluatorStub)` 后**直接复用**右侧融合仪表盘、四态状态机、决策建议卡、四模态卡片与事件日志，不另造一套 UI。
- 主视窗叠加透明 AR-HUD：目标 `note`、`concrete_advice`、`VIS/LANE · dB · SYNC/CONFLICT` 与 TOR 红色边缘光晕。
- 底部时间轴切换为视频进度条，可点击任意位置 seek；`tor_events[]` 全部渲染为可点击红点，点击跳转 `max(0, timestamp_sec − 1.5)` 秒复盘接管瞬间。
- 内置 12 s / 13 帧零依赖样例（正常巡航 → 盲区鸣笛建议 → 夜间强眩光触发 TOR → 减速恢复），未载入视频时画面带 `SAMPLE REPLAY · 未载入视频` 水印。

---

## 目录结构

```text
intelligent-driving-demo/
├── multisensory_adas_demo.html              # 单文件前端：交互仿真沙盒 + 视频/JSON 回放（HTML+CSS+JS 内联，无外链）
├── tools/
│   └── dashcam_multimodal_tor_analyzer.py   # 离线分析：抽帧 + 声学 + VLM 推理 + 门控，导出 *_tor_analysis.json
├── LICENSE                                  # MIT
└── README.md
```

仓库没有构建产物、`package.json` 或 `requirements.txt`：前端零依赖，脚本依赖见下节。

---

## 快速开始

### 1. 浏览器内体验沙盒与内置回放样例

直接用浏览器打开 `multisensory_adas_demo.html`（双击即可，`file://` 协议可用，页面不发起任何网络请求）。加载后默认进入 `交互仿真` 并自动播放 `S01`；点顶部 `真实视频复盘` 胶囊会自动载入 12 s 内置样例，无需准备视频文件。

想用本地服务器也可以：

```bash
python -m http.server 8000
# 打开 http://127.0.0.1:8000/multisensory_adas_demo.html
```

**快捷键（`交互仿真`）**

| 按键 | 作用 | 生效条件 |
| --- | --- | --- |
| `SPACE` | 请求 / 确认人工接管 | 复盘弹窗未打开时随时可用 |
| `P` | 播放 / 暂停仿真时钟 | — |
| `R` | 重置当前剧本 | — |
| `A` / `←` | 按住左偏 | 仅在 `ADVISORY_ACTION` / `TOR_WARNING` / 人工接管态 |
| `S` / `↓` | 按住刹车（5.6 m/s²） | 同上 |
| `D` / `→` | 按住右偏 | 同上 |
| `ESC` | 关闭复盘弹窗 | 复盘弹窗打开时 |

**快捷键（`真实视频复盘`）**

| 按键 | 作用 |
| --- | --- |
| `SPACE` | 视频播放 / 暂停 |
| `←` / `→` | 后退 / 前进 1 秒 |
| `P` | 视频播放 / 暂停 |
| `R` | 回到 0 秒 |

**三个剧本的初始条件与触发时刻**

| 剧本 | 时长 | 注意力 | 能见度 | 车道置信度 | μ | 车速 | 关键时间点 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `S01` 城市路口 · 盲区鬼探头 | 12.0 s | 82 | 0.92 | 0.90 | 0.82 | 46 km/h | 3.5 s 右前 45° 鸣笛；4.1 s 电动车闯入；7.1 s 目标通过 |
| `S02` 雨夜眩光 · 路面打滑 | 10.5 s | 78 | 0.90 | 0.84 | 0.82 | 62 km/h | 3.0 s 强眩光 + μ 骤降；3.2 s 胎啸；6.8 s 接管窗口 |
| `S03` 临时施工改道 · 分心 | 12.0 s | 35 | 0.78 | 0.80 | 0.76 | 52 km/h | 0.0 s DMS 注意力 35；3.0 s ODD 退出 / 锥桶；7.0 s 窄道通过 |

### 2. 用脚本分析本地行车视频

**依赖**

```bash
python -m pip install opencv-python numpy
```

`ffmpeg` 用于抽取音轨；若系统未安装或视频本身无音轨，脚本会打印警告并自动降级为**纯视觉模式**（`audio.has_audio = false`，`audio_conf` 取 0.60）。

**离线零 Key 冒烟测试（不消耗 API）**

```bash
python tools/dashcam_multimodal_tor_analyzer.py dashcam.mp4 \
  --provider mock \
  --interval 1.0 \
  --max-frames 30
```

`mock` 模式不调用任何模型，直接用真实画面光学指标与声学峰值按规则合成 VLM 输出：能见度从 0.90 起算，`glare_ratio > 0.12` 时扣 `min(0.55, glare×2.5)`，`luminance_mean < 45` 或 `blur_score < 35` 各扣 0.25，最后裁剪到 [0.15, 0.96]；`lane_confidence = vis × 0.95`；`odd_in_domain = not (glare > 0.18 or vis < 0.45)`；`road_friction_est` 取 0.78（`vis ≥ 0.65`）或 0.50。

**接入 DeepSeek 的 OpenAI 兼容接口**

```bash
export OPENAI_API_KEY="sk-xxxxxxxxxxxxxxxx"
python tools/dashcam_multimodal_tor_analyzer.py dashcam.mp4 \
  --provider openai \
  --api-base https://api.deepseek.com \
  --model deepseek-flash \
  --interval 1.0 \
  --max-frames 30 \
  --output dashcam_tor_analysis.json
```

PowerShell 里环境变量写法不同：

```powershell
$env:OPENAI_API_KEY = "sk-xxxxxxxxxxxxxxxx"
python tools/dashcam_multimodal_tor_analyzer.py dashcam.mp4 --provider openai --api-base https://api.deepseek.com --model deepseek-flash
```

`--model` 请替换为你账号实际可用的模型名（上面示例用的是 `deepseek-flash`）。也可以不设环境变量，改用 `--api-key` 传入（同样的值请勿硬编码或提交到仓库；建议只走环境变量，并在 `.gitignore` 中排除导出的 JSON 与原始视频）。脚本还支持用 `OPENAI_BASE_URL` 环境变量提供默认 base，`--api-base` 优先。

**命令行参数（与 `--help` 一致）**

| 参数 | 默认值 | 说明 |
| --- | --- | --- |
| `video`（位置参数） | 必填 | 输入行车记录仪视频路径（`.mp4` / `.mov` / `.mkv`） |
| `--interval` | `1.0` | 关键帧抽样间隔（秒） |
| `--max-frames` | `30` | 最多分析多少帧，`0` 表示不限制 |
| `--max-width` | `960` | 发送给模型前把帧缩放到最大宽度（JPEG 质量 82） |
| `--provider` | `mock` | 推理模式：`mock` / `openai` / `gemini` |
| `--model` | `""` | 指定模型名；留空使用 provider 默认值（`openai` → `gpt-4o-mini`，`gemini` → `gemini-2.5-flash`，`mock` → `mock-local-heuristic`） |
| `--api-base` | `""` | OpenAI 兼容接口 Base URL（脚本会拼接 `/chat/completions`） |
| `--api-key` | `""` | API Key（建议优先用环境变量） |
| `--dms-attention` | `80.0` | 驾驶员注意力分数 0–100，用于计算 `T_budget` |
| `--output` | `""` | 输出 JSON 路径；默认写到视频同目录的 `<视频名>_tor_analysis.json` |

`gemini` 模式使用 Google 原生多模态接口（`generateContent` + `responseMimeType: application/json`），所需环境变量为 `GEMINI_API_KEY`。脚本对 `URLError`、JSON 解析失败、字段缺失（`KeyError`）与运行时错误会降级为「立即接管」保护帧（`visibility_score/lane_confidence = 0.4`、`odd_in_domain = false`、`ai_can_handle = false`），不中断整段分析；需要注意的是请求超时（默认 45 s）抛出的 `TimeoutError` 不在捕获列表内，网络极不稳定时可能直接中断，建议先用 `--max-frames` 小样本验证连通性。

**脚本内部的处理链**

| 环节 | 实现要点 |
| --- | --- |
| 视频 | OpenCV 逐帧读取，按 `fps × interval` 抽样；记录 `luminance_mean`、`glare_ratio`（灰度 ≥ 245 占比）、`blur_score`（Laplacian 方差）、`motion_intensity`（与上一采样帧的平均绝对差） |
| 声学 | `ffmpeg -vn -ac 1 -ar 16000` 提取音轨；按窗口算 RMS(dBFS)、峰值、波峰因子、`rfft + hanning` 的 1.5–4.5 kHz 能量占比；声压映射 `SPL = clip(42 + (dBFS + 55) × 53/50, 35, 98)`；以全片 0.5 s 分块 RMS 的中位数作底噪基线 |
| 声学峰值 | `audio_spike = (相对基线增益 ≥ 6 dB 且 SPL ≥ 70) 或 (高频占比 ≥ 0.35 且 SPL ≥ 68)`；提示分类：有峰值且 `high_band_ratio ≥ 0.30 → horn_or_siren_candidate`，否则有峰值且波峰因子 `≥ 4.5 → sudden_impact_or_screech`，仍有峰值 → `loud_anomaly`，无峰值 → `ambient` |
| 推理 | 三选一：本地规则 `mock` / OpenAI 兼容 `chat/completions` / Gemini `generateContent`；系统提示要求**只输出 JSON**，字段含 `visibility_score`、`lane_confidence`、`odd_in_domain`、`road_friction_est`、`hazards[]`、`audio_event_guess`、`concrete_advice`、`ai_can_handle`、`reasoning` |
| 门控 | 按上文公式算 `C_total`、`T_budget`，产出 `state`、`tor_reasons[]`、`modality_conflict` |
| 输出 | `{ metadata, tor_events[], frames[] }`，`ensure_ascii=False, indent=2` |

### 3. 把分析结果导回网页

1. 打开 `multisensory_adas_demo.html`，点顶部胶囊切到 `真实视频复盘`；
2. 点 `选择视频` 选同一段 `.mp4/.webm`，点 `选择 JSON` 选脚本输出的 `*_tor_analysis.json`（也可以把两个文件一起拖到画面上，顺序不限）；
3. 进度条出现红点即 TOR 接管时刻，点击任意红点会跳到该时刻前 1.5 s 开始复盘；
4. 没有视频文件时，只导入 JSON 也能跑：画面使用代理行车画面，水印显示 `DATA REPLAY · 未载入视频`。

### 4. 回放 JSON 契约

| 层级 | 字段 |
| --- | --- |
| 顶层 | `metadata`（`source_video` `fps` `duration_sec` `sample_interval_sec` `sampled_frames` `provider` `model` `dms_attention_score` `tor_trigger_count`）、`tor_events[]`、`frames[]` |
| `tor_events[]` | `timestamp_sec` `timestamp_ms` `confidence_total` `t_budget_sec` `reasons[]` `advice` |
| `frames[]` | `timestamp_sec` `timestamp_ms` + 下列四组 |
| `vision` | `visibility_score` `lane_confidence` `odd_in_domain` `hazards[]`（`type` `position` `distance_level` `risk_level` `note`）`raw_metrics`（`luminance_mean` `glare_ratio` `blur_score` `motion_intensity`） |
| `audio` | `has_audio` `dominant_event` `intensity_db` `rms_dbfs` `crest_factor` `high_band_ratio` `audio_spike` `acoustic_hint` |
| `kinematics` | `road_friction_mu` `visual_motion_proxy` |
| `dms` | `attention_score` `state`（`attentive` / `distracted` / `drowsy`） |
| `decision` | `state` `confidence_total` `modality_conflict` `tor_triggered` `tor_reasons[]` `t_budget_sec` `concrete_advice` `reasoning` |

回放端对异常输入做归一化后渲染：字符串数字、越界值（如 `intensity_db = 120`、`road_friction_mu = 0.1`）会被裁剪到合法区间，未知 `state` 回落为 `CRUISE_ASSIST`，非法 `dms.state` 由 `attention_score` 重新推导；`tor_events` 缺失时从 `frames[].decision.tor_triggered` 反推。由于分析脚本不输出车速，回放中的车速由 `visual_motion_proxy` 代理估计（界面与日志均标注为代理值）。

---

## 1 分钟作品集现场演示脚本

| 时间 | 操作 | 讲解落点 |
| --- | --- | --- |
| 0:00–0:10 | 停留在 `S01`，依次点 `S02`、`S03` 看右侧融合量表与四模态卡片的差异 | 视觉 `0.45 × vis × lane`、听觉 `0.25`、附着 `0.30` 三个权重项如何合成 `C_total`，以及跨模态冲突的 −0.35 罚分；DMS 注意力不进 `C_total`，只拉长 `T_budget` |
| 0:10–0:30 | 回到 `S02`，等 3.0 s 强眩光触发 TOR，按 `SPACE`（或点「立即接管」）完成接管 | `T_budget = 4.00 + (100 − attention) × 0.03`，倒计时结束后的人工接管反应时间会写进复盘卡 |
| 0:30–0:45 | 切到 `S03`，TOR 出现后**故意不接管**，等窗口耗尽 | MRM 最小风险制动（5.8 m/s²）自动介入、停稳后复盘卡自动弹出，评级变为「接管超时（MRM）」 |
| 0:45–1:00 | 点顶部切到 `真实视频复盘`（自动载入 12 s 内置样例），点时间轴上 8.0 s 的红点 | 从 6.5 s 起复盘该次接管：AR-HUD 目标标签、门控 0.429、TOR 原因（ODD 退出 + 置信度不足）与建议动作同屏 |

---

## 局限与后续方向

**当前边界（如实说明）**

- 沙盒的运动学是**简化模型**，不是车辆动力学求解：只覆盖车速、纵向/横向 G、μ 与 TTC 的示意性演化，没有轮胎模型、悬架或转向传动比。
- 前端不接实车总线，无 CAN / IMU / 摄像头标定；所有仿真信号由 `SensorSimEngine` 生成。DMS 注意力在本项目里始终只是一个标量：沙盒由底部滑块给出，实拍由 `--dms-attention` 给定。
- 分析脚本是**离线抽帧**方案：按时长间隔（默认 1.0 s）取帧，非流式推理，帧与帧之间不做时序平滑；除门控计时外，判定基本是逐帧独立的。
- 声学侧只能给出「有/无音轨 + 峰值 + 频段占比」这类弱监督指标；告警音由 Web Audio 单声道合成，方位只在 UI 指针上体现，未做双耳声像或麦克风阵列定位。
- 全片只有一路前视摄像头，没有环视、雷达或激光点云；时延、丢帧、时钟同步等真实工程问题未建模。
- `mock` 模式是规则函数而不是模型，它的分数只能用于打通链路，不能当作模型能力评估。
- 回放端车速由 `visual_motion_proxy` 代理估计，因此「运动学」卡片在复盘模式下是定性参考而非测量值。

**后续方向**

- 把沙盒的场景源替换为 CARLA / ROS 2 桥接，用真实车辆动力学与传感器话题驱动同一套 `MultiSensoryFrame`。
- 引入时序模型（视频片段级 VLM 或轻量 Transformer）替代逐帧判定，并对 `C_total` 做校准与不确定性分解。
- 声学侧上双耳声像与声源方位估计，把 `azimuth_deg` 从"剧本给定"变为"估计得到"。
- 把门控公式与适配器抽成可单测的独立模块，补充阈值回归测试与回放数据集的自动化验收。
- 探索端侧部署（ONNX Runtime / WebGPU）以支撑实时推理，补齐端到端时延预算。
---

## License

[MIT](LICENSE) © 2026 saozhu666
