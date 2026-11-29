#!/usr/bin/env python3
"""
第一人称行车记录仪视频多模态路况识别与接管（TOR）分析脚本
============================================================
功能：
1. 从真实第一视角行车记录仪视频（.mp4/.mov/.mkv）按固定间隔抽取关键帧。
2. 计算真实的画面质量指标（亮度、过曝眩光占比、模糊度、帧间运动强度）。
3. 通过 ffmpeg 提取音轨，计算每个时间窗的声学峰值（dB）、波峰因子与高频（1.5-4.5 kHz）能量占比，
   捕捉鸣笛、警笛、急刹等声学异常事件。
4. 调用多模态大模型（支持 OpenAI 兼容接口 / Gemini 原生接口 / 本地离线 mock 模式）进行路况语义推理。
5. 运行不确定性门控与接管状态机（CRUISE_ASSIST / ADVISORY_ACTION / TOR_WARNING），
   输出可直接导入前端驾驶舱回放的标准化 JSON 文件。

依赖安装：
    pip install opencv-python numpy
    （系统需安装 ffmpeg，用于提取音轨；若视频无音轨或未安装 ffmpeg，脚本会自动降级为纯视觉模式）

使用示例：
    # 1. 零 API Key 快速离线测试（验证视频抽帧、声学峰值与 TOR 门控链路）
    python3 dashcam_multimodal_tor_analyzer.py dashcam.mp4 --provider mock --interval 1.0

    # 2. 调用 OpenAI 兼容接口（OpenAI / DeepSeek / 通义千问 VL / OpenRouter / 本地 vLLM）
    export OPENAI_API_KEY="sk-xxxx"
    export OPENAI_BASE_URL="https://api.openai.com/v1"
    python3 dashcam_multimodal_tor_analyzer.py dashcam.mp4 --provider openai --model gpt-4o-mini --interval 1.0

    # 3. 调用 Google Gemini 原生多模态接口
    export GEMINI_API_KEY="AIza-xxxx"
    python3 dashcam_multimodal_tor_analyzer.py dashcam.mp4 --provider gemini --model gemini-2.5-flash --interval 1.0
"""

from __future__ import annotations

import argparse
import base64
import json
import math
import os
import re
import shutil
import subprocess
import tempfile
import urllib.error
import urllib.request
import wave
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np


# ---------------------------------------------------------------------------
# 1. 基础数据结构
# ---------------------------------------------------------------------------

@dataclass
class VisualMetrics:
    luminance_mean: float        # 平均亮度 [0, 255]
    glare_ratio: float           # 过曝像素占比 [0, 1]（强眩光指标）
    blur_score: float            # Laplacian 方差（越高越清晰）
    motion_intensity: float      # 与上一采样帧的平均绝对像素差 [0, 255]


@dataclass
class AudioWindowMetrics:
    has_audio: bool
    rms_dbfs: float              # 均方根响度（dBFS）
    estimated_spl_db: float      # 映射到车载环境参考声压级（35-98 dB）
    crest_factor: float          # 峰值/均方根比值（突发性指标）
    high_band_ratio: float       # 1.5-4.5 kHz 能量占比（鸣笛/警笛/胎噪高发频段）
    audio_spike: bool            # 是否触发声学异常峰值
    acoustic_hint: str           # "ambient" | "horn_or_siren_candidate" | "sudden_impact_or_screech"


# ---------------------------------------------------------------------------
# 2. 音轨提取与声学峰值分析
# ---------------------------------------------------------------------------

def extract_audio_wav(video_path: Path, tmp_dir: Path, sample_rate: int = 16000) -> Optional[Path]:
    """调用 ffmpeg 将视频音轨转为单声道 16kHz PCM WAV；无音轨或无 ffmpeg 时返回 None。"""
    if shutil.which("ffmpeg") is None:
        print("[WARN] 未检测到 ffmpeg，将跳过音轨提取，仅运行视觉分析。")
        return None

    wav_path = tmp_dir / "audio_mono.wav"
    cmd = [
        "ffmpeg",
        "-y",
        "-i", str(video_path),
        "-vn",
        "-ac", "1",
        "-ar", str(sample_rate),
        "-acodec", "pcm_s16le",
        str(wav_path),
    ]
    proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    if proc.returncode != 0 or not wav_path.exists() or wav_path.stat().st_size <= 44:
        return None
    return wav_path


def load_wav_mono(wav_path: Path) -> Tuple[np.ndarray, int]:
    """读取 16-bit 单声道 WAV 为 [-1.0, 1.0] 浮点数组。"""
    with wave.open(str(wav_path), "rb") as wf:
        sr = wf.getframerate()
        n_frames = wf.getnframes()
        raw = wf.readframes(n_frames)
    samples = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    return samples, sr


def analyze_audio_window(
    samples: Optional[np.ndarray],
    sr: int,
    center_sec: float,
    window_sec: float,
    baseline_rms: float,
) -> AudioWindowMetrics:
    """分析指定时间窗内的声学能量、突发性与鸣笛/警笛高频占比。"""
    if samples is None or len(samples) == 0:
        return AudioWindowMetrics(
            has_audio=False,
            rms_dbfs=-60.0,
            estimated_spl_db=45.0,
            crest_factor=1.0,
            high_band_ratio=0.0,
            audio_spike=False,
            acoustic_hint="ambient",
        )

    half = max(0.25, window_sec / 2.0)
    start_idx = max(0, int((center_sec - half) * sr))
    end_idx = min(len(samples), int((center_sec + half) * sr))
    seg = samples[start_idx:end_idx]

    if len(seg) < 64:
        return AudioWindowMetrics(
            has_audio=True,
            rms_dbfs=-60.0,
            estimated_spl_db=45.0,
            crest_factor=1.0,
            high_band_ratio=0.0,
            audio_spike=False,
            acoustic_hint="ambient",
        )

    rms = float(np.sqrt(np.mean(seg ** 2)) + 1e-9)
    peak = float(np.max(np.abs(seg)) + 1e-9)
    rms_dbfs = 20.0 * math.log10(rms)
    crest_factor = peak / rms

    # 简单映射：将 [-55, -5] dBFS 线性映射到 [42, 95] dB 车载参考区间
    estimated_spl_db = float(np.clip(42.0 + (rms_dbfs + 55.0) * (53.0 / 50.0), 35.0, 98.0))

    # FFT 计算 1.5 kHz - 4.5 kHz 频段能量占比（汽车鸣笛、警笛、急刹尖啸高频集中区）
    fft_mag = np.abs(np.fft.rfft(seg * np.hanning(len(seg)))) ** 2
    freqs = np.fft.rfftfreq(len(seg), d=1.0 / sr)
    total_energy = float(np.sum(fft_mag) + 1e-12)
    high_mask = (freqs >= 1500.0) & (freqs <= 4500.0)
    high_band_ratio = float(np.sum(fft_mag[high_mask]) / total_energy)

    # 判定声学峰值：相对全片底噪抬升明显，或出现高波峰因子/强高频突峰
    rel_gain_db = 20.0 * math.log10(rms / max(baseline_rms, 1e-6))
    audio_spike = (rel_gain_db >= 6.0 and estimated_spl_db >= 70.0) or (
        high_band_ratio >= 0.35 and estimated_spl_db >= 68.0
    )

    if audio_spike and high_band_ratio >= 0.30:
        hint = "horn_or_siren_candidate"
    elif audio_spike and crest_factor >= 4.5:
        hint = "sudden_impact_or_screech"
    elif audio_spike:
        hint = "loud_anomaly"
    else:
        hint = "ambient"

    return AudioWindowMetrics(
        has_audio=True,
        rms_dbfs=round(rms_dbfs, 2),
        estimated_spl_db=round(estimated_spl_db, 1),
        crest_factor=round(crest_factor, 2),
        high_band_ratio=round(high_band_ratio, 3),
        audio_spike=audio_spike,
        acoustic_hint=hint,
    )


# ---------------------------------------------------------------------------
# 3. 视觉基础指标与图片编码
# ---------------------------------------------------------------------------

def compute_visual_metrics(frame_bgr: np.ndarray, prev_gray: Optional[np.ndarray]) -> Tuple[VisualMetrics, np.ndarray]:
    gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
    luminance_mean = float(np.mean(gray))
    glare_ratio = float(np.mean(gray >= 245))
    blur_score = float(cv2.Laplacian(gray, cv2.CV_64F).var())

    if prev_gray is not None and prev_gray.shape == gray.shape:
        motion_intensity = float(np.mean(cv2.absdiff(gray, prev_gray)))
    else:
        motion_intensity = 0.0

    metrics = VisualMetrics(
        luminance_mean=round(luminance_mean, 1),
        glare_ratio=round(glare_ratio, 4),
        blur_score=round(blur_score, 1),
        motion_intensity=round(motion_intensity, 2),
    )
    return metrics, gray


def encode_frame_jpeg_b64(frame_bgr: np.ndarray, max_width: int = 960, quality: int = 82) -> str:
    h, w = frame_bgr.shape[:2]
    if w > max_width:
        scale = max_width / float(w)
        frame_bgr = cv2.resize(frame_bgr, (max_width, int(h * scale)), interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode(".jpg", frame_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
    if not ok:
        raise RuntimeError("JPEG 编码失败")
    return base64.b64encode(buf.tobytes()).decode("ascii")


# ---------------------------------------------------------------------------
# 4. 多模态大模型调用（OpenAI 兼容 / Gemini / Mock）
# ---------------------------------------------------------------------------

SYSTEM_PROMPT = """你是一名专注于人机共驾（Human-in-the-Loop ADAS）与交通工程安全的多模态路况分析专家。
你将收到一张第一人称行车记录仪前视画面，以及同一时刻提取的真实画面光学指标与车外声学峰值指标。
请严格仅输出一个合法的 JSON 对象（不要输出任何额外解释文字），字段定义如下：
{
  "visibility_score": 0.0到1.0之间的浮点数（综合天气、光照、眩光、遮挡评估视觉清晰度）,
  "lane_confidence": 0.0到1.0之间的浮点数（车道线与可行驶区域边界清晰度）,
  "odd_in_domain": true或false（若出现无标线临时施工改道、交警手势指挥、严重积水/浓雾/强眩光致盲、极端混乱无序路口等超出常规辅助驾驶能力域的场景，必须返回false）,
  "road_friction_est": 0.25到0.85之间的浮点数（干燥沥青约0.8，雨天湿滑约0.45，冰雪/严重积水约0.28）,
  "hazards": [
    {
      "type": "vehicle|cyclist|pedestrian|construction|glare|other",
      "position": "left|center|right|blindspot",
      "distance_level": "near|medium|far",
      "risk_level": "low|medium|high",
      "note": "简短中文描述"
    }
  ],
  "audio_event_guess": "none|horn|siren|tire_screech|other",
  "concrete_advice": "给驾驶员的一句话具体可执行操作建议（例如：保持车道匀速通过 / 松油门防备右侧电动车横穿 / 强眩光视野受限请立即减速并接管）",
  "ai_can_handle": true或false（若你对当前复杂路况无法给出高把握判断，必须诚实返回false以触发人工接管）,
  "reasoning": "一句话说明判断依据，必须结合视觉与声学信号"
}"""


def build_user_prompt(timestamp_sec: float, vm: VisualMetrics, am: AudioWindowMetrics) -> str:
    return (
        f"当前视频时刻：{timestamp_sec:.1f}s\n"
        f"画面底层指标：平均亮度={vm.luminance_mean}/255，过曝眩光占比={vm.glare_ratio:.2%}，"
        f"清晰度(Laplacian)={vm.blur_score}，帧间运动强度={vm.motion_intensity}\n"
        f"同步声学指标：是否有音轨={am.has_audio}，估算声压={am.estimated_spl_db} dB，"
        f"波峰因子={am.crest_factor}，1.5-4.5kHz高频占比={am.high_band_ratio:.1%}，"
        f"声学异常峰值={am.audio_spike}（候选类型={am.acoustic_hint}）\n"
        "请结合图像与以上多感官指标，输出严格 JSON。"
    )


def parse_json_from_text(text: str) -> Dict[str, Any]:
    text = text.strip()
    fence = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, flags=re.DOTALL)
    if fence:
        text = fence.group(1)
    else:
        brace = re.search(r"(\{.*\})", text, flags=re.DOTALL)
        if brace:
            text = brace.group(1)
    return json.loads(text)


def call_openai_compatible_vlm(
    image_b64: str,
    user_prompt: str,
    model: str,
    api_key: str,
    api_base: str,
    timeout: int = 45,
) -> Dict[str, Any]:
    url = api_base.rstrip("/") + "/chat/completions"
    payload = {
        "model": model,
        "temperature": 0.1,
        "response_format": {"type": "json_object"},
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": user_prompt},
                    {
                        "type": "image_url",
                        "image_url": {"url": f"data:image/jpeg;base64,{image_b64}"},
                    },
                ],
            },
        ],
    }
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {api_key}",
        },
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    content = data["choices"][0]["message"]["content"]
    return parse_json_from_text(content)


def call_gemini_vlm(
    image_b64: str,
    user_prompt: str,
    model: str,
    api_key: str,
    timeout: int = 45,
) -> Dict[str, Any]:
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent?key={api_key}"
    payload = {
        "system_instruction": {"parts": [{"text": SYSTEM_PROMPT}]},
        "contents": [
            {
                "role": "user",
                "parts": [
                    {"text": user_prompt},
                    {"inline_data": {"mime_type": "image/jpeg", "data": image_b64}},
                ],
            }
        ],
        "generationConfig": {
            "temperature": 0.1,
            "responseMimeType": "application/json",
        },
    }
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    content = data["candidates"][0]["content"]["parts"][0]["text"]
    return parse_json_from_text(content)


def call_mock_vlm(vm: VisualMetrics, am: AudioWindowMetrics) -> Dict[str, Any]:
    """离线本地规则推理模式：不消耗 API，直接基于真实画面光学指标与声学峰值模拟 VLM 输出。"""
    # 估算能见度（暗光、过曝眩光或严重模糊会拉低分数）
    vis = 0.90
    if vm.glare_ratio > 0.12:
        vis -= min(0.55, vm.glare_ratio * 2.5)
    if vm.luminance_mean < 45:
        vis -= 0.25
    if vm.blur_score < 35:
        vis -= 0.25
    vis = round(float(np.clip(vis, 0.15, 0.96)), 2)

    lane_conf = round(float(np.clip(vis * 0.95, 0.15, 0.95)), 2)
    odd_in_domain = not (vm.glare_ratio > 0.18 or vis < 0.45)

    hazards: List[Dict[str, str]] = []
    if vm.glare_ratio > 0.12:
        hazards.append({
            "type": "glare",
            "position": "center",
            "distance_level": "near",
            "risk_level": "high",
            "note": f"画面过曝眩光占比 {vm.glare_ratio:.1%}，前视可见度退化",
        })
    if am.audio_spike:
        hazards.append({
            "type": "other",
            "position": "blindspot",
            "distance_level": "near",
            "risk_level": "high",
            "note": f"检测到突发声学峰值 {am.estimated_spl_db} dB（{am.acoustic_hint}）",
        })

    audio_guess = "none"
    if am.acoustic_hint == "horn_or_siren_candidate":
        audio_guess = "horn"
    elif am.acoustic_hint == "sudden_impact_or_screech":
        audio_guess = "tire_screech"

    if not odd_in_domain:
        advice = "前视强眩光或严重遮挡导致视野退化，请立即减速并接管车辆"
        can_handle = False
    elif am.audio_spike:
        advice = "检测到环境突发鸣笛/警报声，请立即收油门并观察两侧盲区来车"
        can_handle = vis >= 0.70
    else:
        advice = "当前视听信号平稳，建议保持当前车道与安全车距行驶"
        can_handle = True

    return {
        "visibility_score": vis,
        "lane_confidence": lane_conf,
        "odd_in_domain": odd_in_domain,
        "road_friction_est": 0.78 if vis >= 0.65 else 0.50,
        "hazards": hazards,
        "audio_event_guess": audio_guess,
        "concrete_advice": advice,
        "ai_can_handle": can_handle,
        "reasoning": f"[Mock本地指标推理] 亮度={vm.luminance_mean}，眩光={vm.glare_ratio:.1%}，声压={am.estimated_spl_db} dB。",
    }


# ---------------------------------------------------------------------------
# 5. 不确定性门控与接管状态机（与前端架构方案完全对齐）
# ---------------------------------------------------------------------------

def evaluate_uncertainty_and_tor(
    vlm_out: Dict[str, Any],
    vm: VisualMetrics,
    am: AudioWindowMetrics,
    dms_attention_score: float,
) -> Dict[str, Any]:
    vis = float(np.clip(vlm_out.get("visibility_score", 0.5), 0.0, 1.0))
    lane_conf = float(np.clip(vlm_out.get("lane_confidence", 0.5), 0.0, 1.0))
    odd_in_domain = bool(vlm_out.get("odd_in_domain", True))
    friction_mu = float(np.clip(vlm_out.get("road_friction_est", 0.75), 0.2, 0.9))
    ai_can_handle = bool(vlm_out.get("ai_can_handle", True))
    hazards = vlm_out.get("hazards", []) or []

    # 声学置信度：有音轨且未饱和失真时取较高置信度；无音轨时降权为 0.6
    audio_conf = 0.85 if am.has_audio else 0.60

    # 跨模态冲突检测：
    # 1) 视觉判断无高危目标且视野良好，但真实音轨出现强突发声学峰值（盲区风险冲突）
    # 2) 模型声称视野很好（>=0.8），但底层图像眩光占比 > 0.18（光学自检冲突）
    has_high_visual_hazard = any(h.get("risk_level") == "high" for h in hazards if h.get("type") != "other")
    modality_conflict = False
    conflict_reasons: List[str] = []

    if am.audio_spike and am.estimated_spl_db >= 76.0 and not has_high_visual_hazard:
        modality_conflict = True
        conflict_reasons.append(f"视觉未见明显障碍但音轨突发 {am.estimated_spl_db} dB 峰值（疑似盲区鸣笛/警报）")
    if vis >= 0.80 and vm.glare_ratio >= 0.18:
        modality_conflict = True
        conflict_reasons.append(f"底层过曝眩光占比达 {vm.glare_ratio:.1%}，与高视觉置信度冲突")

    # 综合置信度公式（与架构方案一致）
    c_total = (
        0.45 * vis * lane_conf
        + 0.25 * audio_conf
        + 0.30 * min(1.0, friction_mu / 0.8)
    )
    if modality_conflict:
        c_total = max(0.0, c_total - 0.35)
    c_total = round(c_total, 3)

    # 动态接管时间窗 T_budget（秒）
    t_budget = round(4.0 + (100.0 - float(np.clip(dms_attention_score, 0.0, 100.0))) * 0.03, 2)

    tor_reasons: List[str] = []
    if not odd_in_domain:
        tor_reasons.append("超出运行设计域（ODD）")
    if not ai_can_handle:
        tor_reasons.append("多模态模型主动判定无法高把握决策")
    if c_total < 0.65:
        tor_reasons.append(f"综合置信度过低（{c_total:.2f} < 0.65）")
    if modality_conflict:
        tor_reasons.extend(conflict_reasons)

    if tor_reasons:
        state = "TOR_WARNING"
    elif hazards or am.audio_spike:
        state = "ADVISORY_ACTION"
    else:
        state = "CRUISE_ASSIST"

    return {
        "state": state,
        "confidence_total": c_total,
        "modality_conflict": modality_conflict,
        "tor_triggered": state == "TOR_WARNING",
        "tor_reasons": tor_reasons,
        "t_budget_sec": t_budget,
        "concrete_advice": vlm_out.get("concrete_advice", ""),
        "reasoning": vlm_out.get("reasoning", ""),
    }


# ---------------------------------------------------------------------------
# 6. 主流程
# ---------------------------------------------------------------------------

def analyze_dashcam_video(args: argparse.Namespace) -> Dict[str, Any]:
    video_path = Path(args.video).expanduser().resolve()
    if not video_path.exists():
        raise FileNotFoundError(f"找不到输入视频文件：{video_path}")

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"无法打开视频文件：{video_path}")

    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    duration_sec = total_frames / fps if total_frames > 0 else 0.0

    # 校验 API Key
    api_key = args.api_key
    if args.provider == "openai":
        api_key = api_key or os.environ.get("OPENAI_API_KEY", "")
        if not api_key:
            raise ValueError("使用 --provider openai 时请设置环境变量 OPENAI_API_KEY 或传入 --api-key")
        api_base = args.api_base or os.environ.get("OPENAI_BASE_URL", "https://api.openai.com/v1")
        model = args.model or "gpt-4o-mini"
    elif args.provider == "gemini":
        api_key = api_key or os.environ.get("GEMINI_API_KEY", "")
        if not api_key:
            raise ValueError("使用 --provider gemini 时请设置环境变量 GEMINI_API_KEY 或传入 --api-key")
        api_base = ""
        model = args.model or "gemini-2.5-flash"
    else:
        api_base = ""
        model = "mock-local-heuristic"

    print(f"[INFO] 输入视频: {video_path.name} | FPS={fps:.2f} | 时长={duration_sec:.2f}s | 模式={args.provider} ({model})")

    frames_output: List[Dict[str, Any]] = []
    tor_events: List[Dict[str, Any]] = []

    with tempfile.TemporaryDirectory(prefix="dashcam_tor_") as tmp:
        tmp_dir = Path(tmp)
        wav_path = extract_audio_wav(video_path, tmp_dir)
        audio_samples: Optional[np.ndarray] = None
        audio_sr = 16000
        baseline_rms = 1e-4

        if wav_path is not None:
            audio_samples, audio_sr = load_wav_mono(wav_path)
            # 用全片中位分块 RMS 作为环境底噪基准
            chunk = max(1, int(0.5 * audio_sr))
            rms_list = [
                float(np.sqrt(np.mean(audio_samples[i : i + chunk] ** 2)) + 1e-9)
                for i in range(0, len(audio_samples), chunk)
            ]
            baseline_rms = float(np.median(rms_list)) if rms_list else 1e-4
            print(f"[INFO] 音轨提取成功：{len(audio_samples)/audio_sr:.2f}s @ {audio_sr}Hz")
        else:
            print("[INFO] 未检测到可用音轨，将以纯视觉模式继续。")

        sample_step_frames = max(1, int(round(fps * args.interval)))
        frame_idx = 0
        sampled_count = 0
        prev_gray: Optional[np.ndarray] = None

        while True:
            ret, frame_bgr = cap.read()
            if not ret:
                break

            if frame_idx % sample_step_frames == 0:
                t_sec = round(frame_idx / fps, 2)
                vm, prev_gray = compute_visual_metrics(frame_bgr, prev_gray)
                am = analyze_audio_window(audio_samples, audio_sr, t_sec, args.interval, baseline_rms)

                try:
                    if args.provider == "mock":
                        vlm_out = call_mock_vlm(vm, am)
                    else:
                        img_b64 = encode_frame_jpeg_b64(frame_bgr, max_width=args.max_width)
                        user_prompt = build_user_prompt(t_sec, vm, am)
                        if args.provider == "openai":
                            vlm_out = call_openai_compatible_vlm(img_b64, user_prompt, model, api_key, api_base)
                        else:
                            vlm_out = call_gemini_vlm(img_b64, user_prompt, model, api_key)
                except (urllib.error.URLError, json.JSONDecodeError, KeyError, RuntimeError) as exc:
                    print(f"[WARN] t={t_sec:.1f}s 模型调用失败，已自动降级为 TOR 接管保护：{exc}")
                    vlm_out = {
                        "visibility_score": 0.4,
                        "lane_confidence": 0.4,
                        "odd_in_domain": False,
                        "road_friction_est": 0.6,
                        "hazards": [],
                        "audio_event_guess": "none",
                        "concrete_advice": "AI 推理超时或异常，请立即由驾驶员接管判断",
                        "ai_can_handle": False,
                        "reasoning": f"推理调用失败：{exc}",
                    }

                decision = evaluate_uncertainty_and_tor(vlm_out, vm, am, args.dms_attention)

                record = {
                    "timestamp_ms": int(round(t_sec * 1000)),
                    "timestamp_sec": t_sec,
                    "vision": {
                        "visibility_score": vlm_out.get("visibility_score"),
                        "lane_confidence": vlm_out.get("lane_confidence"),
                        "odd_in_domain": vlm_out.get("odd_in_domain"),
                        "hazards": vlm_out.get("hazards", []),
                        "raw_metrics": {
                            "luminance_mean": vm.luminance_mean,
                            "glare_ratio": vm.glare_ratio,
                            "blur_score": vm.blur_score,
                            "motion_intensity": vm.motion_intensity,
                        },
                    },
                    "audio": {
                        "has_audio": am.has_audio,
                        "dominant_event": vlm_out.get("audio_event_guess", "none"),
                        "intensity_db": am.estimated_spl_db,
                        "rms_dbfs": am.rms_dbfs,
                        "crest_factor": am.crest_factor,
                        "high_band_ratio": am.high_band_ratio,
                        "audio_spike": am.audio_spike,
                        "acoustic_hint": am.acoustic_hint,
                    },
                    "kinematics": {
                        "road_friction_mu": vlm_out.get("road_friction_est", 0.75),
                        "visual_motion_proxy": vm.motion_intensity,
                    },
                    "dms": {
                        "attention_score": args.dms_attention,
                        "state": "attentive" if args.dms_attention >= 70 else ("distracted" if args.dms_attention >= 40 else "drowsy"),
                    },
                    "decision": decision,
                }
                frames_output.append(record)

                if decision["tor_triggered"]:
                    tor_events.append({
                        "timestamp_sec": t_sec,
                        "timestamp_ms": record["timestamp_ms"],
                        "confidence_total": decision["confidence_total"],
                        "t_budget_sec": decision["t_budget_sec"],
                        "reasons": decision["tor_reasons"],
                        "advice": decision["concrete_advice"],
                    })

                print(
                    f"  t={t_sec:5.1f}s | 状态={decision['state']:15s} | "
                    f"C_total={decision['confidence_total']:.2f} | "
                    f"声压={am.estimated_spl_db:4.1f}dB | 建议={decision['concrete_advice']}"
                )

                sampled_count += 1
                if args.max_frames and sampled_count >= args.max_frames:
                    break

            frame_idx += 1

    cap.release()

    result = {
        "metadata": {
            "source_video": video_path.name,
            "fps": round(fps, 2),
            "duration_sec": round(duration_sec, 2),
            "sample_interval_sec": args.interval,
            "sampled_frames": len(frames_output),
            "provider": args.provider,
            "model": model,
            "dms_attention_score": args.dms_attention,
            "tor_trigger_count": len(tor_events),
        },
        "tor_events": tor_events,
        "frames": frames_output,
    }
    return result


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="真实第一视角行车记录仪视频多模态路况识别与 TOR 接管时刻分析工具"
    )
    parser.add_argument("video", help="输入行车记录仪视频路径（.mp4 / .mov / .mkv）")
    parser.add_argument("--interval", type=float, default=1.0, help="关键帧抽样间隔（秒），默认 1.0")
    parser.add_argument("--max-frames", type=int, default=30, help="最多分析多少帧（默认 30，设 0 表示不限制）")
    parser.add_argument("--max-width", type=int, default=960, help="发送给大模型的图像最大宽度，默认 960")
    parser.add_argument(
        "--provider",
        choices=["mock", "openai", "gemini"],
        default="mock",
        help="推理模式：mock（本地离线测试）/ openai（OpenAI兼容接口）/ gemini（Google Gemini原生接口）",
    )
    parser.add_argument("--model", type=str, default="", help="指定多模态模型名（留空使用对应 provider 默认值）")
    parser.add_argument("--api-base", type=str, default="", help="OpenAI 兼容接口 Base URL")
    parser.add_argument("--api-key", type=str, default="", help="API Key（建议优先使用环境变量）")
    parser.add_argument("--dms-attention", type=float, default=80.0, help="驾驶员注意力分数 0-100（用于计算动态接管时间窗），默认 80")
    parser.add_argument("--output", type=str, default="", help="输出 JSON 路径（默认保存到视频同目录）")
    return parser


def main() -> None:
    parser = build_arg_parser()
    args = parser.parse_args()
    result = analyze_dashcam_video(args)

    out_path = Path(args.output) if args.output else Path(args.video).with_name(f"{Path(args.video).stem}_tor_analysis.json")
    out_path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n[DONE] 分析完成！共抽样 {result['metadata']['sampled_frames']} 帧，触发 TOR 接管 {result['metadata']['tor_trigger_count']} 次。")
    print(f"[DONE] 结果已写入：{out_path.resolve()}")


if __name__ == "__main__":
    main()