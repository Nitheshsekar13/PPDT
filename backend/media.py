from __future__ import annotations

import json
import os
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path

from schemas import PauseInterval


class MediaError(RuntimeError):
    """Raised when FFmpeg/ffprobe is missing or fails."""


@dataclass(frozen=True)
class VideoInfo:
    duration_seconds: float | None
    has_audio: bool


def _find_binary(name: str) -> str | None:
    found = shutil.which(name)
    if found:
        return found
    local_app_data = os.getenv("LOCALAPPDATA")
    if local_app_data:
        exe_name = f"{name}.exe" if os.name == "nt" else name
        winget_dir = Path(local_app_data) / "Microsoft" / "WinGet" / "Packages"
        if winget_dir.is_dir():
            for match in winget_dir.glob(f"Gyan.FFmpeg*/*/bin/{exe_name}"):
                if match.is_file():
                    return str(match)
        links_candidate = Path(local_app_data) / "Microsoft" / "WinGet" / "Links" / exe_name
        if links_candidate.is_file():
            return str(links_candidate)
    return None


def ffmpeg_available() -> bool:
    return bool(_find_binary("ffmpeg") and _find_binary("ffprobe"))


def _run(args: list[str], timeout: int = 60) -> subprocess.CompletedProcess[str]:
    try:
        return subprocess.run(
            args,
            capture_output=True,
            text=True,
            timeout=timeout,
            check=False,
            shell=False,
        )
    except FileNotFoundError as exc:
        raise MediaError("FFmpeg/ffprobe is not installed or not on PATH.") from exc
    except subprocess.TimeoutExpired as exc:
        raise MediaError("FFmpeg processing timed out.") from exc


def probe_video(video_path: Path) -> VideoInfo:
    ffprobe_bin = _find_binary("ffprobe") or "ffprobe"
    proc = _run(
        [
            ffprobe_bin,
            "-v",
            "error",
            "-print_format",
            "json",
            "-show_format",
            "-show_streams",
            str(video_path),
        ],
        timeout=30,
    )
    if proc.returncode != 0:
        raise MediaError("Could not read video metadata with ffprobe.")
    data = json.loads(proc.stdout or "{}")
    has_audio = any(s.get("codec_type") == "audio" for s in data.get("streams", []))
    raw_duration = data.get("format", {}).get("duration")
    duration = round(float(raw_duration), 2) if raw_duration is not None else None
    return VideoInfo(duration_seconds=duration, has_audio=has_audio)


def extract_audio_wav(video_path: Path, out_path: Path) -> Path:
    ffmpeg_bin = _find_binary("ffmpeg") or "ffmpeg"
    proc = _run(
        [
            ffmpeg_bin,
            "-y",
            "-i",
            str(video_path),
            "-vn",
            "-acodec",
            "pcm_s16le",
            "-ar",
            "16000",
            "-ac",
            "1",
            str(out_path),
        ],
        timeout=90,
    )
    if proc.returncode != 0 or not out_path.exists() or out_path.stat().st_size == 0:
        raise MediaError("FFmpeg failed to extract audio from the video.")
    return out_path


def extract_frames(
    video_path: Path,
    out_dir: Path,
    duration_seconds: float | None,
    max_frames: int = 5,
) -> list[tuple[float, Path]]:
    out_dir.mkdir(parents=True, exist_ok=True)
    if not duration_seconds or duration_seconds <= 0:
        timestamps = [0.0]
    else:
        count = max(1, min(max_frames, 6))
        step = duration_seconds / (count + 1)
        timestamps = [round(step * i, 2) for i in range(1, count + 1)]

    ffmpeg_bin = _find_binary("ffmpeg") or "ffmpeg"
    frames: list[tuple[float, Path]] = []
    for i, ts in enumerate(timestamps, start=1):
        frame_path = out_dir / f"frame_{i:02d}.jpg"
        proc = _run(
            [
                ffmpeg_bin,
                "-y",
                "-ss",
                f"{ts:.2f}",
                "-i",
                str(video_path),
                "-frames:v",
                "1",
                "-q:v",
                "4",
                "-vf",
                "scale='min(960,iw)':-2",
                str(frame_path),
            ],
            timeout=30,
        )
        if proc.returncode == 0 and frame_path.exists() and frame_path.stat().st_size > 0:
            frames.append((ts, frame_path))
    return frames


def detect_pauses(segments: list[tuple[float, float]], min_gap: float = 1.2) -> list[PauseInterval]:
    if len(segments) < 2:
        return []
    ordered = sorted(segments, key=lambda pair: pair[0])
    pauses: list[PauseInterval] = []
    for idx in range(len(ordered) - 1):
        gap = round(ordered[idx + 1][0] - ordered[idx][1], 2)
        if gap >= min_gap:
            pauses.append(
                PauseInterval(
                    start_seconds=round(ordered[idx][1], 2),
                    end_seconds=round(ordered[idx + 1][0], 2),
                    duration_seconds=gap,
                )
            )
    return pauses
