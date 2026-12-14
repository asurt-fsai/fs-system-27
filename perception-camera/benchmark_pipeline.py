#!/usr/bin/env python3
"""
ASURT Formula Student AI — Camera Perception Benchmark & Hardware Profiler (v2)
===============================================================================
Scientifically rigorous profiler for ZED 2i + ROS 2 + conversion_node.
Works with ANY .svo2 recording OR the live ZED 2i camera, on both the
development laptop (nvidia-smi) and NVIDIA Jetson AGX Xavier (tegrastats).
Zero third-party dependencies beyond ROS 2 + PyYAML (standard library only).

Key Scientific Guarantees (v2):
  1. Warm-up frame discard (--warmup-frames 30) removes cold-start CUDA/TRT spikes.
  2. Non-blocking background JSONL writer eliminates callback/disk observer effect.
  3. Separates active OK detections (tracking_state == 1) from SEARCHING/OFF ghosts.
  4. Reports median, p95, p99, and max frame intervals & conversion hop latency.
  5. Auto-snapshots active common_stereo.yaml + custom_object_detection.yaml settings
     and warns if RViz2 is open or svo_loop is enabled during a compute run.

Usage:
  1) Record a benchmark while zed_node (+ conversion_node) is running:
       python3 benchmark_pipeline.py --run-name yolo26s_phaseA_clip1 --svo-label clip1

  2) Pure compute / zero-disk-I/O mode:
       python3 benchmark_pipeline.py --run-name yolo26s_uncapped --svo-label clip1 --no-save-log

  3) Compare all saved runs side-by-side:
       python3 benchmark_pipeline.py --compare
       python3 benchmark_pipeline.py --compare --svo-label clip1

  4) Analyze any saved objects_log.jsonl or legacy objects_log.yaml offline:
       python3 benchmark_pipeline.py --analyze benchmark_results/yolo26n_phaseA_sun_clip2/objects_log.yaml
"""

import argparse
import csv
import json
import math
import os
import queue
import re
import shutil
import statistics
import subprocess
import sys
import threading
import time
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path

try:
    import yaml
except ImportError:
    yaml = None

RACING_LABELS = ("yellow", "blue", "orange", "large_orange")

DEFAULT_CUSTOM_YAML = (
    "/home/mohamed-sameh/fs-system-26/Perception/ros2_ws/"
    "install/zed_wrapper/share/zed_wrapper/config/custom_object_detection.yaml"
)
DEFAULT_COMMON_YAML = (
    "/home/mohamed-sameh/fs-system-26/Perception/ros2_ws/"
    "install/zed_wrapper/share/zed_wrapper/config/common_stereo.yaml"
)


# ---------------------------------------------------------------------------
# Basic Statistics & Config Auto-Detection
# ---------------------------------------------------------------------------

def percentile(values, pct):
    if not values:
        return None
    s = sorted(values)
    k = (len(s) - 1) * (pct / 100.0)
    f = math.floor(k)
    c = math.ceil(k)
    if f == c:
        return float(s[int(k)])
    return float(s[f] * (c - k) + s[c] * (k - f))


def safe_mean(values):
    return float(sum(values) / len(values)) if values else None


def safe_median(values):
    return float(statistics.median(values)) if values else None


def _load_ros_params(yaml_path):
    if yaml is None or not os.path.isfile(yaml_path):
        return {}
    try:
        with open(yaml_path, "r", encoding="utf-8") as f:
            cfg = yaml.safe_load(f) or {}
        return cfg.get("/**", {}).get("ros__parameters", {}) or {}
    except Exception:
        return {}


def detect_pipeline_config(custom_yaml=DEFAULT_CUSTOM_YAML, common_yaml=DEFAULT_COMMON_YAML):
    """Auto-read the exact installed ROS 2 parameters so every run is self-documenting."""
    cust = _load_ros_params(custom_yaml)
    comm = _load_ros_params(common_yaml)

    od_cust = cust.get("object_detection", {}) or {}
    od_comm = comm.get("object_detection", {}) or {}
    depth = comm.get("depth", {}) or {}
    video = comm.get("video", {}) or {}
    general = comm.get("general", {}) or {}
    svo = comm.get("svo", {}) or {}

    onnx_path = od_cust.get("custom_onnx_file", "")
    class0 = od_cust.get("class_000", {}) or {}

    return {
        "model": os.path.basename(onnx_path) if onnx_path else "unknown",
        "input_size": od_cust.get("custom_onnx_input_size"),
        "conf_thresh": class0.get("confidence_threshold"),
        "depth_mode": depth.get("depth_mode"),
        "fp16": od_comm.get("allow_reduced_precision_inference"),
        "bit24_rgb": video.get("enable_24bit_output"),
        "enable_tracking": od_comm.get("enable_tracking"),
        "prediction_timeout_s": od_comm.get("prediction_timeout"),
        "pub_frame_rate": general.get("pub_frame_rate"),
        "svo_loop": svo.get("svo_loop"),
        "svo_realtime": svo.get("svo_realtime"),
    }


def normalize_label(raw_label):
    s = (raw_label or "").strip().lower()
    if "blue" in s:
        return "blue"
    if "yellow" in s:
        return "yellow"
    # Check 'large' before 'orange' so 'large_orange' maps cleanly
    if "large" in s:
        return "large_orange"
    if "orange" in s:
        return "orange"
    if "unk" in s or not s:
        return "unknown"
    return s


def is_active_ok_object(obj):
    """
    True if detection is a real active cone:
      - When ZED tracking is enabled: tracking_state == 1 (OK) and label_id >= 0
      - When ZED tracking is disabled (tracking_available == False): keep all detections
    """
    if obj.get("tracking_available", False):
        return int(obj.get("tracking_state", 0)) == 1 and int(obj.get("label_id", -1)) >= 0
    return True


# ---------------------------------------------------------------------------
# Linux /proc + GPU Hardware Profiler (Laptop nvidia-smi & AGX Xavier tegrastats)
# ---------------------------------------------------------------------------

def _read_total_cpu_jiffies():
    try:
        with open("/proc/stat", "r", encoding="utf-8") as f:
            parts = f.readline().split()
        vals = [int(x) for x in parts[1:]]
        idle = vals[3] + (vals[4] if len(vals) > 4 else 0)
        return sum(vals), idle
    except Exception:
        return None, None


def _read_sys_ram_mb():
    try:
        info = {}
        with open("/proc/meminfo", "r", encoding="utf-8") as f:
            for line in f:
                k, v = line.split(":", 1)
                info[k.strip()] = int(v.strip().split()[0])
        total_mb = info.get("MemTotal", 0) / 1024.0
        avail_mb = info.get("MemAvailable", info.get("MemFree", 0)) / 1024.0
        return round(total_mb - avail_mb, 1), round(total_mb, 1)
    except Exception:
        return None, None


def _scan_ros_processes():
    """Return dict {'zed': [(pid, cpu_jiffies, rss_mb)], 'conv': [...], 'rviz_running': bool}."""
    found = {"zed": [], "conv": [], "rviz_running": False}
    page_size = os.sysconf("SC_PAGE_SIZE")
    for entry in os.listdir("/proc"):
        if not entry.isdigit():
            continue
        pid = int(entry)
        try:
            with open(f"/proc/{pid}/cmdline", "rb") as f:
                cmd = f.read().replace(b"\x00", b" ").decode("utf-8", errors="ignore")
            if not cmd or "benchmark_pipeline.py" in cmd:
                continue
            if "rviz2" in cmd:
                found["rviz_running"] = True
                continue
            bucket = None
            if "component_container" in cmd or "zed_wrapper" in cmd or "zed_node" in cmd:
                bucket = "zed"
            elif "conversion_node" in cmd or "perception_zed_pkg" in cmd:
                bucket = "conv"
            if bucket is None:
                continue
            with open(f"/proc/{pid}/stat", "r", encoding="utf-8") as f:
                stat_txt = f.read()
            rparen = stat_txt.rfind(")")
            fields = stat_txt[rparen + 2:].split()
            utime = int(fields[11])
            stime = int(fields[12])
            rss_pages = int(fields[21])
            rss_mb = (rss_pages * page_size) / (1024.0 * 1024.0)
            found[bucket].append((pid, utime + stime, rss_mb))
        except Exception:
            continue
    return found


def _query_nvidia_smi():
    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=utilization.gpu,memory.used,memory.total,temperature.gpu,power.draw",
                "--format=csv,noheader,nounits",
            ],
            stderr=subprocess.DEVNULL,
            timeout=1.5,
            text=True,
        ).strip()
        first_line = out.splitlines()[0]
        parts = [p.strip() for p in first_line.split(",")]

        def _f(idx):
            if idx >= len(parts) or parts[idx] in ("", "[N/A]", "N/A"):
                return None
            return float(parts[idx])

        return {
            "gpu_util_pct": _f(0),
            "vram_used_mb": _f(1),
            "vram_total_mb": _f(2),
            "gpu_temp_c": _f(3),
            "gpu_power_w": _f(4),
            "emc_util_pct": None,
        }
    except Exception:
        return {}


class HardwareMonitor:
    """Samples GPU, VRAM, EMC, CPU, RAM, and ROS 2 process stats in a background thread."""

    def __init__(self, interval_s=0.5):
        self.interval_s = interval_s
        self.has_nvidia_smi = shutil.which("nvidia-smi") is not None
        self.has_tegrastats = shutil.which("tegrastats") is not None
        self.samples = []
        self.rviz_detected = False
        self._stop_evt = threading.Event()
        self._active_evt = threading.Event()  # Set ONLY after warmup frames finish!
        self._thread = None
        self._tegra_latest = {}
        self._tegra_proc = None
        self._tegra_thread = None

    def mark_active(self):
        self._active_evt.set()

    def start(self):
        if self.has_tegrastats and not self.has_nvidia_smi:
            self._start_tegrastats()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def _start_tegrastats(self):
        try:
            self._tegra_proc = subprocess.Popen(
                ["tegrastats", "--interval", str(int(self.interval_s * 1000))],
                stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL,
                text=True,
            )
            self._tegra_thread = threading.Thread(target=self._read_tegrastats, daemon=True)
            self._tegra_thread.start()
        except Exception:
            self._tegra_proc = None

    def _read_tegrastats(self):
        if not self._tegra_proc or not self._tegra_proc.stdout:
            return
        for line in self._tegra_proc.stdout:
            if self._stop_evt.is_set():
                break
            parsed = {}
            m_gr3d = re.search(r"GR3D_FREQ\s+(\d+)%", line)
            if m_gr3d:
                parsed["gpu_util_pct"] = float(m_gr3d.group(1))
            m_emc = re.search(r"EMC_FREQ\s+(\d+)%", line)
            if m_emc:
                parsed["emc_util_pct"] = float(m_emc.group(1))
            m_ram = re.search(r"RAM\s+(\d+)/(\d+)MB", line)
            if m_ram:
                parsed["vram_used_mb"] = float(m_ram.group(1))
                parsed["vram_total_mb"] = float(m_ram.group(2))
            m_temp = re.search(r"(?:GPU|tj|TJ)@([\d.]+)C", line)
            if m_temp:
                parsed["gpu_temp_c"] = float(m_temp.group(1))
            # Jetson AGX Xavier GPU rail power (e.g. GPU 4512/4210 or VDD_GPU_SOC 4512mW/4210mW)
            m_pwr = re.search(r"(?:VDD_GPU_SOC|GPU)\s+(\d+)(?:mW)?/", line)
            if m_pwr:
                parsed["gpu_power_w"] = round(float(m_pwr.group(1)) / 1000.0, 2)
            self._tegra_latest = parsed

    def _run(self):
        prev_total, prev_idle = _read_total_cpu_jiffies()
        prev_proc = {}
        num_cpus = os.cpu_count() or 1
        t0 = time.monotonic()

        while not self._stop_evt.is_set():
            time.sleep(self.interval_s)
            now_total, now_idle = _read_total_cpu_jiffies()
            sys_cpu_pct = None
            dt_jiffies = None
            if prev_total is not None and now_total is not None and now_total > prev_total:
                dt_jiffies = now_total - prev_total
                dt_idle = now_idle - prev_idle
                sys_cpu_pct = round(100.0 * (1.0 - (dt_idle / dt_jiffies)), 1)
            prev_total, prev_idle = now_total, now_idle

            procs = _scan_ros_processes()
            if procs["rviz_running"]:
                self.rviz_detected = True

            proc_stats = {}
            cur_proc = {}
            for bucket in ("zed", "conv"):
                rss_sum = sum(r for _, _, r in procs[bucket])
                cpu_pct_sum = 0.0
                for pid, jiff, _ in procs[bucket]:
                    cur_proc[pid] = jiff
                    if pid in prev_proc and dt_jiffies and dt_jiffies > 0:
                        dj = max(0, jiff - prev_proc[pid])
                        cpu_pct_sum += 100.0 * num_cpus * (dj / dt_jiffies)
                proc_stats[f"{bucket}_ram_mb"] = round(rss_sum, 1) if procs[bucket] else None
                proc_stats[f"{bucket}_cpu_pct"] = round(cpu_pct_sum, 1) if procs[bucket] else None
            prev_proc = cur_proc

            ram_used_mb, ram_total_mb = _read_sys_ram_mb()
            gpu_info = _query_nvidia_smi() if self.has_nvidia_smi else dict(self._tegra_latest)

            self.samples.append(
                {
                    "elapsed_s": round(time.monotonic() - t0, 2),
                    "active": self._active_evt.is_set(),
                    "gpu_util_pct": gpu_info.get("gpu_util_pct"),
                    "vram_used_mb": gpu_info.get("vram_used_mb"),
                    "vram_total_mb": gpu_info.get("vram_total_mb"),
                    "gpu_temp_c": gpu_info.get("gpu_temp_c"),
                    "gpu_power_w": gpu_info.get("gpu_power_w"),
                    "emc_util_pct": gpu_info.get("emc_util_pct"),
                    "sys_cpu_pct": sys_cpu_pct,
                    "sys_ram_used_mb": ram_used_mb,
                    "sys_ram_total_mb": ram_total_mb,
                    "zed_cpu_pct": proc_stats["zed_cpu_pct"],
                    "zed_ram_mb": proc_stats["zed_ram_mb"],
                    "conv_cpu_pct": proc_stats["conv_cpu_pct"],
                    "conv_ram_mb": proc_stats["conv_ram_mb"],
                }
            )

    def stop(self):
        self._stop_evt.set()
        if self._tegra_proc:
            try:
                self._tegra_proc.terminate()
            except Exception:
                pass
        if self._thread:
            self._thread.join(timeout=2.0)

    def summarize(self):
        active = [s for s in self.samples if s.get("active")]
        pool = active if active else self.samples

        def _vals(key):
            return [s[key] for s in pool if s.get(key) is not None]

        def _stat(key):
            v = _vals(key)
            if not v:
                return None, None
            return round(safe_mean(v), 1), round(max(v), 1)

        gpu_vals = _vals("gpu_util_pct")
        gpu_mean, gpu_peak = _stat("gpu_util_pct")
        gpu_p95 = round(percentile(gpu_vals, 95), 1) if gpu_vals else None
        vram_mean, vram_peak = _stat("vram_used_mb")
        _, temp_peak = _stat("gpu_temp_c")
        pwr_mean, pwr_peak = _stat("gpu_power_w")
        emc_mean, emc_peak = _stat("emc_util_pct")
        cpu_mean, cpu_peak = _stat("sys_cpu_pct")
        ram_mean, ram_peak = _stat("sys_ram_used_mb")
        zcpu_mean, _ = _stat("zed_cpu_pct")
        _, zram_peak = _stat("zed_ram_mb")
        ccpu_mean, _ = _stat("conv_cpu_pct")
        _, cram_peak = _stat("conv_ram_mb")

        return {
            "hw_samples_active": len(pool),
            "rviz_running": self.rviz_detected,
            "gpu_util_mean_pct": gpu_mean,
            "gpu_util_p95_pct": gpu_p95,
            "gpu_util_peak_pct": gpu_peak,
            "vram_mean_mb": vram_mean,
            "vram_peak_mb": vram_peak,
            "gpu_temp_peak_c": temp_peak,
            "gpu_power_mean_w": pwr_mean,
            "gpu_power_peak_w": pwr_peak,
            "emc_util_mean_pct": emc_mean,
            "emc_util_peak_pct": emc_peak,
            "sys_cpu_mean_pct": cpu_mean,
            "sys_cpu_peak_pct": cpu_peak,
            "sys_ram_mean_mb": ram_mean,
            "sys_ram_peak_mb": ram_peak,
            "zed_proc_cpu_mean_pct": zcpu_mean,
            "zed_proc_ram_peak_mb": zram_peak,
            "conv_proc_cpu_mean_pct": ccpu_mean,
            "conv_proc_ram_peak_mb": cram_peak,
        }


# ---------------------------------------------------------------------------
# Non-Blocking Background JSONL Writer (Zero Callback I/O Overhead)
# ---------------------------------------------------------------------------

class AsyncJsonlWriter:
    """Writes frame dicts to JSONL on a background thread so ROS 2 callbacks never stall."""

    def __init__(self, path):
        self.path = Path(path)
        self._q = queue.Queue(maxsize=4096)
        self._thread = threading.Thread(target=self._worker, daemon=True)
        self._dropped = 0
        self._thread.start()

    def write(self, doc):
        try:
            self._q.put_nowait(doc)
        except queue.Full:
            self._dropped += 1

    def _worker(self):
        with open(self.path, "w", encoding="utf-8", buffering=1024 * 64) as f:
            while True:
                item = self._q.get()
                if item is None:
                    break
                f.write(json.dumps(item, separators=(",", ":")) + "\n")

    def close(self):
        self._q.put(None)
        self._thread.join(timeout=10.0)


# ---------------------------------------------------------------------------
# Core Perception + Stability Analytics (Shared by Live Record & Offline Mode)
# ---------------------------------------------------------------------------

def compute_detection_and_stability_metrics(frames):
    """
    Compute BOTH raw ZED output metrics (backward-compatible) AND clean active OK-only
    metrics (excluding OFF=0, SEARCHING=2, TERMINATED=3 tracking ghosts).
    """
    n_frames = len(frames)
    if n_frames == 0:
        return {"obj_det_frames": 0}

    # Raw counters (all objects published by ZED)
    raw_counts = Counter()
    raw_nan = 0
    raw_zero = 0
    total_raw_objs = 0
    non_ok_ghosts = 0

    # Active OK counters (real tracked OK cones, or all detections if tracking is OFF)
    ok_counts = Counter()
    ok_nan = 0
    ok_zero = 0
    confs_4cls = []
    confs_by_cls = defaultdict(list)
    valid_dists_4cls = []
    far_10m_total = 0
    far_12m_total = 0
    far_15m_total = 0
    tracks_4cls = defaultdict(list)  # track_id -> list of (frame_idx, label, conf, x, y, z, finite)

    for fidx, frame in enumerate(frames):
        for obj in frame["objects"]:
            total_raw_objs += 1
            lbl = normalize_label(obj.get("label", ""))
            raw_counts[lbl] += 1

            conf = float(obj.get("confidence", 0.0))
            pos = obj.get("position", [float("nan")] * 3)
            x, y, z = float(pos[0]), float(pos[1]), float(pos[2])
            finite = math.isfinite(x) and math.isfinite(y) and math.isfinite(z)
            is_zero = finite and (x == 0.0 and y == 0.0 and z == 0.0)

            if not finite:
                raw_nan += 1
            elif is_zero:
                raw_zero += 1

            ok = is_active_ok_object(obj)
            if not ok:
                non_ok_ghosts += 1
                continue

            ok_counts[lbl] += 1
            if not finite:
                ok_nan += 1
            elif is_zero:
                ok_zero += 1

            if lbl in RACING_LABELS:
                confs_4cls.append(conf)
                confs_by_cls[lbl].append(conf)
                if finite and not is_zero:
                    dist = math.sqrt(x * x + y * y + z * z)
                    if 0.1 <= dist <= 25.0:
                        valid_dists_4cls.append(dist)
                        if dist >= 10.0:
                            far_10m_total += 1
                        if dist >= 12.0:
                            far_12m_total += 1
                        if dist >= 15.0:
                            far_15m_total += 1

                # Only group into tracks when tracking is actually enabled and ID >= 0
                if obj.get("tracking_available", False):
                    tid = obj.get("label_id")
                    if tid is not None and int(tid) >= 0:
                        tracks_4cls[int(tid)].append((fidx, lbl, conf, x, y, z, finite and not is_zero))

    total_raw_4cls = sum(raw_counts[c] for c in RACING_LABELS)
    total_ok_4cls = sum(ok_counts[c] for c in RACING_LABELS)

    # Stability & flicker metrics across unique OK 4-class tracks
    lifespans = []
    continuities = []
    short_flicker = 0
    class_switches = 0
    pos_step_jumps_cm = []

    for tid, obs in tracks_4cls.items():
        unique_frames = sorted(set(o[0] for o in obs))
        n_obs = len(unique_frames)
        lifespans.append(n_obs)
        if n_obs <= 2:
            short_flicker += 1
        span = unique_frames[-1] - unique_frames[0] + 1
        if span >= 3:
            continuities.append(100.0 * n_obs / span)
        labels_seen = set(o[1] for o in obs)
        if len(labels_seen) > 1:
            class_switches += 1

        obs_sorted = sorted(obs, key=lambda r: r[0])
        for a, b in zip(obs_sorted, obs_sorted[1:]):
            if b[0] == a[0] + 1 and a[6] and b[6]:
                dx = b[3] - a[3]
                dy = b[4] - a[4]
                dz = b[5] - a[5]
                step_cm = math.sqrt(dx * dx + dy * dy + dz * dz) * 100.0
                if step_cm < 500.0:
                    pos_step_jumps_cm.append(step_cm)

    n_tracks = len(tracks_4cls)
    ghost_pct = round(100.0 * non_ok_ghosts / total_raw_objs, 1) if total_raw_objs else 0.0

    return {
        "obj_det_frames": n_frames,
        # Active OK-only detection rates (what actually reaches SLAM!)
        "ok_4cls_per_frame": round(total_ok_4cls / n_frames, 2),
        "ok_yellow_per_frame": round(ok_counts["yellow"] / n_frames, 2),
        "ok_blue_per_frame": round(ok_counts["blue"] / n_frames, 2),
        "ok_orange_per_frame": round(ok_counts["orange"] / n_frames, 2),
        "ok_large_orange_per_frame": round(ok_counts["large_orange"] / n_frames, 2),
        "ok_unknown_per_frame": round(ok_counts["unknown"] / n_frames, 2),
        "non_ok_ghost_pct": ghost_pct,
        "ok_nan_count": ok_nan,
        "ok_zero_count": ok_zero,
        # Legacy raw rates (kept for comparison with pre-v2 runs)
        "cones_per_frame_4cls": round(total_raw_4cls / n_frames, 2),
        "yellow_per_frame": round(raw_counts["yellow"] / n_frames, 2),
        "blue_per_frame": round(raw_counts["blue"] / n_frames, 2),
        "orange_per_frame": round(raw_counts["orange"] / n_frames, 2),
        "large_orange_per_frame": round(raw_counts["large_orange"] / n_frames, 2),
        "unknown_per_frame": round(raw_counts["unknown"] / n_frames, 2),
        "total_detections_4cls": total_ok_4cls,
        "total_detections_unknown": ok_counts["unknown"],
        # Confidence & 3D distance (measured strictly on clean active OK detections)
        "conf_4cls_mean_pct": round(safe_mean(confs_4cls), 1) if confs_4cls else None,
        "conf_4cls_median_pct": round(safe_median(confs_4cls), 1) if confs_4cls else None,
        "conf_4cls_p10_pct": round(percentile(confs_4cls, 10), 1) if confs_4cls else None,
        "conf_yellow_mean_pct": round(safe_mean(confs_by_cls["yellow"]), 1) if confs_by_cls["yellow"] else None,
        "conf_blue_mean_pct": round(safe_mean(confs_by_cls["blue"]), 1) if confs_by_cls["blue"] else None,
        "conf_orange_mean_pct": round(safe_mean(confs_by_cls["orange"]), 1) if confs_by_cls["orange"] else None,
        "conf_large_orange_mean_pct": round(safe_mean(confs_by_cls["large_orange"]), 1) if confs_by_cls["large_orange"] else None,
        "dist_4cls_mean_m": round(safe_mean(valid_dists_4cls), 2) if valid_dists_4cls else None,
        "dist_4cls_p90_m": round(percentile(valid_dists_4cls, 90), 2) if valid_dists_4cls else None,
        "dist_4cls_max_m": round(max(valid_dists_4cls), 2) if valid_dists_4cls else None,
        "far_10m_per_frame": round(far_10m_total / n_frames, 2),
        "far_12m_per_frame": round(far_12m_total / n_frames, 2),
        "far_15m_per_frame": round(far_15m_total / n_frames, 2),
        "obj_det_nan_count": raw_nan,
        "obj_det_zero_count": raw_zero,
        # Tracking stability (only populated when ZED tracking is enabled)
        "unique_track_ids_4cls": n_tracks,
        "mean_track_lifespan_frames": round(safe_mean(lifespans), 1) if lifespans else None,
        "track_continuity_pct": round(safe_mean(continuities), 1) if continuities else None,
        "short_flicker_tracks_pct": round(100.0 * short_flicker / n_tracks, 1) if n_tracks else None,
        "class_switch_tracks_pct": round(100.0 * class_switches / n_tracks, 1) if n_tracks else None,
        "pos_step_jitter_median_cm": round(safe_median(pos_step_jumps_cm), 2) if pos_step_jumps_cm else None,
    }


# ---------------------------------------------------------------------------
# Mode 1: Live ROS 2 Benchmark Recorder
# ---------------------------------------------------------------------------

def run_live_benchmark(args):
    import rclpy
    from rclpy.node import Node
    from zed_msgs.msg import ObjectsStamped

    try:
        from asurt_msgs.msg import LandmarkArray
    except ImportError:
        LandmarkArray = None

    out_dir = Path(args.output_dir) / args.run_name
    out_dir.mkdir(parents=True, exist_ok=True)

    cfg = detect_pipeline_config()
    if args.model_label:
        cfg["model"] = args.model_label

    # Pre-flight scientific sanity warnings
    init_procs = _scan_ros_processes()
    if init_procs["rviz_running"]:
        print("WARNING: rviz2 is running! Close rviz2 during compute benchmarks so it does not skew GPU/VRAM.")
    if cfg.get("svo_loop") is True and args.svo_label != "live":
        print("WARNING: common_stereo.yaml has svo_loop=true. Set svo_loop=false for exact 1-pass SVO benchmarks.")

    hw = HardwareMonitor(interval_s=0.5)
    hw.start()

    save_log = not (args.no_save_log or args.no_save_yaml)
    log_writer = AsyncJsonlWriter(out_dir / "objects_log.jsonl") if save_log else None

    class BenchmarkNode(Node):
        def __init__(self):
            super().__init__("perception_benchmark_profiler")
            self.warmup_seen = 0
            self.frames = []
            self.obj_arrival_mono = []
            self.obj_arrival_by_stamp = {}
            self.live_e2e_lat_ms = []
            self.lm_arrival_mono = []
            self.lm_counts_per_frame = []
            self.conv_hop_ms = []
            self.lm_nan_count = 0
            self.lm_zero_count = 0
            self.last_msg_mono = None
            self.done = False

            self.sub_obj = self.create_subscription(
                ObjectsStamped,
                "/zed/zed_node/obj_det/objects",
                self.on_objects,
                20,
            )
            if LandmarkArray is not None:
                self.sub_lm = self.create_subscription(
                    LandmarkArray,
                    "/perception_landmarks",
                    self.on_landmarks,
                    20,
                )
            else:
                self.get_logger().warn("asurt_msgs not found; profiling /zed/zed_node/obj_det/objects only.")

            self.timer = self.create_timer(0.5, self.check_idle)
            self.get_logger().info(
                f"Benchmark v2 ready | run='{args.run_name}' | svo='{args.svo_label}' | "
                f"model='{cfg['model']}' | depth={cfg['depth_mode']} | fp16={cfg['fp16']} | "
                f"pub_fps={cfg['pub_frame_rate']} | warmup={args.warmup_frames}fr | "
                f"log={'async_jsonl' if save_log else 'OFF'}"
            )
            self.get_logger().info(
                f"Waiting for /zed/zed_node/obj_det/objects (max_frames={args.max_frames}, "
                f"idle_timeout={args.idle_timeout}s)..."
            )

        def on_objects(self, msg):
            if self.done:
                return
            now_mono = time.monotonic()
            now_wall = time.time()
            self.last_msg_mono = now_mono

            # Discard cold-start warm-up frames so TensorRT/CUDA init spikes never skew metrics
            if self.warmup_seen < args.warmup_frames:
                self.warmup_seen += 1
                if self.warmup_seen == 1:
                    self.get_logger().info(f"Warming up: discarding first {args.warmup_frames} frames...")
                if self.warmup_seen == args.warmup_frames:
                    self.get_logger().info("Warm-up complete! Starting steady-state measurement.")
                return

            hw.mark_active()
            self.obj_arrival_mono.append(now_mono)

            stamp_key = (int(msg.header.stamp.sec), int(msg.header.stamp.nanosec))
            stamp_s = stamp_key[0] + stamp_key[1] * 1e-9
            self.obj_arrival_by_stamp[stamp_key] = now_mono

            # True live capture-to-receive latency only if header clock is close to system clock
            diff_s = now_wall - stamp_s
            if 0.0 <= diff_s <= 60.0:
                self.live_e2e_lat_ms.append(diff_s * 1000.0)

            objs_simple = []
            objs_log = []
            for obj in msg.objects:
                pos = [float(obj.position[0]), float(obj.position[1]), float(obj.position[2])]
                vel = [float(obj.velocity[0]), float(obj.velocity[1]), float(obj.velocity[2])]
                dims = [float(obj.dimensions_3d[0]), float(obj.dimensions_3d[1]), float(obj.dimensions_3d[2])]
                entry = {
                    "label": str(obj.label),
                    "label_id": int(obj.label_id),
                    "sublabel": str(obj.sublabel),
                    "confidence": float(obj.confidence),
                    "position": pos,
                    "velocity": vel,
                    "dimensions_3d": dims,
                    "tracking_available": bool(obj.tracking_available),
                    "tracking_state": int(obj.tracking_state),
                    "action_state": int(obj.action_state),
                }
                objs_simple.append(entry)

                if log_writer is not None:
                    corners = [[int(c.kp[0]), int(c.kp[1])] for c in obj.bounding_box_2d.corners]
                    l_entry = dict(entry)
                    l_entry["bbox_2d"] = corners
                    objs_log.append(l_entry)

            self.frames.append({"stamp_s": stamp_s, "objects": objs_simple})

            if log_writer is not None:
                log_writer.write(
                    {
                        "stamp": {"sec": stamp_key[0], "nanosec": stamp_key[1]},
                        "frame_id": str(msg.header.frame_id),
                        "objects": objs_log,
                    }
                )

            n = len(self.frames)
            if n == 1 or n % 50 == 0:
                fps_txt = ""
                if len(self.obj_arrival_mono) >= 2:
                    dt = self.obj_arrival_mono[-1] - self.obj_arrival_mono[0]
                    if dt > 0:
                        fps_txt = f" | steady FPS={(len(self.obj_arrival_mono) - 1) / dt:.1f}"
                ok_n = sum(1 for o in objs_simple if is_active_ok_object(o))
                self.get_logger().info(
                    f"Captured frame {n}/{args.max_frames} (raw={len(objs_simple)}, ok={ok_n}){fps_txt}"
                )

            if n >= args.max_frames:
                self.get_logger().info(f"Reached max_frames={args.max_frames}. Stopping cleanly.")
                self.done = True

        def on_landmarks(self, msg):
            if self.done:
                return
            stamp_key = (int(msg.header.stamp.sec), int(msg.header.stamp.nanosec))
            # Ignore warmup frames that were never recorded in obj_arrival_by_stamp
            if stamp_key not in self.obj_arrival_by_stamp:
                return
            now_mono = time.monotonic()
            self.lm_arrival_mono.append(now_mono)
            self.lm_counts_per_frame.append(len(msg.landmarks))
            hop_ms = (now_mono - self.obj_arrival_by_stamp[stamp_key]) * 1000.0
            if 0.0 <= hop_ms <= 5000.0:
                self.conv_hop_ms.append(hop_ms)
            for lm in msg.landmarks:
                x, y, z = float(lm.position.x), float(lm.position.y), float(lm.position.z)
                if not (math.isfinite(x) and math.isfinite(y) and math.isfinite(z)):
                    self.lm_nan_count += 1
                elif x == 0.0 and y == 0.0 and z == 0.0:
                    self.lm_zero_count += 1

        def check_idle(self):
            if self.last_msg_mono is not None and (time.monotonic() - self.last_msg_mono) >= args.idle_timeout:
                self.get_logger().info(
                    f"No new messages for {args.idle_timeout}s (SVO finished). Finalizing benchmark..."
                )
                self.done = True

    rclpy.init()
    node = BenchmarkNode()
    try:
        while rclpy.ok() and not node.done:
            rclpy.spin_once(node, timeout_sec=0.05)
    except KeyboardInterrupt:
        print("\nInterrupted by user — finalizing saved frames...")
    finally:
        if log_writer is not None:
            log_writer.close()
        hw.stop()
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()

    # Steady-state timing & FPS stats
    dt_obj_ms = [
        (b - a) * 1000.0
        for a, b in zip(node.obj_arrival_mono, node.obj_arrival_mono[1:])
        if (b - a) > 0
    ]
    total_wall_s = (
        node.obj_arrival_mono[-1] - node.obj_arrival_mono[0]
        if len(node.obj_arrival_mono) >= 2
        else 0.0
    )
    obj_fps = ((len(node.obj_arrival_mono) - 1) / total_wall_s) if total_wall_s > 0 else None

    lm_wall_s = (
        node.lm_arrival_mono[-1] - node.lm_arrival_mono[0]
        if len(node.lm_arrival_mono) >= 2
        else 0.0
    )
    lm_fps = ((len(node.lm_arrival_mono) - 1) / lm_wall_s) if lm_wall_s > 0 else None

    det_stats = compute_detection_and_stability_metrics(node.frames)
    hw_stats = hw.summarize()

    summary = {
        "profiler_version": 2,
        "run_name": args.run_name,
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "svo_label": args.svo_label,
        "warmup_frames_discarded": node.warmup_seen,
        **cfg,
        "duration_wall_s": round(total_wall_s, 2),
        "obj_det_fps": round(obj_fps, 2) if obj_fps is not None else None,
        "frame_dt_mean_ms": round(safe_mean(dt_obj_ms), 2) if dt_obj_ms else None,
        "frame_dt_median_ms": round(safe_median(dt_obj_ms), 2) if dt_obj_ms else None,
        "frame_dt_p95_ms": round(percentile(dt_obj_ms, 95), 2) if dt_obj_ms else None,
        "frame_dt_p99_ms": round(percentile(dt_obj_ms, 99), 2) if dt_obj_ms else None,
        "frame_dt_max_ms": round(max(dt_obj_ms), 2) if dt_obj_ms else None,
        "landmarks_frames": len(node.lm_arrival_mono),
        "landmarks_fps": round(lm_fps, 2) if lm_fps is not None else None,
        "landmarks_cones_per_frame": round(safe_mean(node.lm_counts_per_frame), 2) if node.lm_counts_per_frame else None,
        "conv_hop_mean_ms": round(safe_mean(node.conv_hop_ms), 2) if node.conv_hop_ms else None,
        "conv_hop_median_ms": round(safe_median(node.conv_hop_ms), 2) if node.conv_hop_ms else None,
        "conv_hop_p95_ms": round(percentile(node.conv_hop_ms, 95), 2) if node.conv_hop_ms else None,
        "conv_hop_p99_ms": round(percentile(node.conv_hop_ms, 99), 2) if node.conv_hop_ms else None,
        "live_e2e_lat_mean_ms": round(safe_mean(node.live_e2e_lat_ms), 2) if node.live_e2e_lat_ms else None,
        "live_e2e_lat_p95_ms": round(percentile(node.live_e2e_lat_ms, 95), 2) if node.live_e2e_lat_ms else None,
        "landmarks_nan_count": node.lm_nan_count,
        "landmarks_zero_count": node.lm_zero_count,
        **det_stats,
        **hw_stats,
    }

    if hw.samples:
        trace_path = out_dir / "hardware_trace.csv"
        with open(trace_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(hw.samples[0].keys()))
            writer.writeheader()
            writer.writerows(hw.samples)

    summary_path = out_dir / "metrics_summary.json"
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print_single_summary(summary, out_dir)


def print_single_summary(s, out_dir=None):
    def fmt(v, suffix=""):
        return "-" if v is None else f"{v}{suffix}"

    print("\n" + "=" * 82)
    print(f"BENCHMARK SUMMARY: {s.get('run_name')}  |  Model: {s.get('model')}  |  SVO: {s.get('svo_label')}")
    print(
        f"Config: depth={fmt(s.get('depth_mode'))} | fp16={fmt(s.get('fp16'))} | "
        f"24bit={fmt(s.get('bit24_rgb'))} | tracking={fmt(s.get('enable_tracking'))} | "
        f"pub_fps={fmt(s.get('pub_frame_rate'))} | warmup={fmt(s.get('warmup_frames_discarded'))}fr"
    )
    print("=" * 82)
    print(
        f"Frames: {s.get('obj_det_frames', 0)} ({fmt(s.get('duration_wall_s'), 's')}) | "
        f"ObjDet FPS: {fmt(s.get('obj_det_fps'), ' Hz')} | "
        f"Landmarks FPS: {fmt(s.get('landmarks_fps'), ' Hz')} ({fmt(s.get('landmarks_cones_per_frame'))} lm/fr)"
    )
    print(
        f"Frame dt (ms): mean={fmt(s.get('frame_dt_mean_ms'))}, med={fmt(s.get('frame_dt_median_ms'))}, "
        f"p95={fmt(s.get('frame_dt_p95_ms'))}, p99={fmt(s.get('frame_dt_p99_ms'))}, max={fmt(s.get('frame_dt_max_ms'))}"
    )
    print(
        f"Conv Hop (ms): mean={fmt(s.get('conv_hop_mean_ms'))}, med={fmt(s.get('conv_hop_median_ms'))}, "
        f"p95={fmt(s.get('conv_hop_p95_ms'))}, p99={fmt(s.get('conv_hop_p99_ms'))}"
    )
    if s.get("live_e2e_lat_mean_ms") is not None:
        print(
            f"Live E2E Latency (ms): mean={s['live_e2e_lat_mean_ms']}, p95={s['live_e2e_lat_p95_ms']}"
        )

    print("-" * 82)
    print(
        f"GPU Util: mean={fmt(s.get('gpu_util_mean_pct'), '%')}, p95={fmt(s.get('gpu_util_p95_pct'), '%')}, "
        f"peak={fmt(s.get('gpu_util_peak_pct'), '%')} | "
        f"VRAM: mean={fmt(s.get('vram_mean_mb'), ' MB')}, peak={fmt(s.get('vram_peak_mb'), ' MB')}"
    )
    print(
        f"Power/Temp: mean={fmt(s.get('gpu_power_mean_w'), ' W')}, peak={fmt(s.get('gpu_power_peak_w'), ' W')} | "
        f"Temp Peak={fmt(s.get('gpu_temp_peak_c'), 'C')} | "
        f"EMC BW: mean={fmt(s.get('emc_util_mean_pct'), '%')}, peak={fmt(s.get('emc_util_peak_pct'), '%')}"
    )
    print(
        f"System CPU: mean={fmt(s.get('sys_cpu_mean_pct'), '%')}, peak={fmt(s.get('sys_cpu_peak_pct'), '%')} | "
        f"zed_node CPU={fmt(s.get('zed_proc_cpu_mean_pct'), '%')} ({fmt(s.get('zed_proc_ram_peak_mb'), ' MB')}) | "
        f"conv CPU={fmt(s.get('conv_proc_cpu_mean_pct'), '%')} ({fmt(s.get('conv_proc_ram_peak_mb'), ' MB')})"
    )
    if s.get("rviz_running"):
        print("NOTE: rviz2 was detected running during this capture (GPU/VRAM includes RViz overhead).")

    print("-" * 82)
    print(
        f"Active OK Cones/Fr (4-cls): {fmt(s.get('ok_4cls_per_frame'))} "
        f"[Y:{fmt(s.get('ok_yellow_per_frame'))} B:{fmt(s.get('ok_blue_per_frame'))} "
        f"O:{fmt(s.get('ok_orange_per_frame'))} LO:{fmt(s.get('ok_large_orange_per_frame'))} | "
        f"unk:{fmt(s.get('ok_unknown_per_frame'))}]  (non-OK ghosts={fmt(s.get('non_ok_ghost_pct'), '%')})"
    )
    print(
        f"Raw ZED Cones/Fr (4-cls):   {fmt(s.get('cones_per_frame_4cls'))} "
        f"[Y:{fmt(s.get('yellow_per_frame'))} B:{fmt(s.get('blue_per_frame'))} "
        f"O:{fmt(s.get('orange_per_frame'))} LO:{fmt(s.get('large_orange_per_frame'))}]"
    )
    print(
        f"Confidence (OK 4-cls): mean={fmt(s.get('conf_4cls_mean_pct'), '%')}, "
        f"med={fmt(s.get('conf_4cls_median_pct'), '%')}, p10={fmt(s.get('conf_4cls_p10_pct'), '%')} | "
        f"Y={fmt(s.get('conf_yellow_mean_pct'))}% B={fmt(s.get('conf_blue_mean_pct'))}% "
        f"O={fmt(s.get('conf_orange_mean_pct'))}% LO={fmt(s.get('conf_large_orange_mean_pct'))}%"
    )
    print(
        f"Far-Cone Reach (OK): mean={fmt(s.get('dist_4cls_mean_m'), 'm')}, "
        f"p90={fmt(s.get('dist_4cls_p90_m'), 'm')}, max={fmt(s.get('dist_4cls_max_m'), 'm')} | "
        f">=10m:{fmt(s.get('far_10m_per_frame'))}/fr, >=12m:{fmt(s.get('far_12m_per_frame'))}/fr, "
        f">=15m:{fmt(s.get('far_15m_per_frame'))}/fr"
    )
    print(
        f"STABILITY (OK tracks): unique_IDs={fmt(s.get('unique_track_ids_4cls'))}, "
        f"lifespan={fmt(s.get('mean_track_lifespan_frames'), ' fr')}, "
        f"continuity={fmt(s.get('track_continuity_pct'), '%')}, "
        f"flicker<=2fr={fmt(s.get('short_flicker_tracks_pct'), '%')}, "
        f"color_flip={fmt(s.get('class_switch_tracks_pct'), '%')}, "
        f"3D_jitter={fmt(s.get('pos_step_jitter_median_cm'), ' cm')}"
    )
    print(
        f"Invalid 3D: Raw ObjDet NaN={fmt(s.get('obj_det_nan_count'))}, "
        f"OK ObjDet NaN={fmt(s.get('ok_nan_count'))}, "
        f"Landmarks NaN={fmt(s.get('landmarks_nan_count'))}, Landmarks (0,0,0)={fmt(s.get('landmarks_zero_count'))}"
    )
    if out_dir is not None:
        print(f"Saved files in: {out_dir}")
    print("=" * 82)


# ---------------------------------------------------------------------------
# Mode 2: Offline JSONL / Legacy YAML Log Analyzer
# ---------------------------------------------------------------------------

def run_offline_analyze(args):
    path = Path(args.analyze)
    if not path.is_file():
        sys.exit(f"File not found: {path}")

    frames = []
    stamps = []

    if path.suffix.lower() == ".jsonl":
        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                d = json.loads(line)
                st = d.get("stamp") or d.get("header", {}).get("stamp", {})
                ts = float(st.get("sec", 0)) + float(st.get("nanosec", 0)) * 1e-9
                stamps.append(ts)
                frames.append({"stamp_s": ts, "objects": d.get("objects", [])})
    else:
        if yaml is None:
            sys.exit("PyYAML is required to load legacy .yaml logs.")
        with open(path, "r", encoding="utf-8") as f:
            docs = [d for d in yaml.safe_load_all(f) if isinstance(d, dict) and "header" in d]
        for d in docs:
            st = d["header"]["stamp"]
            ts = float(st["sec"]) + float(st["nanosec"]) * 1e-9
            stamps.append(ts)
            frames.append({"stamp_s": ts, "objects": d.get("objects", [])})

    dts_ms = [(b - a) * 1000.0 for a, b in zip(stamps, stamps[1:]) if (b - a) > 0]
    dur = (stamps[-1] - stamps[0]) if len(stamps) >= 2 else 0.0
    fps = ((len(stamps) - 1) / dur) if dur > 0 else None

    summary = {
        "run_name": path.parent.name if path.stem == "objects_log" else path.stem,
        "svo_label": "offline_log",
        "model": "from_log",
        "duration_wall_s": round(dur, 2),
        "obj_det_fps": round(fps, 2) if fps is not None else None,
        "frame_dt_mean_ms": round(safe_mean(dts_ms), 2) if dts_ms else None,
        "frame_dt_median_ms": round(safe_median(dts_ms), 2) if dts_ms else None,
        "frame_dt_p95_ms": round(percentile(dts_ms, 95), 2) if dts_ms else None,
        "frame_dt_p99_ms": round(percentile(dts_ms, 99), 2) if dts_ms else None,
        "frame_dt_max_ms": round(max(dts_ms), 2) if dts_ms else None,
        **compute_detection_and_stability_metrics(frames),
    }
    print_single_summary(summary)


# ---------------------------------------------------------------------------
# Mode 3: Side-by-Side Run Comparison Table
# ---------------------------------------------------------------------------

def run_compare(args):
    root = Path(args.output_dir)
    if not root.is_dir():
        sys.exit(f"No benchmark results directory found at: {root}")

    summaries = []
    for p in sorted(root.glob("*/metrics_summary.json")):
        with open(p, "r", encoding="utf-8") as f:
            s = json.load(f)
        if args.svo_label and args.svo_label != "unspecified" and s.get("svo_label") != args.svo_label:
            continue
        summaries.append(s)

    if not summaries:
        sys.exit("No matching metrics_summary.json files found to compare.")

    def c(v, fmt_str="{}"):
        return "-" if v is None else fmt_str.format(v)

    print("\n=== TABLE 1: COMPUTE PERFORMANCE (FPS, p95/p99 Latency, GPU, Power, VRAM, CPU) ===")
    hdr1 = (
        f"{'Run':<26} | {'Model':<24} | {'SVO':<10} | {'FPS':>5} | {'p95ms':>5} | {'p99ms':>5} | "
        f"{'GPU%':>5} | {'PwrW':>5} | {'VRAM':>5} | {'CPU%':>5}"
    )
    print(hdr1)
    print("-" * len(hdr1))
    for s in summaries:
        print(
            f"{str(s.get('run_name', ''))[:26]:<26} | {str(s.get('model', ''))[:24]:<24} | "
            f"{str(s.get('svo_label', ''))[:10]:<10} | {c(s.get('obj_det_fps')):>5} | "
            f"{c(s.get('frame_dt_p95_ms')):>5} | {c(s.get('frame_dt_p99_ms')):>5} | "
            f"{c(s.get('gpu_util_mean_pct')):>5} | {c(s.get('gpu_power_mean_w')):>5} | "
            f"{c(s.get('vram_peak_mb')):>5} | {c(s.get('sys_cpu_mean_pct')):>5}"
        )

    print("\n=== TABLE 2: PERCEPTION QUALITY & STABILITY (OK Cones, Far Reach, Ghosts, NaNs) ===")
    hdr2 = (
        f"{'Run':<26} | {'OK/fr':>5} | {'Raw/fr':>6} | {'Ghost%':>6} | {'>=10m':>5} | "
        f"{'Conf%':>5} | {'Cont%':>5} | {'Flkr%':>5} | {'JitCm':>5} | {'RawNaN':>6} | {'LmNaN':>5}"
    )
    print(hdr2)
    print("-" * len(hdr2))
    for s in summaries:
        ok_val = s.get("ok_4cls_per_frame")
        print(
            f"{str(s.get('run_name', ''))[:26]:<26} | {c(ok_val):>5} | "
            f"{c(s.get('cones_per_frame_4cls')):>6} | {c(s.get('non_ok_ghost_pct')):>6} | "
            f"{c(s.get('far_10m_per_frame')):>5} | {c(s.get('conf_4cls_mean_pct')):>5} | "
            f"{c(s.get('track_continuity_pct')):>5} | {c(s.get('short_flicker_tracks_pct')):>5} | "
            f"{c(s.get('pos_step_jitter_median_cm')):>5} | {c(s.get('obj_det_nan_count')):>6} | "
            f"{c(s.get('landmarks_nan_count')):>5}"
        )

    csv_out = root / "comparison_table.csv"
    all_keys = list(dict.fromkeys(k for s in summaries for k in s.keys()))
    with open(csv_out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=all_keys)
        w.writeheader()
        w.writerows(summaries)
    print(f"\nSaved full comparison CSV to: {csv_out}")


def parse_args():
    p = argparse.ArgumentParser(description="ASURT ZED 2i Perception Benchmark & Hardware Profiler (v2)")
    p.add_argument("--run-name", type=str, help="Unique name for this benchmark run (e.g. yolo26s_phaseA_clip1)")
    p.add_argument("--svo-label", type=str, default="unspecified", help="Short label for the SVO clip or 'live'")
    p.add_argument("--model-label", type=str, default=None, help="Override auto-detected ONNX model filename")
    p.add_argument("--warmup-frames", type=int, default=30, help="Cold-start frames to discard before timing (default: 30)")
    p.add_argument("--max-frames", type=int, default=2000, help="Maximum steady-state frames to record (default: 2000)")
    p.add_argument("--idle-timeout", type=float, default=8.0, help="Auto-stop seconds after last message (default: 8s)")
    p.add_argument("--no-save-log", action="store_true", help="Skip saving objects_log.jsonl (zero disk I/O mode)")
    p.add_argument("--no-save-yaml", action="store_true", help="Alias for --no-save-log (backward compatible)")
    p.add_argument(
        "--output-dir",
        type=str,
        default="/home/mohamed-sameh/fs-system-26/Perception/ros2_ws/benchmark_results",
        help="Root directory for saved benchmark runs",
    )
    p.add_argument("--compare", action="store_true", help="Print side-by-side comparison of all saved runs")
    p.add_argument("--analyze", type=str, default=None, help="Analyze an existing objects_log.jsonl or .yaml offline")
    return p.parse_args()


def main():
    args = parse_args()
    if args.compare:
        run_compare(args)
    elif args.analyze:
        run_offline_analyze(args)
    elif args.run_name:
        run_live_benchmark(args)
    else:
        print("Specify --run-name <name>, --compare, or --analyze <log_file>. Use -h for help.")
        sys.exit(1)


if __name__ == "__main__":
    main()
