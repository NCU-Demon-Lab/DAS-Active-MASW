# -*- coding: utf-8 -*-
# =============================================================================
# Author: L.K
# 未經 L.K 授權，禁止複製、修改或散布本程式。
# =============================================================================
"""
FV processing pipeline — cleaned & refactored
--------------------------------------------
重整重點：
1) 以 dataclass 管理設定，集中與驗證。
2) 功能模組化，函式依職責分區：I/O、前處理、互動圈選、FV 轉換、SNR、繪圖、輸出。
3) 可重用的 variable-area wiggle（黑色填充）封裝成 plot_wiggle_trace。
4) FV 轉換內部避免重複 meshgrid，預先計算、減少配置開銷。
5) SNR 流程保持你的邏輯，但收斂命名與註解；提供視覺化鉤子。
6) 加上型別註記、較為一致的 log 訊息；保留原互動 UI 與鍵盤操作。

維持相容：
- main() 仍從 SPACE_RANGES 逐一處理，並可互動選取結果後輸出 .npz 與 .DC。
- 大部分函式名稱保留（或提供 shim），因此你可逐步替換。

改動（A 方案）：
- 只做「顯示用內插」：把 A(f,v) 內插到更密的格點再畫 imshow
  => 圖更細緻，但不改變實際 df / 物理解析度
"""
from __future__ import annotations

import os
import re
import sys
import logging

# Windows 編碼問題修復
if sys.platform == 'win32':
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')
    sys.stderr.reconfigure(encoding='utf-8', errors='replace')

from dataclasses import dataclass, field
from typing import Optional, Sequence

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from numpy.fft import fft, rfft, irfft, rfftfreq
from obspy import read
from scipy.interpolate import interp1d, RegularGridInterpolator
from scipy.signal import find_peaks, butter, sosfiltfilt
from tqdm import tqdm

# =============================================================================
# Dataclasses for config
# =============================================================================
@dataclass
class Range:
    min: float
    max: float
    step: Optional[float] = None

@dataclass
class PreprocConfig:
    one_bit: bool = False
    spec_whiten: bool = False  # 關閉白化，避免邊緣 channel 振幅被放大
    spec_fmin: float = 0.1  # 放寬白化頻帶下限 (從 0.5 改為 0.1)
    spec_fmax: float = 150
    spec_smooth_bw: float = 0.1
    apply_to: str = 'for_v'  # 'for_v' / 'both'
    taper_frac: float = 0.01
    # 濾波器設定
    enable_bandpass: bool = True
    bandpass_fmin: float = 10.0  # Bandpass 低頻截止頻率 (Hz)
    bandpass_fmax: float = 50.0  # Bandpass 高頻截止頻率 (Hz)
    bandpass_order: int = 4  # 濾波器階數

@dataclass
class SNRThresholds:
    min: float
    max: float

@dataclass
class SNRConfig:
    mode: str = 'db'  # 'linear' / 'db' / 'norm01'
    window_size: int = 5
    min_half_width: int = 3
    max_half_width: int = 15
    other_peak_prominence: float = 0.15
    other_peak_guard: float = 1.5
    robust_noise: bool = True
    default_value: float = 1.0
    linear_thresholds: SNRThresholds = field(default_factory=lambda: SNRThresholds(1.5, 10.0))
    db_thresholds: SNRThresholds = field(default_factory=lambda: SNRThresholds(3.0, 20.0))
    norm01_thresholds: SNRThresholds = field(default_factory=lambda: SNRThresholds(0.6, 0.9))
    enable_filtering: bool = True
    min_snr_ratio: float = 0.5
    show_distribution: bool = True
    auto_adjust_thresholds: bool = True

@dataclass
class Config:
    time_range: Range
    space_range: Range
    velocity_range: Range
    freq_range: Range
    kaiser_beta: float
    channel_spacing: float
    preproc: PreprocConfig = field(default_factory=PreprocConfig)
    snr: SNRConfig = field(default_factory=SNRConfig)
    # FV transform method
    fv_method: str = "phase"  # "fv" (Fourier/slant-stack) or "phase" (Park 1998a Phase-Shift)
    wave_direction: str = "left_to_right"  # "left_to_right" 或 "right_to_left"
    target_duration: float = 0.0  # 目標時間長度（秒），用於改善低頻解析度，0 表示不補零

# =============================================================================
# 參數設定區 - 請在這裡修改所有設定
# =============================================================================

# 資料路徑設定
FV_PATH  =  r"C:\Users\drago\Desktop\Activve\earthwork\shot4\shot2\1.29_1.59"
SAVE_DIR =  r"C:\Users\drago\Desktop\Activve\earthwork\FV\FV01"

# 空間範圍設定
SPACE_RANGES: list[tuple[float, float]] = [
    (0,50),  # 相對距離（從 0 開始，對應 CH035~CH075 約 21.2 m）
]

# 排除通道設定
EXCLUDE_CHANNELS: set[int] = set()

# 處理參數設定
CONFIG = Config(
    time_range=Range(0,0.5),  # 10秒資料
    space_range=Range(0, 180),  # 全部 37 通道
    velocity_range=Range(100, 1500, 0.5),
    freq_range=Range(10, 100, 0.5),
    kaiser_beta=10,
    channel_spacing=0.53,
    preproc=PreprocConfig(
        spec_whiten=True,
        spec_fmin=10,
        spec_fmax=80,
        enable_bandpass=True,
        bandpass_fmin=10.0,
        bandpass_fmax=100.0,
        bandpass_order=4,
    ),
)

# -------------------------------------------------------------------------
# 顯示用 FV 內插設定（A 方案）
# -------------------------------------------------------------------------
FV_DISPLAY_UPSAMPLE = True   # True: 用內插後的 A_disp 畫圖
FV_UPSAMPLE_F_FACTOR = 4     # 頻率方向加密倍數
FV_UPSAMPLE_V_FACTOR = 4     # 速度方向加密倍數
FV_UPSAMPLE_METHOD   = "linear"  # "linear" or "nearest"

# -----------------------------------------------------------------------------
# Logging & font
# -----------------------------------------------------------------------------
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("fv")

try:
    plt.rcParams['font.sans-serif'] = ['Microsoft JhengHei', 'Microsoft YaHei', 'SimHei', 'DejaVu Sans']
    plt.rcParams['axes.unicode_minus'] = False
except Exception:
    logger.warning("無法設定中文字體，將使用預設字體")


# =============================================================================
# Display-only FV upsampling (A方案)
# =============================================================================
def upsample_fv_for_display(
    A: np.ndarray,
    f: np.ndarray,
    v: np.ndarray,
    f_factor: int = 4,
    v_factor: int = 4,
    method: str = "linear",
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    只用於顯示：把 A(f, v) 內插到更密的 (f_up, v_up) 網格，再畫 imshow。
    - A shape: (len(f), len(v))
    - return A_up shape: (len(f_up), len(v_up))
    """
    if A.size == 0 or len(f) < 2 or len(v) < 2:
        return A, f, v

    f_factor = max(1, int(f_factor))
    v_factor = max(1, int(v_factor))

    f_up = np.linspace(float(f.min()), float(f.max()), len(f) * f_factor)
    v_up = np.linspace(float(v.min()), float(v.max()), len(v) * v_factor)

    # RegularGridInterpolator expects grid axes increasing
    interp = RegularGridInterpolator((f, v), A, method=method, bounds_error=False, fill_value=0.0)

    Fg, Vg = np.meshgrid(f_up, v_up, indexing="xy")  # shapes: (len(v_up), len(f_up))
    pts = np.column_stack([Fg.ravel(), Vg.ravel()])  # (N,2)
    A_up = interp(pts).reshape(len(v_up), len(f_up)).T  # -> (len(f_up), len(v_up))
    return A_up, f_up, v_up


# -------------------------------------------------------------------------
# Utility functions
# -------------------------------------------------------------------------
def one_bit_normalize(nddat: np.ndarray) -> np.ndarray:
    """時間域 1-bit：保留符號，去掉振幅資訊。"""
    return np.sign(nddat + 1e-12)


def apply_zeropadding(nddat: np.ndarray, t: np.ndarray, dt: float, target_duration: float = 0.0) -> tuple[np.ndarray, np.ndarray]:
    """
    對資料進行時間窗補零以改善低頻解析度（你目前 A方案不需要動它，但保留）
    """
    current_duration = t.max() - t.min()

    if current_duration < target_duration:
        points_to_add = int((target_duration - current_duration) / dt)
        zeros_to_add = np.zeros((points_to_add, nddat.shape[1]))
        nddat_padded = np.vstack([nddat, zeros_to_add])
        t_padded = np.concatenate([t, np.arange(t.max() + dt, t.max() + dt + points_to_add * dt, dt)])

        logger.info(f"⏰ 時間窗補零處理:")
        logger.info(f"   原始時間長度: {current_duration:.3f}s ({len(t)} 點)")
        logger.info(f"   補零後時間長度: {target_duration:.3f}s ({len(t_padded)} 點)")
        logger.info(f"   補零點數: {points_to_add} 點")
        logger.info(f"   時間範圍: {t_padded.min():.3f}s - {t_padded.max():.3f}s")

        return nddat_padded, t_padded
    else:
        logger.info(f"⏰ 時間長度已足夠: {current_duration:.3f}s >= {target_duration:.3f}s，無需補零")
        return nddat, t


def apply_bandpass_filter(nddat: np.ndarray, fs: float, fmin: float, fmax: float, order: int = 4) -> np.ndarray:
    nyquist = fs / 2.0
    if fmin <= 0 or fmax >= nyquist or fmin >= fmax:
        logger.warning(f"Bandpass 頻率範圍無效 (fmin={fmin}, fmax={fmax}, nyquist={nyquist:.1f})，跳過濾波")
        return nddat

    low = fmin / nyquist
    high = fmax / nyquist
    sos = butter(order, [low, high], btype='band', output='sos')

    filtered_data = np.zeros_like(nddat)
    for i in range(nddat.shape[1]):
        filtered_data[:, i] = sosfiltfilt(sos, nddat[:, i])

    logger.info(f"已應用 {order} 階 bandpass 濾波器（SOS），頻率範圍: {fmin}-{fmax} Hz")
    return filtered_data


def _taper_edges(y: np.ndarray, frac: float) -> np.ndarray:
    if not frac or frac <= 0:
        return y
    n = y.shape[0]
    m = int(max(1, round(n * frac)))
    w = np.ones(n)
    win = np.hanning(2 * m)
    w[:m] = win[:m]; w[-m:] = win[-m:]
    return (y.T * w).T


def spectral_whiten(nddat: np.ndarray, fs: float, fmin: float = 5.0, fmax: float = 200.0,
                    smooth_bw: float = 2.0) -> np.ndarray:
    n, m = nddat.shape
    Nfft = int(2 ** np.ceil(np.log2(n)))
    F = rfftfreq(Nfft, d=1.0 / fs)

    band = np.zeros_like(F)
    i1 = np.searchsorted(F, fmin, side='left')
    i2 = np.searchsorted(F, fmax, side='right')
    if i2 > i1:
        band[i1:i2] = 1.0
        df = max(F[1] - F[0], 1e-9)
        tbw = max(1, int(round(1.0 / df)))
        tbw = min(tbw, max(1, i2 - i1 - 1))
        taper = np.hanning(2 * tbw)
        band[i1:i1 + tbw] *= taper[:tbw]
        band[i2 - tbw:i2] *= taper[-tbw:]

    Y = rfft(nddat, n=Nfft, axis=0)
    mag = np.abs(Y)

    if smooth_bw > 0:
        df = max(F[1] - F[0], 1e-9)
        w = max(1, int(round(smooth_bw / df)))
        k = np.ones(w) / w
        mag = np.apply_along_axis(lambda a: np.convolve(a, k, mode='same'), 0, mag)

    eps = 1e-10
    Yw = Y * band[:, None] / (mag + eps)
    return irfft(Yw, n=Nfft, axis=0)[:n, :]


# -------------------------------------------------------------------------
# I/O & preprocessing
# -------------------------------------------------------------------------
def extract_channel_number(filename: str) -> Optional[int]:
    base = os.path.basename(filename)
    if not base.startswith("CH"):
        return None
    name = base.replace('.sac', '')
    ch_part = name.split('CH')[1]
    m = re.match(r'^(\d+)', ch_part)
    return int(m.group(1)) if m else None


def load_sac_data(folder_path: str) -> tuple[list, float, int]:
    if not os.path.exists(folder_path):
        raise FileNotFoundError(f"目錄不存在：{folder_path}")
    sac_files = sorted([os.path.join(folder_path, f) for f in os.listdir(folder_path) if f.endswith('.sac')])
    if not sac_files:
        raise ValueError(f"在 {folder_path} 中未找到SAC檔案")
    logger.info(f"找到 {len(sac_files)} 個SAC檔案")

    streams = []
    for f in sac_files:
        base = os.path.basename(f)
        if base.startswith('CH'):
            ch = extract_channel_number(f)
            if ch is None:
                logger.warning(f"無法解析檔名：{base}，跳過此檔案")
                continue
            if ch in EXCLUDE_CHANNELS:
                logger.info(f"排除通道 CH{ch}")
                continue
        tr = read(f)[0]
        tr.detrend("demean"); tr.detrend("linear")
        streams.append(tr)

    dt = streams[0].stats.delta
    min_length = min(len(tr.data) for tr in streams)
    total_time = (min_length - 1) * dt
    logger.info(f"dt: {dt}, 採樣率: {1/dt}")
    logger.info(f"資料長度: {min_length} 點, 總時間: {total_time:.3f}s")
    logger.info(f"時間軸範圍: 0.000s - {total_time:.3f}s")
    return streams, dt, min_length


def read_comsol_probe_file(file_path: str) -> np.ndarray:
    if not os.path.isfile(file_path):
        raise FileNotFoundError(f"找不到 COMSOL 探針檔案：{file_path}")
    matrix: list[list[float]] = []
    with open(file_path, "r", encoding="utf-8", errors="ignore") as f:
        for raw in f:
            line = raw.strip()
            if not line or line.startswith('%'):
                continue
            try:
                row = [float(token) for token in line.split()]
            except ValueError:
                continue
            matrix.append(row)
    if not matrix:
        raise ValueError(f"❌ 無法解析任何資料列，請檢查檔案格式：{file_path}")
    return np.asarray(matrix, dtype=float)


def load_comsol_probe_data(file_path: str, cfg: Config) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    logger.info(f"📄 讀取 COMSOL 探針資料：{file_path}")
    matrix = read_comsol_probe_file(file_path)
    if matrix.shape[1] < 2:
        raise ValueError("COMSOL 檔案至少需包含時間欄與一條探針資料")
    t_full = matrix[:, 0]
    data_full = matrix[:, 1:]
    if t_full.ndim != 1:
        t_full = t_full.reshape(-1)
    if data_full.ndim != 2:
        raise ValueError("COMSOL 探針資料格式異常，請確認欄位排列")
    if len(t_full) != data_full.shape[0]:
        raise ValueError("時間軸長度與資料列數不一致")
    if len(t_full) > 1:
        dt = float(np.median(np.diff(t_full)))
    else:
        dt = 1.0
    if dt <= 0:
        raise ValueError("偵測到非正採樣間隔，請檢查 COMSOL 檔案")

    t_mask = (t_full >= cfg.time_range.min) & (t_full <= cfg.time_range.max)
    if not np.any(t_mask):
        logger.warning(f"時間範圍 {cfg.time_range.min}-{cfg.time_range.max}s 沒有符合條件的時間點")
        adjusted_tmin = max(cfg.time_range.min, float(t_full.min()))
        adjusted_tmax = min(cfg.time_range.max, float(t_full.max()))
        if adjusted_tmin >= adjusted_tmax:
            adjusted_tmin = float(t_full.min()); adjusted_tmax = float(t_full.max())
        t_mask = (t_full >= adjusted_tmin) & (t_full <= adjusted_tmax)
        if not np.any(t_mask):
            raise ValueError("COMSOL 探針資料無可用時間點")

    n_channels = data_full.shape[1]
    x_full = np.arange(n_channels) * cfg.channel_spacing
    x_mask = (x_full >= cfg.space_range.min) & (x_full <= cfg.space_range.max)
    if not np.any(x_mask):
        logger.warning(f"空間範圍 {cfg.space_range.min}-{cfg.space_range.max}m 沒有符合的探針索引，改用全部通道")
        x_mask = np.ones_like(x_full, dtype=bool)

    sel_time_idx = np.where(t_mask)[0]
    sel_chan_idx = np.where(x_mask)[0]
    nddat = data_full[np.ix_(sel_time_idx, sel_chan_idx)]
    t = t_full[sel_time_idx]
    x = x_full[sel_chan_idx]

    logger.info(f"COMSOL 資料矩陣大小: {nddat.shape[0]} x {nddat.shape[1]}")
    logger.info(f"時間範圍: {t.min():.3f}s - {t.max():.3f}s ({len(t)} 點)")
    logger.info(f"探針索引範圍: {x.min():.2f}m - {x.max():.2f}m ({len(x)} 通道)")
    return nddat, x, t, dt


def process_data(streams: list, dt: float, min_length: int, cfg: Config) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    Ch = len(streams); N = min_length; dx = cfg.channel_spacing
    x_full = np.arange(Ch) * dx
    t_full = np.arange(N) * dt

    t_mask = (t_full >= cfg.time_range.min) & (t_full <= cfg.time_range.max)
    x_mask = (x_full >= cfg.space_range.min) & (x_full <= cfg.space_range.max)

    sel_time_idx = np.where(t_mask)[0]
    sel_chan_idx = np.where(x_mask)[0]

    if len(sel_time_idx) == 0:
        logger.warning(f"時間範圍 {cfg.time_range.min}-{cfg.time_range.max}s 沒有符合條件的時間點")
        adjusted_tmin = max(cfg.time_range.min, t_full.min())
        adjusted_tmax = min(cfg.time_range.max, t_full.max())
        if adjusted_tmin >= adjusted_tmax:
            adjusted_tmin = t_full.min(); adjusted_tmax = t_full.max()
        t_mask = (t_full >= adjusted_tmin) & (t_full <= adjusted_tmax)
        sel_time_idx = np.where(t_mask)[0]
        if len(sel_time_idx) == 0:
            raise ValueError("無法找到符合條件的時間點")

    if len(sel_chan_idx) == 0:
        logger.warning(f"空間範圍 {cfg.space_range.min}-{cfg.space_range.max}m 沒有符合條件的通道")
        adjusted_min = max(cfg.space_range.min, x_full.min())
        adjusted_max = min(cfg.space_range.max, x_full.max())
        if adjusted_min >= adjusted_max:
            adjusted_min = x_full.min(); adjusted_max = x_full.max()
        x_mask = (x_full >= adjusted_min) & (x_full <= adjusted_max)
        sel_chan_idx = np.where(x_mask)[0]
        if len(sel_chan_idx) == 0:
            raise ValueError("無法找到符合條件的通道")

    nddat = np.column_stack([tr.data[:min_length][sel_time_idx] for i, tr in enumerate(streams) if i in sel_chan_idx])
    x = x_full[x_mask]
    t = t_full[t_mask]

    logger.info(f"時間範圍處理結果: {t.min():.3f}s - {t.max():.3f}s ({len(t)} 點)")
    logger.info(f"空間範圍處理結果: {x.min():.1f}m - {x.max():.1f}m ({len(x)} 通道)")
    logger.info(f"資料矩陣大小: {nddat.shape[0]} x {nddat.shape[1]}")
    return nddat, x, t


# -------------------------------------------------------------------------
# Wiggle & helpers
# -------------------------------------------------------------------------
def plot_wiggle_trace(ax: plt.Axes, times: np.ndarray, data: np.ndarray, x_offset: float,
                      line_color: str = 'k', lw: float = 0.5,
                      fill: str = 'pos', fill_color: str = 'k', fill_alpha: float = 0.8) -> plt.Line2D:
    """畫水平 wiggle（x = x_offset + data, y = times）並做 variable-area 填色。"""
    ln = ax.plot(x_offset + data, times, color=line_color, lw=lw, zorder=3)[0]
    if fill in ('pos', 'neg', 'both'):
        mask = data > 0 if fill == 'pos' else (data < 0 if fill == 'neg' else np.ones_like(data, bool))
        ax.fill_betweenx(times, x_offset, x_offset + data, where=mask, interpolate=True,
                         color=fill_color, alpha=fill_alpha, linewidth=0, zorder=2,
                         antialiased=False, clip_on=True)
    return ln


def draw_wiggle_section(ax: plt.Axes, nddat: np.ndarray, x: np.ndarray, t: np.ndarray,
                        amp_factor: float = 0.5, norm_mode: str = "trace", lw: float = 0.8):
    nt, nx = nddat.shape

    if norm_mode == "robust":
        plot_data = nddat / (np.percentile(np.abs(nddat), 98) + 1e-9)
    elif norm_mode == "trace":
        plot_data = nddat / (np.max(np.abs(nddat), axis=0, keepdims=True) + 1e-9)
    else:
        plot_data = nddat.copy()
    plot_data = plot_data * amp_factor

    for i in range(nx):
        d = plot_data[:, i]
        ax.fill_betweenx(t, x[i], x[i] + d, where=d > 0, facecolor='k', linewidth=0)

    T_grid = np.tile(t[:, None], (1, nx))
    X_grid = plot_data + x[None, :]
    segments = np.stack((X_grid.T, T_grid.T), axis=2)
    lc = LineCollection(segments, colors='k', linewidths=lw)
    ax.add_collection(lc)

    channel_dx = (x.max() - x.min()) / max(nx - 1, 1) if nx > 1 else 1.0
    ax.set_xlim(x.min() - channel_dx, x.max() + channel_dx)
    ax.set_ylim(t.max(), t.min())


# -------------------------------------------------------------------------
# Interactive selection (two slopes)
# -------------------------------------------------------------------------
def interactive_select_group_two_slopes(nddat: np.ndarray, x: np.ndarray, t: np.ndarray, title_prefix: str = "FV Wiggle"):
    if nddat.size == 0:
        return nddat, None, None

    fig = plt.figure(figsize=(5, 8))
    ax = fig.add_subplot(111)

    norm_mode = ["trace"]; amp_factor = [0.5]

    def redraw():
        ax.clear()
        nt, nx = nddat.shape

        if norm_mode[0] == "amplify":
            plot_data = nddat / (np.percentile(np.abs(nddat), 98) + 1e-9)
            plot_data = plot_data * amp_factor[0]
            mode_text = f"放大{amp_factor[0]:.1f}倍"
        elif norm_mode[0] == "trace":
            plot_data = nddat / (np.max(np.abs(nddat), axis=0, keepdims=True) + 1e-9)
            plot_data = plot_data * amp_factor[0]
            mode_text = "PerTrace"
        elif norm_mode[0] == "none":
            plot_data = nddat * amp_factor[0]
            mode_text = "Raw"
        else:
            plot_data = nddat / (np.percentile(np.abs(nddat), 98) + 1e-9)
            plot_data = plot_data * amp_factor[0]
            mode_text = "Robust"

        for i in range(nx):
            d = plot_data[:, i]
            ax.fill_betweenx(t, x[i], x[i] + d, where=d > 0, facecolor='k', linewidth=0)

        T_grid = np.tile(t[:, None], (1, nx))
        X_grid = plot_data + x[None, :]
        segments = np.stack((X_grid.T, T_grid.T), axis=2)
        lc = LineCollection(segments, colors='k', linewidths=0.8)
        ax.add_collection(lc)

        channel_dx = (x.max() - x.min()) / max(nx - 1, 1) if nx > 1 else 1.0
        ax.set_xlim(x.min() - channel_dx, x.max() + channel_dx)
        ax.set_ylim(t.max(), t.min())

        title = (
            f"{title_prefix} - 左鍵兩點定義第一條線，接著兩點定義第二條線；右鍵 Reset；Enter 套用遮罩\n"
            f"(正規化: {mode_text}, 熱鍵: G/T/N/A, +/- 調放大)"
        )
        ax.set_title(title, fontsize=12)
        ax.set_xlabel("Fiber Position (m)")
        ax.set_ylabel("Time (s)")
        ax.grid(True, alpha=0.3)
        fig.canvas.draw_idle()

    redraw()

    clicks: list[tuple[float, float]] = []
    line_params: list[tuple[float, float]] = []
    line_art: list = []; shade_art: list = []; text_art: list = []
    result = {"applied": False, "masked": None, "line_params": None, "velocities": None,
              "norm_mode": None, "amp_factor": None}

    def reset():
        clicks.clear(); line_params.clear()
        for a in line_art + shade_art + text_art:
            try: a.remove()
            except Exception: pass
        line_art.clear(); shade_art.clear(); text_art.clear(); redraw()

    def draw_line_extend(p1, p2, color):
        x1, y1 = p1; x2, y2 = p2
        if y2 == y1:
            a = np.inf; b = np.nan; v_ = np.inf
            ln = ax.plot([x1, x2], [y1, y2], color=color, lw=1.2)[0]; line_art.append(ln)
            txt = ax.text(x2, y2, f"v=inf m/s", color=color, fontsize=9,
                          bbox=dict(facecolor='white', edgecolor=color, alpha=0.8, pad=1))
            text_art.append(txt); return a, b, v_
        a = (x2 - x1) / (y2 - y1); b = x1 - a * y1; v_ = a
        ymin, ymax = ax.get_ylim(); tmin, tmax = min(ymin, ymax), max(ymin, ymax)
        x_min, x_max = float(np.min(x)), float(np.max(x))
        if np.isfinite(a) and abs(a) > 1e-12:
            t1 = (x_min - b) / a; t2 = (x_max - b) / a
            t_lo, t_hi = (t1, t2) if t1 <= t2 else (t2, t1)
            seg_lo = max(tmin, t_lo); seg_hi = min(tmax, t_hi)
            if seg_hi <= seg_lo: return a, b, v_
            tt = np.linspace(seg_lo, seg_hi, 300)
        else:
            if not (x_min <= b <= x_max): return a, b, v_
            tt = np.linspace(tmin, tmax, 300)
        xx = a * tt + b
        ln = ax.plot(xx, tt, color=color, lw=1.2)[0]; line_art.append(ln)
        txt = ax.text(x2, y2, f"v={v_:.2f} m/s", color=color, fontsize=9,
                      bbox=dict(facecolor='white', edgecolor=color, alpha=0.8, pad=1))
        text_art.append(txt); fig.canvas.draw_idle(); return a, b, v_

    def shade_between(params1, params2):
        a1, b1 = params1; a2, b2 = params2
        if not (np.isfinite(a1) and np.isfinite(a2)): return
        ymin, ymax = ax.get_ylim(); tmin, tmax = min(ymin, ymax), max(ymin, ymax)
        x_min, x_max = float(np.min(x)), float(np.max(x))
        tt = np.linspace(tmin, tmax, 800)
        x1 = a1 * tt + b1; x2 = a2 * tt + b2
        both_left = (x1 < x_min) & (x2 < x_min); both_right = (x1 > x_max) & (x2 > x_max)
        valid = ~(both_left | both_right)
        if not np.any(valid): return
        ttv = tt[valid]; x1c = np.clip(x1[valid], x_min, x_max); x2c = np.clip(x2[valid], x_min, x_max)
        xl = np.minimum(x1c, x2c); xr = np.maximum(x1c, x2c)
        poly = ax.fill_betweenx(ttv, xl, xr, color='orange', alpha=0.12); shade_art.append(poly); fig.canvas.draw_idle()

    state = {"v1": None, "v2": None}

    def on_click(ev):
        if ev.inaxes != ax: return
        if ev.button == 3:
            reset(); print("🔄 Reset 選取，請重新點兩點定義第一條線。"); return
        clicks.append((ev.xdata, ev.ydata)); n = len(clicks)
        if n == 2:
            a, b, v_ = draw_line_extend(clicks[0], clicks[1], color='red')
            if np.isfinite(a): line_params.clear(); line_params.append((a, b)); state["v1"] = v_
            print(f"第一條線完成，v1={v_:.3f} m/s。請再點兩點定義第二條線。")
        elif n == 4:
            a, b, v_ = draw_line_extend(clicks[2], clicks[3], color='blue')
            if np.isfinite(a): line_params.append((a, b)); state["v2"] = v_
            if len(line_params) == 2:
                shade_between(line_params[0], line_params[1]); print(f"第二條線完成，v2={v_:.3f} m/s。按 Enter 套用遮罩。")

    def on_key(ev):
        if ev.key == 'g':
            norm_mode[0] = "global"; redraw(); print("🔄 切換到 Robust 正規化模式")
        elif ev.key == 't':
            norm_mode[0] = "trace"; redraw(); print("🔄 切換到 Per-Trace 正規化模式")
        elif ev.key == 'n':
            norm_mode[0] = "none"; redraw(); print("🔄 切換到 Raw 模式")
        elif ev.key == 'a':
            norm_mode[0] = "amplify"; redraw(); print(f"🔄 切換到放大模式")
        elif ev.key in ('+', '='):
            amp_factor[0] = min(amp_factor[0] * 1.5, 10.0); redraw(); print(f"🔊 振幅縮放: {amp_factor[0]:.2f}")
        elif ev.key == '-':
            amp_factor[0] = max(amp_factor[0] / 1.5, 0.1); redraw(); print(f"🔉 振幅縮放: {amp_factor[0]:.2f}")
        elif ev.key == 'enter':
            if len(line_params) != 2:
                print("⚠️ 尚未完成兩條線的選取，無法套用遮罩。"); return
            a1, b1 = line_params[0]; a2, b2 = line_params[1]
            if not (np.isfinite(a1) and np.isfinite(a2)):
                print("⚠️ 線條為垂直或無效，無法套用遮罩。"); return
            xl = np.minimum(a1 * t + b1, a2 * t + b2)[:, None]
            xr = np.maximum(a1 * t + b1, a2 * t + b2)[:, None]
            xgrid = x[None, :] + np.zeros_like(nddat)
            keep = (xgrid >= xl) & (xgrid <= xr)
            masked = nddat.copy(); masked[~keep] = 0.0
            masked[np.abs(masked) < 1e-12] = 0.0
            result.update(applied=True, masked=masked, line_params=(a1, b1, a2, b2), velocities=(state['v1'], state['v2']),
                          norm_mode=norm_mode[0], amp_factor=amp_factor[0])
            plt.close(fig)

    cid_click = fig.canvas.mpl_connect('button_press_event', on_click)
    cid_key = fig.canvas.mpl_connect('key_press_event', on_key)
    plt.tight_layout(); plt.show()
    try:
        fig.canvas.mpl_disconnect(cid_click); fig.canvas.mpl_disconnect(cid_key)
    except Exception:
        pass
    if result["applied"]:
        return result["masked"], result["line_params"], result["velocities"], {"norm_mode": result["norm_mode"], "amp_factor": result["amp_factor"]}
    return nddat, None, None, {"norm_mode": norm_mode[0], "amp_factor": amp_factor[0]}


# -------------------------------------------------------------------------
# FV transform & phase velocity
# -------------------------------------------------------------------------
def calculate_fv_transform(nddat: np.ndarray, x: np.ndarray, dt: float, cfg: Config, mode: str = None) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if mode is None:
        mode = cfg.fv_method

    vmin, vmax, dv = cfg.velocity_range.min, cfg.velocity_range.max, cfg.velocity_range.step
    fmin, fmax, df_cfg = cfg.freq_range.min, cfg.freq_range.max, cfg.freq_range.step

    nt = nddat.shape[0]
    Nf = int(2 ** np.ceil(np.log2(nt)))
    df = 1.0 / (Nf * dt)

    Nf1, Nf2 = int(np.floor(fmin / df)), int(np.ceil(fmax / df))
    f = np.arange(Nf1, Nf2) * df

    print(f"🔍 FV Transform 調試資訊:")
    print(f"   資料長度: {nt} 點 ({nt * dt:.4f} s)")
    print(f"   FFT 長度: Nf={Nf} (2的冪次)")
    print(f"   頻率解析度: df={df:.6f} Hz (由資料長度決定)")
    print(f"   頻率範圍: {f[0]:.3f} - {f[-1]:.3f} Hz ({len(f)} 點)")
    print(f"   時間採樣率: {1/dt:.1f} Hz, dt={dt:.6f} s")
    print(f"   註: cfg.freq_range.step={df_cfg} 僅供參考")
    v = np.arange(vmin, vmax, dv)

    U = fft(nddat, Nf, axis=0)
    U = U[Nf1:Nf2, :] / np.sqrt(nddat.shape[0])

    sign = 1.0 if getattr(cfg, 'wave_direction', 'left_to_right') == "left_to_right" else -1.0
    direction_text = "左→右" if sign == 1.0 else "右→左"
    logger.info(f"🌊 波傳方向設定：{direction_text}")

    if mode == "fv":
        w = np.kaiser(nddat.shape[1], cfg.kaiser_beta)
        UW = (U * w[None, :])

        xx, ff = np.meshgrid(x, f, indexing='xy')
        A = np.zeros((len(f), len(v)))
        for idx, vi in enumerate(tqdm(v, desc=f"計算f-v轉換 (Fourier/slant-stack，方向: {direction_text})")):
            phase = np.exp(1j * sign * 2 * np.pi * ff * xx / vi)
            V = UW * phase
            A[:, idx] = np.abs(np.sum(V, axis=1))
        return A, f, v

    elif mode == "phase":
        eps = 1e-12
        Rnorm = U / (np.abs(U) + eps)

        A = np.zeros((len(f), len(v)))
        for fi in tqdm(range(len(f)), desc=f"計算 Phase-Shift transform (方向: {direction_text})"):
            for vi_idx, vi in enumerate(v):
                phase = np.exp(1j * sign * 2 * np.pi * f[fi] * (x / vi))
                A[fi, vi_idx] = np.abs(np.sum(Rnorm[fi, :] * phase))
        return A, f, v

    else:
        raise ValueError(f"未知的 mode: {mode}, 請使用 'fv' 或 'phase'")


def estimate_phase_velocity(A: np.ndarray, f: np.ndarray, v: np.ndarray, manual_picks: Optional[list[tuple[float, float]]] = None) -> np.ndarray:
    if manual_picks is not None and len(manual_picks) > 0:
        manual_f = np.array([p[0] for p in manual_picks]); manual_v = np.array([p[1] for p in manual_picks])
        sort = np.argsort(manual_f)
        interp = interp1d(manual_f[sort], manual_v[sort], kind='linear', bounds_error=False, fill_value='extrapolate')
        return interp(f)

    Vphe = np.zeros(len(f)); prev_v = 0.0
    for i in range(len(f)):
        valid_range = (v.min(), v.max()) if i == 0 else (max(v.min(), prev_v * 0.7), min(v.max(), prev_v * 1.3))
        m = (v >= valid_range[0]) & (v <= valid_range[1])
        if np.any(m):
            Ai = np.argmax(A[i, m]); Vphe[i] = v[m][Ai]; prev_v = Vphe[i]
        else:
            Vphe[i] = prev_v
    return Vphe


# -------------------------------------------------------------------------
# SNR helpers
# -------------------------------------------------------------------------
def snr_db_to_01_logistic(snr_db: np.ndarray, mid_db: float = 6.0, width_db: float = 6.0, clip: tuple[float, float] | None = (0.05, 0.98)) -> np.ndarray:
    z = (snr_db - mid_db) / max(1e-6, width_db)
    w = 1.0 / (1.0 + np.exp(-z))
    if clip is not None:
        w = np.clip(w, clip[0], clip[1])
    return w


def _estimate_peak_window(row: np.ndarray, v: np.ndarray, vp: float, fallback_half_width: int, min_hw: int, max_hw: int):
    if np.isnan(vp):
        return None, None, fallback_half_width
    center = int(np.argmin(np.abs(v - vp)))
    peak_val = row[center]
    if not np.isfinite(peak_val) or peak_val <= 0:
        hw = fallback_half_width; lo = max(0, center - hw); hi = min(len(v), center + hw + 1)
        return center, np.arange(lo, hi), hw
    half = peak_val / 2.0
    i = center
    while i > 0 and row[i] > half: i -= 1
    left = i
    j = center
    while j < len(row) - 1 and row[j] > half: j += 1
    right = j
    if right <= left:
        hw = fallback_half_width
    else:
        fwhm_pts = max(1, right - left)
        hw = max(min_hw, min(max_hw, fwhm_pts // 2))
    lo = max(0, center - hw); hi = min(len(v), center + hw + 1)
    return center, np.arange(lo, hi), hw


def _find_other_peaks(row: np.ndarray, main_center: int, guard_half_width: int, prominence_frac: float) -> np.ndarray:
    if not np.any(np.isfinite(row)):
        return np.array([], dtype=int)
    max_val = np.nanmax(row)
    if not np.isfinite(max_val) or max_val <= 0:
        return np.array([], dtype=int)
    peaks, _ = find_peaks(row, height=max_val * prominence_frac)
    if peaks.size == 0: return np.array([], dtype=int)
    main_like = peaks[np.argmin(np.abs(peaks - main_center))] if peaks.size else None
    other_peaks = peaks[peaks != main_like] if main_like is not None else peaks
    banned: list[int] = []
    for p in other_peaks:
        lo = max(0, int(p - guard_half_width)); hi = min(len(row), int(p + guard_half_width) + 1)
        banned.extend(range(lo, hi))
    return np.unique(np.array(banned, dtype=int))


def _ratio_to_mode(signal_val: float, noise_val: float, mode: str) -> float:
    r = np.inf if noise_val <= 0 or not np.isfinite(noise_val) else signal_val / noise_val
    if mode == 'linear':
        return float(r)
    if mode == 'db':
        if not np.isfinite(r) or r <= 0: return 0.0
        return float(10.0 * np.log10(r))
    if mode == 'norm01':
        if not np.isfinite(r): return 1.0
        return float(1.0 / (1.0 + np.exp(-(r - 1.0))))
    return float(r)


def compute_snr_from_A(A: np.ndarray, v: np.ndarray, vphe: np.ndarray, cfg: Config, window: Optional[int] = None) -> np.ndarray:
    snrcfg = cfg.snr; mode = snrcfg.mode
    if window is None: window = snrcfg.window_size
    min_hw, max_hw = snrcfg.min_half_width, snrcfg.max_half_width
    prom, guard_k = snrcfg.other_peak_prominence, snrcfg.other_peak_guard
    robust_noise, default_val = snrcfg.robust_noise, snrcfg.default_value

    snr_values: list[float] = []
    for i, row in enumerate(A):
        vp = vphe[i] if i < len(vphe) else np.nan
        if np.isnan(vp):
            snr_values.append(_ratio_to_mode(default_val, 1.0, mode)); continue
        center, sig_idx, half_w = _estimate_peak_window(row, v, vp, window, min_hw, max_hw)
        if sig_idx is None or sig_idx.size == 0:
            snr_values.append(_ratio_to_mode(default_val, 1.0, mode)); continue
        other_banned = _find_other_peaks(row, main_center=center,
                                         guard_half_width=int(max(1, round(guard_k * half_w))),
                                         prominence_frac=prom)
        all_idx = np.arange(len(row))
        banned = np.unique(np.concatenate([sig_idx, other_banned])) if other_banned.size else sig_idx
        noise_idx = np.setdiff1d(all_idx, banned)
        if noise_idx.size == 0:
            snr_values.append(_ratio_to_mode(default_val, 1.0, mode)); continue
        signal_level = np.mean(row[sig_idx])
        noise_vals = row[noise_idx]
        noise_level = np.median(noise_vals) if robust_noise else np.mean(noise_vals)
        snr_values.append(_ratio_to_mode(signal_level, noise_level, mode))
    return np.array(snr_values)


# -------------------------------------------------------------------------
# SNR evaluation & plotting
# -------------------------------------------------------------------------
def _pick_thresholds_by_mode(snrcfg: SNRConfig) -> tuple[float, float, str]:
    if snrcfg.mode == 'db':
        th = snrcfg.db_thresholds
    elif snrcfg.mode == 'norm01':
        th = snrcfg.norm01_thresholds
    else:
        th = snrcfg.linear_thresholds
    return th.min, th.max, snrcfg.mode


def evaluate_snr_quality(snr_values: np.ndarray, cfg: Config) -> dict:
    if len(snr_values) == 0:
        return {'quality': 'unknown', 'message': '沒有 SNR 數據', 'recommendations': ['檢查數據品質']}
    min_th, max_th, mode = _pick_thresholds_by_mode(cfg.snr)
    mean_snr = float(np.mean(snr_values)); std_snr = float(np.std(snr_values))
    min_s = float(np.min(snr_values)); max_s = float(np.max(snr_values))
    high_quality_ratio = float(np.mean(snr_values > min_th))
    if mean_snr >= (max_th * 0.8 if mode != 'norm01' else (min_th + 0.8 * (max_th - min_th))):
        quality = 'excellent'; message = f'SNR 品質優良 (平均: {mean_snr:.2f} {mode})'; recs = ['數據品質很好，可以直接使用']
    elif mean_snr >= (min_th * 1.5 if mode != 'norm01' else (min_th + 0.5 * (max_th - min_th))):
        quality = 'good'; message = f'SNR 品質良好 (平均: {mean_snr:.2f} {mode})'; recs = ['數據品質可接受，建議檢查低 SNR 點位']
    elif mean_snr >= min_th:
        quality = 'fair'; message = f'SNR 品質一般 (平均: {mean_snr:.2f} {mode})'; recs = ['建議檢查數據品質', '調整時間/空間範圍', '檢查干擾源']
    else:
        quality = 'poor'; message = f'SNR 偏低 (平均: {mean_snr:.2f} {mode})'; recs = ['降低門檻或改參數', '檢查預處理', '考慮手動挑點']
    if high_quality_ratio < 0.1: recs.append(f'高品質點比例極低 ({high_quality_ratio:.1%})，建議降低門檻')
    elif high_quality_ratio < 0.5: recs.append(f'高品質點比例偏低 ({high_quality_ratio:.1%})')
    if std_snr > max(1e-9, mean_snr * 0.5): recs.append('SNR 變異性較大，建議檢查一致性')
    return {'quality': quality, 'message': message, 'mean_snr': mean_snr, 'std_snr': std_snr,
            'min_snr': min_s, 'max_snr': max_s, 'high_quality_ratio': high_quality_ratio, 'recommendations': recs}


def adjust_snr_thresholds(snr_values: np.ndarray, cfg: Config) -> Config:
    if len(snr_values) == 0: return cfg
    mean_snr = np.mean(snr_values); max_snr = np.max(snr_values)
    new_cfg = Config(**{**cfg.__dict__})
    min_th, max_th, mode = _pick_thresholds_by_mode(cfg.snr)
    if mean_snr < min_th:
        new_min = max(0.3, float(mean_snr * 0.8))
        new_max = float(max_snr * 1.2)
        if mode == 'db':
            new_cfg.snr.db_thresholds = SNRThresholds(new_min, new_max)
        elif mode == 'norm01':
            new_cfg.snr.norm01_thresholds = SNRThresholds(new_min, new_max)
        else:
            new_cfg.snr.linear_thresholds = SNRThresholds(new_min, new_max)
        logger.info(f"自動調整 SNR 閾值 ({mode}): min {min_th} -> {new_min:.2f}, max {max_th} -> {new_max:.2f}")
    return new_cfg


def filter_low_snr_points(freq: np.ndarray, vphe: np.ndarray, snr: np.ndarray, cfg: Config, min_snr_ratio: float = 0.5):
    if len(freq) == 0: return freq, vphe, snr
    min_th, max_th, mode = _pick_thresholds_by_mode(cfg.snr)
    mean_snr = np.mean(snr)
    snr_threshold = max(min_th, mean_snr * min_snr_ratio)
    mask = snr >= snr_threshold
    f2, v2, s2 = freq[mask], vphe[mask], snr[mask]
    removed = len(freq) - len(f2)
    if removed > 0:
        logger.info(f"SNR 過濾 ({mode}): 移除 {removed}/{len(freq)} 低品質點 (閾值 {snr_threshold:.2f})")
        if len(f2) == 0:
            logger.warning("過濾後無資料，改回原始資料")
            return freq, vphe, snr
    return f2, v2, s2


def plot_snr_distribution(freq: np.ndarray, snr: np.ndarray, save_path: Optional[str] = None):
    min_th, max_th, mode = _pick_thresholds_by_mode(CONFIG.snr)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 6))
    ax1.plot(freq, snr, 'bo-', markersize=4, linewidth=1)
    ax1.set_xlabel('頻率 (Hz)'); ax1.set_ylabel(f'SNR ({mode})'); ax1.set_title('SNR vs 頻率')
    ax1.grid(True, alpha=0.3); ax1.axhline(y=min_th, color='r', linestyle='--', alpha=0.7, label=f'min({min_th})')
    ax1.axhline(y=max_th, color='orange', linestyle='--', alpha=0.7, label=f'max({max_th})'); ax1.legend()
    ax2.hist(snr, bins=20, alpha=0.7, edgecolor='black')
    ax2.set_xlabel(f'SNR ({mode})'); ax2.set_ylabel('頻率'); ax2.set_title('SNR 分佈'); ax2.grid(True, alpha=0.3)
    mean_snr = np.mean(snr); std_snr = np.std(snr)
    ax2.axvline(x=mean_snr, color='red', linestyle='--', label=f'平均 ({mean_snr:.2f})')
    ax2.axvline(x=mean_snr + std_snr, color='orange', linestyle=':', label=f'+1σ ({mean_snr + std_snr:.2f})')
    ax2.axvline(x=mean_snr - std_snr, color='orange', linestyle=':', label=f'-1σ ({mean_snr - std_snr:.2f})'); ax2.legend()
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight'); logger.info(f"SNR 分佈圖已保存至: {save_path}")
    plt.show(); plt.close()


# -------------------------------------------------------------------------
# Plot results (single + interactive)
# -------------------------------------------------------------------------
def plot_true_wiggle(fv_data: dict, save_path: Optional[str] = None):
    nddat = fv_data['nddat']
    x = fv_data['x']
    t = fv_data['t']

    fig, ax = plt.subplots(figsize=(6, 8))
    for j in range(nddat.shape[1]):
        trace = nddat[:, j]
        x_offset = x[j]
        plot_wiggle_trace(ax, t, trace, x_offset,
                          line_color='black', lw=0.5,
                          fill='pos', fill_color='black', fill_alpha=0.8)

    ax.set_title("True Wiggle (nddat_for_v)", fontsize=14)
    ax.set_xlabel("Fiber Position (m)")
    ax.set_ylabel("Time (s)")
    ax.set_ylim(t.max(), t.min())
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches="tight")
        logger.info(f"True wiggle 已儲存：{save_path}")
    plt.show()


def plot_fv_result(fv_data: dict, left: float, right: float):
    fig = plt.figure(figsize=(12, 6)); gs = plt.GridSpec(1, 2, figure=fig)
    ax1 = fig.add_subplot(gs[0, 0]); ax2 = fig.add_subplot(gs[0, 1])

    # 左圖：wiggle
    nddat_plot = fv_data['nddat']
    t_plot = fv_data['t']
    x_plot = fv_data['x']
    draw_wiggle_section(ax1, nddat_plot, x_plot, t_plot, amp_factor=0.5, norm_mode="trace")

    method_name = "FV Transform" if fv_data.get('method', 'fv') == 'fv' else "Phase-Shift"
    ax1.set_title(f"{method_name} - Wiggle Plot (Space Range: {left}-{right}m)", fontsize=14)
    ax1.set_xlabel("Fiber Position (m)"); ax1.set_ylabel("Time (s)"); ax1.grid(True)

    # 右圖：f-v（用顯示內插）
    A = fv_data['A']; f = fv_data['f']; v = fv_data['v']
    if FV_DISPLAY_UPSAMPLE:
        A_disp, f_disp, v_disp = upsample_fv_for_display(
            A, f, v,
            f_factor=FV_UPSAMPLE_F_FACTOR,
            v_factor=FV_UPSAMPLE_V_FACTOR,
            method=FV_UPSAMPLE_METHOD
        )
    else:
        A_disp, f_disp, v_disp = A, f, v

    A_norm = (A_disp - A_disp.min()) / (A_disp.max() - A_disp.min() + 1e-12)
    im = ax2.imshow(
        A_norm.T,
        aspect='auto',
        extent=[f_disp.min(), f_disp.max(), v_disp.min(), v_disp.max()],
        cmap='jet', vmin=0, vmax=1, origin='lower'
    )
    ax2.plot(fv_data['f'], fv_data['Vphe'], 'r.', markersize=4)
    L_array = right - left
    v_limit = f_disp * L_array
    _mask = (v_limit >= v_disp.min()) & (v_limit <= v_disp.max())
    if _mask.any():
        ax2.plot(f_disp[_mask], v_limit[_mask], 'w--', linewidth=1.5, alpha=0.8, label=f'λ=L ({L_array:.0f}m)')
    ax2.set_title(f"{method_name} - f-v Plot (Space Range: {left}-{right}m)", fontsize=14)
    ax2.set_xlabel("Frequency (Hz)"); ax2.set_ylabel("Phase Velocity (m/s)")
    ax2.legend(loc='upper right')
    plt.colorbar(im, ax=ax2); plt.tight_layout()

    folder_name = os.path.basename(FV_PATH.rstrip('\\/'))
    plt.savefig(f'fv_result_{folder_name}_space_{left}_{right}m.png'); plt.close()


def plot_interactive_fv_results(all_results: list[dict], left_space_values: Sequence[float], right_space_values: Sequence[float]):
    current_idx = [0]
    selected_result = [None]
    manual_picks: list[tuple[float, float]] = []
    fig = plt.figure(figsize=(12, 6))
    ax2 = None
    axis_limits = {'xlim': None, 'ylim': None}
    amp_factor = [0.5]
    show_auto_pick = [True]

    def plot_single_result(fv_data: dict, left: float, right: float, picks: Optional[list[tuple[float, float]]] = None):
        nonlocal ax2
        if ax2 is not None:
            axis_limits['xlim'] = ax2.get_xlim()
            axis_limits['ylim'] = ax2.get_ylim()

        plt.clf()
        ax1 = plt.subplot(1, 2, 1)
        ax2 = plt.subplot(1, 2, 2)

        # 左：wiggle
        draw_wiggle_section(ax1, fv_data['nddat'], fv_data['x'], fv_data['t'],
                           amp_factor=amp_factor[0], norm_mode="trace")

        method_name = "FV" if fv_data.get('method', 'fv') == 'fv' else "Phase-Shift"
        ax1.set_title(f"{method_name} True Wiggle\n空間範圍: {left}-{right}m\n(↑↓ 放大倍率, ←→ 切換, Enter 確認, Esc 離開)",
                      fontsize=11)
        ax1.set_xlabel("Fiber Position (m)")
        ax1.set_ylabel("Time (s)")
        ax1.grid(True, alpha=0.3)

        # 右：f–v（用顯示內插）
        A = fv_data['A']; f = fv_data['f']; v = fv_data['v']
        if FV_DISPLAY_UPSAMPLE:
            A_disp, f_disp, v_disp = upsample_fv_for_display(
                A, f, v,
                f_factor=FV_UPSAMPLE_F_FACTOR,
                v_factor=FV_UPSAMPLE_V_FACTOR,
                method=FV_UPSAMPLE_METHOD
            )
        else:
            A_disp, f_disp, v_disp = A, f, v

        A_norm = (A_disp - A_disp.min()) / (A_disp.max() - A_disp.min() + 1e-12)

        im = ax2.imshow(
            A_norm.T,
            aspect='auto',
            extent=[f_disp.min(), f_disp.max(), v_disp.min(), v_disp.max()],
            cmap='jet', vmin=0, vmax=1, origin='lower'
        )
        plt.colorbar(im, ax=ax2)

        if show_auto_pick[0]:
            ax2.plot(fv_data['f'], fv_data['Vphe'], 'r.', markersize=3, label='Auto Pick')

        L_array = right - left
        v_limit = f_disp * L_array
        _mask = (v_limit >= v_disp.min()) & (v_limit <= v_disp.max())
        if _mask.any():
            ax2.plot(f_disp[_mask], v_limit[_mask], 'w--', linewidth=1.5, alpha=0.8, label=f'λ=L ({L_array:.0f}m)')

        if picks and len(picks) > 0:
            pick_f = [p[0] for p in picks]
            pick_v = [p[1] for p in picks]
            ax2.plot(pick_f, pick_v, 'w.', markersize=8, label='Manual Pick')
            if len(picks) > 1:
                sorted_picks = sorted(picks, key=lambda x: x[0])
                try:
                    new_vphe = estimate_phase_velocity(fv_data['A'], fv_data['f'], fv_data['v'], sorted_picks)
                    ax2.plot(fv_data['f'], new_vphe, 'w-', linewidth=1.0, alpha=0.7)
                except Exception as e:
                    logger.error(f"手動點插值錯誤：{str(e)}")

        auto_text = "ON" if show_auto_pick[0] else "OFF"
        ax2.set_title(f"{method_name} 頻率–速度圖\n空間範圍: {left}-{right}m\n({current_idx[0]+1}/{len(left_space_values)})  Auto:{auto_text} (R切換)",
                      fontsize=11)
        ax2.set_xlabel("Frequency (Hz)")
        ax2.set_ylabel("Phase Velocity (m/s)")
        ax2.grid(True, alpha=0.3)
        ax2.legend(loc='upper right')

        if axis_limits['xlim'] is not None:
            ax2.set_xlim(axis_limits['xlim'])
            ax2.set_ylim(axis_limits['ylim'])
        else:
            axis_limits['xlim'] = ax2.get_xlim()
            axis_limits['ylim'] = ax2.get_ylim()

        plt.tight_layout()
        plt.draw()

    def on_click(event):
        if event.inaxes and event.inaxes.get_ylabel() == 'Phase Velocity (m/s)':
            if event.button == 1:
                manual_picks.append((event.xdata, event.ydata))
                logger.info(f"➕ 新增點: f={event.xdata:.2f}Hz, v={event.ydata:.2f}m/s")
            elif event.button == 3 and manual_picks:
                removed = manual_picks.pop()
                logger.info(f"❌ 刪除點: f={removed[0]:.2f}Hz, v={removed[1]:.2f}m/s")
            plot_single_result(all_results[current_idx[0]],
                               left_space_values[current_idx[0]],
                               right_space_values[current_idx[0]],
                               manual_picks)

    def on_key(event):
        if event.key == 'right' and current_idx[0] < len(left_space_values) - 1:
            current_idx[0] += 1
            plot_single_result(all_results[current_idx[0]],
                               left_space_values[current_idx[0]],
                               right_space_values[current_idx[0]],
                               manual_picks)
        elif event.key == 'left' and current_idx[0] > 0:
            current_idx[0] -= 1
            plot_single_result(all_results[current_idx[0]],
                               left_space_values[current_idx[0]],
                               right_space_values[current_idx[0]],
                               manual_picks)
        elif event.key == 'up':
            amp_factor[0] *= 1.5
            plot_single_result(all_results[current_idx[0]],
                               left_space_values[current_idx[0]],
                               right_space_values[current_idx[0]],
                               manual_picks)
        elif event.key == 'down':
            amp_factor[0] /= 1.5
            plot_single_result(all_results[current_idx[0]],
                               left_space_values[current_idx[0]],
                               right_space_values[current_idx[0]],
                               manual_picks)
        elif event.key == 'r':
            show_auto_pick[0] = not show_auto_pick[0]
            logger.info(f"Auto Pick 顯示切換: {'ON' if show_auto_pick[0] else 'OFF'}")
            plot_single_result(all_results[current_idx[0]],
                               left_space_values[current_idx[0]],
                               right_space_values[current_idx[0]],
                               manual_picks)
        elif event.key == 'c':
            manual_picks.clear()
            logger.info("🧹 清除所有手動選擇點")
            plot_single_result(all_results[current_idx[0]],
                               left_space_values[current_idx[0]],
                               right_space_values[current_idx[0]],
                               manual_picks)
        elif event.key == 'enter':
            current = all_results[current_idx[0]].copy()
            if manual_picks:
                sorted_picks = sorted(manual_picks, key=lambda x: x[0])
                current['manual_picks'] = sorted_picks
                logger.info(f"✅ 使用 {len(sorted_picks)} 個手動點")

            # 保存當前的 wiggle 和 FV 圖
            try:
                left_val = left_space_values[current_idx[0]]
                right_val = right_space_values[current_idx[0]]

                if not os.path.exists(SAVE_DIR):
                    os.makedirs(SAVE_DIR, exist_ok=True)

                folder_name = os.path.basename(FV_PATH.rstrip('\\/'))
                wiggle_filename = os.path.join(SAVE_DIR, f"wiggle_{folder_name}_space_{left_val}_{right_val}m.png")
                fv_filename = os.path.join(SAVE_DIR, f"fv_result_{folder_name}_space_{left_val}_{right_val}m.png")

                logger.info(f"🖼️ 開始保存圖片...")
                logger.info(f"   空間範圍: {left_val}-{right_val}m")
                logger.info(f"   保存目錄: {SAVE_DIR}")
                logger.info(f"   Wiggle 檔案: {wiggle_filename}")
                logger.info(f"   FV 檔案: {fv_filename}")

                # 保存 wiggle 圖
                fig_wiggle = plt.figure(figsize=(8, 10))
                ax_wiggle = fig_wiggle.add_subplot(111)
                for j in range(current['nddat'].shape[1]):
                    trace = current['nddat'][:, j] * amp_factor[0]
                    x_offset = current['x'][j]
                    plot_wiggle_trace(ax_wiggle, current['t'], trace, x_offset,
                                      line_color='black', lw=0.4,
                                      fill='pos', fill_color='black', fill_alpha=0.8)

                method_name = "FV" if current.get('method', 'fv') == 'fv' else "Phase-Shift"
                ax_wiggle.set_title(f"{method_name} Wiggle Plot\n空間範圍: {left_val}-{right_val}m", fontsize=14)
                ax_wiggle.set_xlabel("Fiber Position (m)")
                ax_wiggle.set_ylabel("Time (s)")
                ax_wiggle.set_ylim(current['t'].max(), current['t'].min())
                ax_wiggle.grid(True, alpha=0.3)
                fig_wiggle.tight_layout()
                fig_wiggle.savefig(wiggle_filename, dpi=300, bbox_inches='tight')
                plt.close(fig_wiggle)
                logger.info(f"📊 Wiggle 圖已保存：{wiggle_filename}")

                # 保存 FV 圖（用顯示內插）
                fig_fv = plt.figure(figsize=(10, 6))
                ax_fv = fig_fv.add_subplot(111)

                A = current['A']; f = current['f']; v = current['v']
                if FV_DISPLAY_UPSAMPLE:
                    A_disp, f_disp, v_disp = upsample_fv_for_display(
                        A, f, v,
                        f_factor=FV_UPSAMPLE_F_FACTOR,
                        v_factor=FV_UPSAMPLE_V_FACTOR,
                        method=FV_UPSAMPLE_METHOD
                    )
                else:
                    A_disp, f_disp, v_disp = A, f, v

                logger.info(f"🔍 FV 圖調試資訊:")
                logger.info(f"   速度範圍: {v.min():.1f} - {v.max():.1f} m/s")
                logger.info(f"   頻率範圍: {f.min():.1f} - {f.max():.1f} Hz")
                logger.info(f"   A 矩陣大小: {A.shape}")
                if FV_DISPLAY_UPSAMPLE:
                    logger.info(f"   顯示內插後大小: {A_disp.shape} (f x v)")

                A_norm = (A_disp - A_disp.min()) / (A_disp.max() - A_disp.min() + 1e-12)
                im = ax_fv.imshow(
                    A_norm.T,
                    aspect='auto',
                    extent=[f_disp.min(), f_disp.max(), v_disp.min(), v_disp.max()],
                    cmap='jet', vmin=0, vmax=1, origin='lower'
                )
                fig_fv.colorbar(im, ax=ax_fv)

                if show_auto_pick[0]:
                    ax_fv.plot(current['f'], current['Vphe'], 'r.', markersize=3, label='Auto Pick')

                L_array = right_val - left_val
                v_limit = f_disp * L_array
                _mask = (v_limit >= v_disp.min()) & (v_limit <= v_disp.max())
                if _mask.any():
                    ax_fv.plot(f_disp[_mask], v_limit[_mask], 'w--', linewidth=1.5, alpha=0.8, label=f'λ=L ({L_array:.0f}m)')

                if manual_picks and len(manual_picks) > 0:
                    pick_f = [p[0] for p in manual_picks]
                    pick_v = [p[1] for p in manual_picks]
                    ax_fv.plot(pick_f, pick_v, 'w.', markersize=8, label='Manual Pick')
                    if len(manual_picks) > 1:
                        try:
                            new_vphe = estimate_phase_velocity(current['A'], current['f'], current['v'], sorted_picks)
                            ax_fv.plot(current['f'], new_vphe, 'w-', linewidth=1.0, alpha=0.7)
                        except Exception as e:
                            logger.error(f"手動點插值錯誤：{str(e)}")

                ax_fv.set_title(f"{method_name} 頻率–速度圖\n空間範圍: {left_val}-{right_val}m", fontsize=14)
                ax_fv.set_xlabel("Frequency (Hz)")
                ax_fv.set_ylabel("Phase Velocity (m/s)")
                ax_fv.grid(True, alpha=0.3)
                ax_fv.legend(loc='upper right')

                ax_fv.set_xlim(f_disp.min(), f_disp.max())
                ax_fv.set_ylim(v_disp.min(), v_disp.max())
                fig_fv.tight_layout()
                fig_fv.savefig(fv_filename, dpi=300, bbox_inches='tight')
                plt.close(fig_fv)
                logger.info(f"📊 FV 圖已保存：{fv_filename}")

            except Exception as e:
                logger.error(f"保存圖片時發生錯誤：{e}")
                import traceback
                logger.error(f"詳細錯誤資訊：{traceback.format_exc()}")

            selected_result[0] = current
            plt.close()
        elif event.key == 'escape':
            plt.close()

    fig.canvas.mpl_connect('button_press_event', on_click)
    fig.canvas.mpl_connect('key_press_event', on_key)
    plot_single_result(all_results[0], left_space_values[0], right_space_values[0])
    plt.show()
    return selected_result[0]


# -------------------------------------------------------------------------
# Save helpers
# -------------------------------------------------------------------------
def get_raw_x_value(folder_path: str) -> str:
    parts = folder_path.split('\\')
    for p in parts:
        if p.startswith('s') and len(p) > 1: return p
    for p in parts:
        if p.startswith('SAC_'):
            sac_part = p[4:]; return sac_part if sac_part else "SAC_unknown"
    return "unknown"


def save_dispersion_curve_dc(save_path: str, freq: np.ndarray, vphe: np.ndarray, x_location, space_range, cfg: Config, snr: Optional[np.ndarray] = None):
    if snr is None: snr = np.full_like(freq, cfg.snr.default_value)
    num_points = len(freq)
    if isinstance(space_range, str):
        try:
            left, right = map(float, space_range.split('-')); space_range_value = right - left
        except Exception:
            space_range_value = 50.0
    else:
        space_range_value = float(space_range)
    with open(save_path, 'w') as f:
        f.write(f">>Start    {num_points}\n")
        for f_val, v_val, s_val in zip(freq, vphe, snr):
            f.write(f"DATA     {f_val:8.3f}    {v_val:8.3f}      {s_val:6.3f}\n")
        f.write(">>End\n")
        if isinstance(x_location, str):
            try:
                coord_value = float(x_location[1:]) * 10 if x_location.startswith('s') else 115.5
            except Exception:
                coord_value = 115.5
            f.write(f"X-Coord:    {coord_value:8.3f}\n")
            f.write("   Distance Unit: meter\n")
            f.write(f"   Record No.      = {int(coord_value)}\n")
        else:
            f.write(f"X-Coord:    {x_location:8.3f}\n")
            f.write("   Distance Unit: meter\n")
            f.write(f"   Record No.      = {int(x_location)}\n")
        f.write("Data Type = Dispersion\n\n")
        f.write("Suggested optimum nearest spread offset parameter, which affects dispersion-curve\n")
        f.write(" continuity and resolution at high frequencies. It is assumed that the highest\n")
        f.write(" and lowest phase velocities are respectively at minimum and maximum frequencies.\n")
        f.write(f"X1 =   {space_range_value/4-300:8.3f} \n\n")
        f.write("PHASE-VELOCITY DATA (Frequency, Phase Velocity, Signal-to-Noise Ratio)\n")
        f.write(f">>Start    {num_points}\n")
        for f_val, v_val, s_val in zip(freq, vphe, snr):
            f.write(f"DATA     {f_val:8.3f}    {v_val:8.3f}      {s_val:6.3f}\n")
        f.write(">>End\n")
        f.write("SurfSeis v. 6.0 (Serial # = 961)\n")


# -------------------------------------------------------------------------
# End-to-end processing for one folder & range
# -------------------------------------------------------------------------
def process_folder_with_space_range(folder_path: str, left_space: float, right_space: float) -> dict:
    current_config = CONFIG
    current_config.space_range = Range(left_space, right_space)

    if os.path.isdir(folder_path):
        logger.info("📁 偵測到 SAC 目錄，使用 SAC 輸入流程")
        streams, dt, min_length = load_sac_data(folder_path)
        nddat, x, t = process_data(streams, dt, min_length, current_config)
    elif os.path.isfile(folder_path):
        logger.info("🧾 偵測到單一檔案，嘗試使用 COMSOL 探針讀取流程")
        nddat, x, t, dt = load_comsol_probe_data(folder_path, current_config)
    else:
        raise FileNotFoundError(f"無法找到指定路徑：{folder_path}")

    fs = 1.0 / dt

    pp = current_config.preproc
    if pp.enable_bandpass:
        try:
            nddat = apply_bandpass_filter(nddat, fs, pp.bandpass_fmin, pp.bandpass_fmax, pp.bandpass_order)
        except Exception as e:
            logger.error(f"Bandpass 濾波失敗，將使用原始資料：{e}")

    nddat_for_snr = nddat.copy()
    nddat_for_display = nddat.copy()
    try:
        nddat_for_display = _taper_edges(nddat_for_display, pp.taper_frac)
        if pp.spec_whiten:
            nddat_for_display = spectral_whiten(nddat_for_display, fs, fmin=pp.spec_fmin, fmax=pp.spec_fmax, smooth_bw=pp.spec_smooth_bw)
        logger.info("已對顯示資料進行頻率域白化（遮罩前）")
    except Exception as e:
        logger.error(f"白化過程出錯，將使用原始資料：{e}"); nddat_for_display = nddat.copy()

    try:
        method_name = "FV" if current_config.fv_method == "fv" else "Phase-Shift"
        title_prefix = f"{method_name} Wiggle ({left_space}-{right_space}m)"
        masked_nddat, line_params, velocities, display_style = interactive_select_group_two_slopes(
            nddat_for_display, x, t, title_prefix=title_prefix
        )
        if line_params is not None:
            logger.info(f"已使用兩條線圈選，線參數: {line_params}，速度: {velocities}")
            nddat_for_snr = masked_nddat.copy()
            nddat_for_display = masked_nddat.copy()
            selected_line_params = line_params
            selected_display_style = display_style
        else:
            logger.info("未套用兩線遮罩，使用白化後的 nddat 繼續計算 FV。")
            selected_line_params = None
            selected_display_style = display_style
    except Exception as e:
        logger.warning(f"互動圈選失敗，使用白化後的 nddat：{e}")
        selected_line_params = None
        selected_display_style = {"norm_mode": "global", "amp_factor": 20.0}

    logger.info("🔧 開始對擷取後的資料進行時間窗補零...")
    nddat_for_snr_padded, t_padded = apply_zeropadding(nddat_for_snr, t, dt, current_config.target_duration)
    t = t_padded
    nddat_for_v = nddat_for_snr_padded.copy()

    if pp.one_bit:
        try:
            nddat_for_v = one_bit_normalize(nddat_for_v); logger.info("已對計算用資料套用 1-bit（遮罩之後）")
        except Exception as e:
            logger.warning(f"1-bit 套用失敗，改用未 1-bit 的資料：{e}")

    A_v, f, v = calculate_fv_transform(nddat_for_v, x, dt, current_config)
    Vphe = estimate_phase_velocity(A_v, f, v)

    snr = compute_snr_from_A(A_v, v, Vphe, current_config)
    file_identifier = get_raw_x_value(folder_path)

    return {
        'nddat': nddat_for_v,
        'x': x,
        't': t,
        'A': A_v,
        'f': f,
        'v': v,
        'Vphe': Vphe,
        'snr': snr,
        'left': left_space,
        'right': right_space,
        'file_identifier': file_identifier,
        'line_params': selected_line_params,
        'method': current_config.fv_method,
        'display_style': selected_display_style,
    }


# -------------------------------------------------------------------------
# plot_interactive_and_save (unchanged logic)
# -------------------------------------------------------------------------
def plot_interactive_and_save(all_results: list[dict], left_values: list[float], right_values: list[float]):
    selected_result = plot_interactive_fv_results(all_results, left_values, right_values)
    if selected_result is None: return
    current_x = get_raw_x_value(FV_PATH)

    folder_name = os.path.basename(FV_PATH.rstrip('\\/'))
    file_identifier = folder_name if folder_name else 'unknown'
    base_name = f"dispersion_{file_identifier}"
    if not os.path.exists(SAVE_DIR): os.makedirs(SAVE_DIR, exist_ok=True)
    npz_path = os.path.join(SAVE_DIR, f"{base_name}.npz"); dc_path = os.path.join(SAVE_DIR, f"{base_name}.DC")

    current_idx = 0
    selected_space = f"{left_values[current_idx]}-{right_values[current_idx]}"

    metadata = {
        'freq': selected_result['f'],
        'vphe': selected_result['Vphe'],
        'x_location': current_x,
        'space_range': selected_space,
        'time_range': CONFIG.time_range.__dict__,
        'velocity_range': CONFIG.velocity_range.__dict__,
        'freq_range': CONFIG.freq_range.__dict__,
        'channel_spacing': CONFIG.channel_spacing,
        'source_path': FV_PATH,
        'processing_date': np.datetime64('now'),
        'fv_amplitude': selected_result['A'],
        'raw_x_range': [float(np.min(selected_result['x'])), float(np.max(selected_result['x']))],
        'manual_picks': selected_result.get('manual_picks', None),
        'file_identifier': file_identifier,
    }
    np.savez(npz_path, **metadata); logger.info(f"已將頻散曲線及相關資訊保存至：{npz_path}")

    if 'manual_picks' in selected_result and selected_result['manual_picks'] is not None:
        sorted_picks = selected_result['manual_picks']
        pick_f = np.array([p[0] for p in sorted_picks], dtype=float)
        pick_v = np.array([p[1] for p in sorted_picks], dtype=float)
        order = np.argsort(pick_f)
        pick_f = pick_f[order]
        pick_v = pick_v[order]
        uniq_idx = np.unique(pick_f, return_index=True)[1]
        pick_f = pick_f[uniq_idx]
        pick_v = pick_v[uniq_idx]
        fmin_valid = max(np.min(selected_result['f']), np.min(pick_f))
        fmax_valid = min(np.max(selected_result['f']), np.max(pick_f))
        if fmax_valid - fmin_valid < 1.0:
            logger.warning("手動點頻率跨度過小，無法建立 1 Hz 曲線，改用原手動點。")
            freq = pick_f; vphe = pick_v
        else:
            freq = np.arange(np.ceil(fmin_valid), np.floor(fmax_valid) + 1.0, 1.0, dtype=float)
            try:
                interp = interp1d(pick_f, pick_v, kind='linear', bounds_error=False, fill_value='extrapolate')
                vphe = interp(freq)
            except Exception as e:
                logger.error(f"手動線插值失敗，改用原手動點：{e}")
                freq = pick_f; vphe = pick_v
        logger.info(f"使用手動挑選生成 1 Hz 曲線：{len(freq)} 點")
        dense_picks = list(zip(freq.tolist(), vphe.tolist()))
        snr_db_picks = snr_db_for_picks(selected_result['A'], selected_result['f'], selected_result['v'], dense_picks, CONFIG)
        if CONFIG.snr.show_distribution:
            plot_snr_distribution(freq, snr_db_picks, os.path.join(SAVE_DIR, f"snr_distribution_{file_identifier}.png"))
        snr01 = snr_db_to_01_logistic(snr_db_picks, mid_db=6.0, width_db=6.0)
    else:
        freq = selected_result['f']; vphe = selected_result['Vphe']; snr_db = selected_result['snr']
        logger.info("使用自動抓取的點保存DC檔案")
        snr_eval = evaluate_snr_quality(snr_db, CONFIG); logger.info(f"SNR 品質評估: {snr_eval['message']}")
        if snr_eval['recommendations']:
            for rec in snr_eval['recommendations']: logger.info(f"  - {rec}")
        current_cfg = adjust_snr_thresholds(snr_db, CONFIG) if CONFIG.snr.auto_adjust_thresholds else CONFIG
        if current_cfg.snr.enable_filtering:
            freq, vphe, snr_db = filter_low_snr_points(freq, vphe, snr_db, current_cfg, current_cfg.snr.min_snr_ratio)
        if current_cfg.snr.show_distribution:
            plot_snr_distribution(freq, snr_db, os.path.join(SAVE_DIR, f"snr_distribution_{file_identifier}.png"))
        snr01 = snr_db_to_01_logistic(snr_db, mid_db=6.0, width_db=6.0)

    save_dispersion_curve_dc(dc_path, freq, vphe, current_x, selected_space, CONFIG, snr01)
    logger.info(f"已將頻散曲線保存為DC格式：{dc_path}")
    np.savez("selected_dispersion.npz", freq=freq, vphe=vphe, snr=snr01)


def snr_db_for_picks(A: np.ndarray, f: np.ndarray, v: np.ndarray, picks: list[tuple[float, float]], cfg: Config) -> np.ndarray:
    snrcfg = cfg.snr
    window = snrcfg.window_size; min_hw = snrcfg.min_half_width; max_hw = snrcfg.max_half_width
    prom = snrcfg.other_peak_prominence; guard_k = snrcfg.other_peak_guard; default_val = snrcfg.default_value
    out_db: list[float] = []
    for pf, pv in picks:
        i = int(np.argmin(np.abs(f - pf))); row = A[i]
        center_idx, sig_idx, half_w = _estimate_peak_window(row, v, pv, window, min_hw, max_hw)
        if sig_idx is None or sig_idx.size == 0:
            out_db.append(10 * np.log10(default_val)); continue
        other_banned = _find_other_peaks(row, main_center=center_idx, guard_half_width=int(max(1, round(guard_k * half_w))), prominence_frac=prom)
        all_idx = np.arange(len(row))
        banned = np.unique(np.concatenate([sig_idx, other_banned])) if other_banned.size else sig_idx
        noise_idx = np.setdiff1d(all_idx, banned)
        if noise_idx.size == 0:
            out_db.append(10 * np.log10(default_val)); continue
        signal_level = np.mean(row[sig_idx]); noise_level = np.median(row[noise_idx])
        ratio = np.inf if noise_level <= 0 else signal_level / noise_level
        out_db.append(0.0 if (not np.isfinite(ratio) or ratio <= 0) else 10 * np.log10(ratio))
    return np.array(out_db)


# -------------------------------------------------------------------------
# Entrypoint
# -------------------------------------------------------------------------
def main():
    all_results: list[dict] = []
    if not os.path.exists(SAVE_DIR):
        os.makedirs(SAVE_DIR, exist_ok=True)
        logger.info(f"創建目錄：{SAVE_DIR}")
    current_x = get_raw_x_value(FV_PATH)
    logger.info(f"當前處理位置：{current_x}m")
    for left, right in SPACE_RANGES:
        logger.info(f"處理 FV 轉換數據 (Space Range: {left}-{right}m)...")
        fv_data = process_folder_with_space_range(FV_PATH, left, right)
        all_results.append(fv_data)

    logger.info("顯示互動式 FV 轉換圖...")
    left_values = [r[0] for r in SPACE_RANGES]; right_values = [r[1] for r in SPACE_RANGES]
    plot_interactive_and_save(all_results, left_values, right_values)


if __name__ == "__main__":
    main()