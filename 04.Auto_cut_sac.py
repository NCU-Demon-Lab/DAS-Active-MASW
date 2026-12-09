# =============================================================================
# Author: L.K
# 未經 L.K 授權，禁止複製、修改或散布本程式。
# =============================================================================

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import List, Tuple, Dict

import numpy as np
from obspy import read, Trace, Stream
from obspy.signal.trigger import classic_sta_lta, trigger_onset
from concurrent.futures import ProcessPoolExecutor
from tqdm import tqdm
import matplotlib.pyplot as plt

# ====================== 使用者設定區 ======================

# 原始 SAC 檔所在資料夾
INPUT_DIR = r"C:\Users\drago\Desktop\Activve\NYCU_1\S1\S01\onyxAcquisition_2025-05-15_06.53.39_UTC_000007"

# 輸出資料夾
OUTPUT_BASE = r"C:\Users\drago\Desktop\Activve\NYCU_1\shot1\shot01"

# 要切割的通道範圍
CH_START = 20
CH_END = 60

# 🔍 用來「偵測敲擊」的多個通道（建議選中間幾條比較乾淨的）
DETECT_CHANNELS = [30, 40, 50]  # 想用幾條就填幾條

# 至少有多少個通道都偵測到，才認定是一槌
MIN_CHANNEL_CONFIRM = 2

# 把多通道的偵測時間 cluster 在一起的容許誤差（秒）
MERGE_TOL = 0.25

# 每一槌切多長（秒）
WIN_LEN = 1.8
# 時間窗相對偵測時間點的前後長度（秒）：前長後短
PRE_PAD = 0.35
POST_PAD = WIN_LEN - PRE_PAD

# 額外輸出設定
SAVE_SEGY = True  # True: 在每個切割視窗資料夾再輸出一個 SEG-Y

# STA/LTA 參數
FREQMIN = 5.0
FREQMAX = 50.0
STA_WIN = 0.03       # 秒
LTA_WIN = 0.7        # 秒
TRIG_ON = 12
TRIG_OFF = 1.0

# 偵測時間範圍（不限制就設 None）
T_MIN = None    
T_MAX = None

# 手動切窗（相對於每條 SAC 開頭秒數）
# 設為 [] 或 None 則使用 STA/LTA 自動偵測
MANUAL_WINDOWS = [
    (2.74, 3.14),
]

# 是否在切窗前開啟互動預覽（手動切窗時通常可關閉）
ENABLE_PREVIEW = False

# 平行切割用 CPU 數
MAX_WORKERS = max(1, os.cpu_count() - 2)

# Matplotlib 中文設定
plt.rcParams["font.sans-serif"] = ["Microsoft JhengHei", "SimHei", "Arial Unicode MS", "sans-serif"]
plt.rcParams["axes.unicode_minus"] = False

# =======================================================

@dataclass
class ChannelHitResult:
    ch: int
    hit_times: np.ndarray  # onset 時間（秒）


def find_channel_file(input_dir: str, ch_num: int) -> str:
    for f in os.listdir(input_dir):
        if not f.endswith(".sac"):
            continue
        name_no_ext = os.path.splitext(f)[0]
        ch_part = name_no_ext.split("_")[0]
        if not ch_part.startswith("CH"):
            continue
        try:
            num = int(ch_part.replace("CH", ""))
        except ValueError:
            continue
        if num == ch_num:
            return os.path.join(input_dir, f)
    raise FileNotFoundError(f"找不到 CH{ch_num} 的 SAC 檔案")


def detect_hits_one_channel(ch: int) -> ChannelHitResult:
    """
    對單一通道做 STA/LTA，回傳 onset 時間（秒）。
    不畫圖，純偵測用。
    """
    file_path = find_channel_file(INPUT_DIR, ch)
    st = read(file_path)
    tr = st[0]

    tr.detrend("linear")
    tr.detrend("demean")
    sr = tr.stats.sampling_rate
    npts = tr.stats.npts
    duration = npts / sr
    time = np.arange(npts) / sr

    # bandpass
    nyq = 0.5 * sr
    freqmax_eff = min(FREQMAX, nyq * 0.99)
    if freqmax_eff > FREQMIN:
        tr.filter("bandpass", freqmin=FREQMIN, freqmax=freqmax_eff,
                  corners=4, zerophase=True)

    data = tr.data.astype(float)

    # 限制偵測範圍
    if T_MIN is not None or T_MAX is not None:
        t_min_use = 0.0 if T_MIN is None else max(0.0, T_MIN)
        t_max_use = duration if T_MAX is None else min(duration, T_MAX)
        mask = (time >= t_min_use) & (time <= t_max_use)
        data_use = data[mask]
        offset_sample = np.argmax(mask)
    else:
        data_use = data
        offset_sample = 0

    nsta = int(STA_WIN * sr)
    nlta = int(LTA_WIN * sr)
    if nlta <= nsta:
        raise ValueError("LTA_WIN 必須大於 STA_WIN")

    cft = classic_sta_lta(data_use, nsta, nlta)
    on_off = trigger_onset(cft, TRIG_ON, TRIG_OFF)

    hits = []
    for onset, _ in on_off:
        onset_full = onset + offset_sample
        t_on = onset_full / sr
        hits.append(t_on)

    hits = np.array(hits, dtype=float)
    print(f"CH{ch} 偵測到 {len(hits)} 個候選敲擊")
    return ChannelHitResult(ch=ch, hit_times=hits)


def merge_hits_multi_channel(results: List[ChannelHitResult]) -> List[float]:
    """
    把多個通道的 hit_times 合併：
    - 時間差在 MERGE_TOL 以內視為同一群
    - 一群中若有至少 MIN_CHANNEL_CONFIRM 個「不同通道」出現，就保留
    - 一群的代表時間 = 該群所有時間的中位數
    """
    all_entries = []  # (time, ch)
    for r in results:
        for t in r.hit_times:
            all_entries.append((float(t), r.ch))

    if not all_entries:
        return []

    all_entries.sort(key=lambda x: x[0])

    clusters: List[List[Tuple[float, int]]] = []
    current_cluster = [all_entries[0]]

    for t, ch in all_entries[1:]:
        last_t = current_cluster[-1][0]
        if t - last_t <= MERGE_TOL:
            current_cluster.append((t, ch))
        else:
            clusters.append(current_cluster)
            current_cluster = [(t, ch)]
    clusters.append(current_cluster)

    final_times: List[float] = []
    for cluster in clusters:
        ch_set = {ch for _, ch in cluster}
        if len(ch_set) >= MIN_CHANNEL_CONFIRM:
            times = [t for t, _ in cluster]
            final_times.append(float(np.median(times)))

    print(f"\n多通道合併後，保留 {len(final_times)} 個敲擊（需至少 {MIN_CHANNEL_CONFIRM} 個通道同時觸發）")
    return final_times


def build_time_windows_from_hits(hit_times: List[float],
                                 duration: float) -> List[Tuple[float, float]]:
    """
    根據敲擊時間建立切割用 time_windows。
    """
    time_windows: List[Tuple[float, float]] = []
    for t_on in hit_times:
        start = max(0.0, t_on - PRE_PAD)
        end = min(duration, t_on + POST_PAD)
        time_windows.append((round(start, 2), round(end, 2)))
    return time_windows


def preview_on_one_channel(ch: int, time_windows: List[Tuple[float, float]]):
    """
    在指定通道上畫出波形與 time_windows，
    並允許用滑鼠點擊來「啟用/停用」時間窗。

    操作方式：
      - 左鍵點在某個橘色視窗附近：切換該視窗啟用/停用
          * 橘色 = 會被保留
          * 灰色 = 已停用（不會切）
      - 關閉視窗後：回傳「只有啟用的」time_windows
    """
    from typing import List, Tuple

    file_path = find_channel_file(INPUT_DIR, ch)
    st = read(file_path)
    tr = st[0]

    tr.detrend("linear")
    tr.detrend("demean")
    sr = tr.stats.sampling_rate
    time = np.arange(tr.stats.npts) / sr
    data = tr.data.astype(float)

    fig, ax = plt.subplots(figsize=(10, 3))
    ax.plot(time, data, linewidth=0.5)

    spans = []
    enabled = []

    # 先畫出所有視窗
    for (s, e) in time_windows:
        span = ax.axvspan(s, e, color="orange", alpha=0.3)
        spans.append(span)
        enabled.append(True)

    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Amp")
    ax.set_title(f"CH{ch} 自動偵測結果（多通道合併後）\n"
                 "👉 左鍵點一下視窗可取消/恢復，關閉視窗後開始切割")
    plt.tight_layout()

    print("\n👉 預覽視窗操作說明：")
    print("   - 左鍵點在某個橘色區塊附近：切換該視窗 啟用/停用")
    print("   - 橘色 = 會被保留；灰色 = 已取消")
    print("   - 關閉圖窗後，程式會用剩下啟用的視窗去切割\n")

    def on_click(event):
        if event.inaxes != ax or event.xdata is None:
            return

        x = event.xdata

        # 找到「中心點離滑鼠最近」的視窗
        idx_best = None
        best_dist = None
        for i, (s, e) in enumerate(time_windows):
            center = 0.5 * (s + e)
            dist = abs(x - center)
            if best_dist is None or dist < best_dist:
                best_dist = dist
                idx_best = i

        if idx_best is None:
            return

        s, e = time_windows[idx_best]
        width = e - s
        # 限制：滑鼠要在這個視窗寬度內才算點到
        if best_dist > max(width, 0.5):  # 0.5 秒是下限容忍範圍
            return

        # 切換啟用/停用
        enabled[idx_best] = not enabled[idx_best]
        if enabled[idx_best]:
            spans[idx_best].set_color("orange")
            spans[idx_best].set_alpha(0.3)
            print(f"✅ 恢復視窗: ({s:.2f}, {e:.2f})")
        else:
            spans[idx_best].set_color("gray")
            spans[idx_best].set_alpha(0.15)
            print(f"❌ 取消視窗: ({s:.2f}, {e:.2f})")

        fig.canvas.draw_idle()

    cid = fig.canvas.mpl_connect("button_press_event", on_click)
    plt.show()
    fig.canvas.mpl_disconnect(cid)

    # 回傳只保留啟用的視窗
    new_time_windows = [w for w, ok in zip(time_windows, enabled) if ok]

    print("\n📌 最終保留下來的 time_windows：")
    for w in new_time_windows:
        print("   ", w)

    return new_time_windows


def process_single_file_job(args):
    sac_file, input_dir, output_dirs_map, time_windows = args
    try:
        file_path = os.path.join(input_dir, sac_file)
        st = read(file_path)
        tr = st[0]

        sr = tr.stats.sampling_rate
        npts = tr.stats.npts
        t0 = tr.stats.starttime

        for (start_sec, end_sec) in time_windows:
            idx_start = int(start_sec * sr)
            idx_end = int(end_sec * sr)

            idx_start = max(0, idx_start)
            idx_end = min(npts, idx_end)
            if idx_end <= idx_start:
                continue

            data_cut = tr.data[idx_start:idx_end]

            tr_cut = Trace(data=data_cut)
            tr_cut.stats = tr.stats.copy()
            tr_cut.stats.starttime = t0 + (idx_start / sr)
            tr_cut.stats.npts = len(data_cut)

            target_dir = output_dirs_map[(start_sec, end_sec)]
            ch_name_base = os.path.splitext(sac_file)[0]
            out_filename = f"{ch_name_base}_{start_sec:.2f}_{end_sec:.2f}.sac"
            out_path = os.path.join(target_dir, out_filename)
            tr_cut.write(out_path, format="SAC")

        return True

    except Exception as e:
        return f"Error in {sac_file}: {e}"


if __name__ == "__main__":
    print(f"🔧 要切的通道範圍: CH{CH_START}~CH{CH_END}")
    print(f"🔍 多通道偵測清單: {DETECT_CHANNELS}")
    print(f"🚀 平行切割核心數: {MAX_WORKERS}")

    # 0. 先讀其中一條通道拿到總長度
    sample_file = find_channel_file(INPUT_DIR, DETECT_CHANNELS[0])
    st_sample = read(sample_file)
    tr_sample = st_sample[0]
    sr_sample = tr_sample.stats.sampling_rate
    duration_sample = tr_sample.stats.npts / sr_sample

    # 1~4. 取得切窗（優先使用手動設定）
    if MANUAL_WINDOWS:
        time_windows = []
        for (start_sec, end_sec) in MANUAL_WINDOWS:
            s = max(0.0, float(start_sec))
            e = min(duration_sample, float(end_sec))
            if e > s:
                time_windows.append((round(s, 2), round(e, 2)))
        print("\n🪟 使用手動 time_windows：")
        for w in time_windows:
            print("   ", w)
    else:
        # 1. 對多個通道做 STA/LTA 偵測
        ch_results: List[ChannelHitResult] = []
        for ch in DETECT_CHANNELS:
            ch_results.append(detect_hits_one_channel(ch))

        # 2. 合併多通道偵測結果
        final_hit_times = merge_hits_multi_channel(ch_results)

        if not final_hit_times:
            print("❌ 多通道合併後沒有任何敲擊，程式結束")
            raise SystemExit

        # 3. 建立 time_windows
        time_windows = build_time_windows_from_hits(final_hit_times, duration_sample)

        print("\n🪟 最終切割用 time_windows：")
        for w in time_windows:
            print("   ", w)

    # 4. 用其中一條通道畫圖 + 讓你點掉不要的視窗
    if ENABLE_PREVIEW:
        time_windows = preview_on_one_channel(DETECT_CHANNELS[0], time_windows)

    if not time_windows:
        print("❌ 所有視窗都被取消了，程式結束")
        raise SystemExit
    # 5. 建立輸出資料夾
    output_dirs_map: Dict[Tuple[float, float], str] = {}
    for (start_sec, end_sec) in time_windows:
        dir_name = f"{start_sec:.2f}_{end_sec:.2f}"
        dir_path = os.path.join(OUTPUT_BASE, dir_name)
        os.makedirs(dir_path, exist_ok=True)
        output_dirs_map[(start_sec, end_sec)] = dir_path
        print(f"📁 準備目錄: {dir_path}")

    # 6. 找出要切割的檔案
    print("🔍 掃描檔案中...")
    all_sac_files = [f for f in os.listdir(INPUT_DIR) if f.endswith(".sac")]
    target_files = []
    for f in all_sac_files:
        if not f.startswith("CH"):
            continue
        name_no_ext = os.path.splitext(f)[0]
        ch_part = name_no_ext.split("_")[0]
        try:
            ch_num = int(ch_part.replace("CH", ""))
        except ValueError:
            continue
        if CH_START <= ch_num <= CH_END:
            target_files.append(f)

    print(f"📊 共有 {len(target_files)} 個檔案符合通道條件")

    if not target_files:
        print("❌ 沒有檔案需要處理，程式結束")
        raise SystemExit

    # 7. 平行切割
    tasks = [(f, INPUT_DIR, output_dirs_map, time_windows) for f in target_files]

    with ProcessPoolExecutor(max_workers=MAX_WORKERS) as executor:
        results = list(tqdm(executor.map(process_single_file_job, tasks),
                            total=len(tasks), unit="file"))

    errors = [r for r in results if r is not True]
    if errors:
        print(f"\n⚠️ 完成，但有 {len(errors)} 個錯誤發生:")
        for err in errors[:10]:
            print("   ", err)
    else:
        print("\n✅ 全部完美切割完成！")

    # 8. 每個時間窗資料夾合併輸出 SEG-Y
    if SAVE_SEGY:
        print("\n🧱 開始輸出 SEG-Y ...")
        for (start_sec, end_sec), dir_path in output_dirs_map.items():
            sac_files = sorted(
                [f for f in os.listdir(dir_path) if f.lower().endswith(".sac")]
            )
            if not sac_files:
                print(f"   ⚠️ 跳過 {dir_path}（無 SAC）")
                continue

            segy_stream = Stream()
            for sac_name in sac_files:
                tr = read(os.path.join(dir_path, sac_name))[0]
                segy_stream.append(tr)

            segy_name = f"cut_{start_sec:.2f}_{end_sec:.2f}.segy"
            segy_path = os.path.join(dir_path, segy_name)
            segy_stream.write(segy_path, format="SEGY", data_encoding=5)
            print(f"   💾 SEG-Y 已輸出: {segy_path}")
