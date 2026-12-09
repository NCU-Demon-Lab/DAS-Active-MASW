# -*- coding: utf-8 -*-
# =============================================================================
# Author: L.K
# 未經 L.K 授權，禁止複製、修改或散布本程式。
# =============================================================================

import os
import re
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from concurrent.futures import ThreadPoolExecutor
from scipy.ndimage import uniform_filter1d
from obspy import read

plt.rcParams['font.family'] = 'Microsoft YaHei'
plt.rcParams['axes.unicode_minus'] = False

# ==================== CONFIGURATION ====================
class CFG:
    # 根目錄：包含 P1/S1, P1/S2 ... 的上層資料夾
    # 如果底下沒有 P*/S* 結構，也可以直接指向單一資料夾
    ROOT = r"C:\Users\drago\Desktop\Activve\roll-along\NCU\25m\shot1"
    # Physics
    dx = 0.53  # Spatial sampling (m)

    # Filtering
    filter_freqmin = 1
    filter_freqmax = 200

    # Plotting defaults（可在執行中調整，切換資料夾時保留）
    width  = 8
    height = 8
    line_width = 0.8
    axis_label_size = 14   # X/Y 軸標籤字體
    tick_label_size = 12   # X/Y 軸刻度數字


# ==================== FOLDER SCANNING ====================
def natural_sort_key(s):
    return [int(c) if c.isdigit() else c.lower() for c in re.split(r'(\d+)', s)]


def scan_folders(root):
    """掃描 root 底下的所有 P*/S* 資料夾，回傳排序好的清單。
    如果找不到 P*/S* 結構，就把 root 本身當成單一資料夾。"""
    entries = []
    if not os.path.isdir(root):
        return entries

    for p in sorted(os.listdir(root), key=natural_sort_key):
        p_path = os.path.join(root, p)
        if not os.path.isdir(p_path):
            continue
        sub = [s for s in os.listdir(p_path) if os.path.isdir(os.path.join(p_path, s))]
        if sub:
            for s in sorted(sub, key=natural_sort_key):
                entries.append((p, s, os.path.join(p_path, s)))
        else:
            # P 底下沒有子資料夾，把 P 本身加入
            entries.append((p, '', p_path))

    if not entries:
        # 沒有 P*/S* 結構，直接用 root
        entries.append(('', '', root))

    return entries


# ==================== DATA LOADING ====================
def load_data(folder):
    """平行讀取 SAC 檔並轉換為矩陣 (nt, nx)"""
    if not os.path.isdir(folder):
        return None, None
    files = [f for f in os.listdir(folder) if f.endswith('.sac')]
    if not files:
        return None, None

    files.sort(key=lambda f: int(re.findall(r'\d+', f)[0]) if re.findall(r'\d+', f) else 0)
    full_paths = [os.path.join(folder, f) for f in files]

    def _read(f):
        try:
            tr = read(f)[0]
            tr.detrend('demean').detrend('linear')
            tr.filter('bandpass', freqmin=CFG.filter_freqmin, freqmax=CFG.filter_freqmax)
            return tr
        except:
            return None

    with ThreadPoolExecutor() as ex:
        traces = [t for t in ex.map(_read, full_paths) if t]

    if not traces:
        return None, None

    nt = min(len(t.data) for t in traces)
    data = np.stack([t.data[:nt] for t in traces], axis=1)  # (nt, nx)
    t_axis = np.arange(nt) * traces[0].stats.delta
    return data, t_axis


# ==================== NORMALIZATION ====================
def _agc(d, window_samples=500, floor_frac=0.3):
    """滑動 RMS 增益：跟著波形包絡走
    floor 用每條 trace 自己的峰值 RMS，確保遠端與近端靜止/訊號比一致
    floor_frac 越大 → 增益越保守 → 雜訊越被壓制（可用 [ ] 即時調整）"""
    rms = np.sqrt(uniform_filter1d(d ** 2, size=window_samples, axis=0) + 1e-12)
    rms_peak = np.max(rms, axis=0, keepdims=True)   # 每條 trace 自己的峰值
    floor = floor_frac * rms_peak                   # 靜止段增益不超過 1/floor_frac 倍
    rms = np.maximum(rms, floor)
    return d / rms

def _pertrace_clip(d, clip_pct=95):
    """PerTrace 後再截斷高振幅，抑制近端爆衝與遠端雜訊峰值"""
    d_norm = d / (np.max(np.abs(d), axis=0, keepdims=True) + 1e-9)
    clip_val = np.percentile(np.abs(d_norm), clip_pct)
    return np.clip(d_norm, -clip_val, clip_val) / (clip_val + 1e-9)

def _spa_taper(d, taper=0.5):
    """PerTrace 正規化後乘上距離遞減權重。
    taper=0 → 等同 PerTrace（遠近一樣高）
    taper=1 → 遠端振幅趨近於零
    [ ] 鍵即時調整 taper 量"""
    d_norm = d / (np.max(np.abs(d), axis=0, keepdims=True) + 1e-9)
    nx = d.shape[1]
    weights = 1.0 - taper * np.linspace(0, 1, nx)   # shape (nx,)
    return d_norm * weights[None, :]

# 格式：(顯示名稱, 預設amp, 正規化函式)
NORM_METHODS = {
    '1': ('Robust',        1.0, lambda d, s: d / (np.percentile(np.abs(d), 98) + 1e-9)),
    '2': ('PerTrace',      1.0, lambda d, s: d / (np.max(np.abs(d), axis=0, keepdims=True) + 1e-9)),
    '3': ('GlobalMax',     1.0, lambda d, s: d / np.max(np.abs(d))),
    '4': ('AGC',           0.3, lambda d, s: _agc(d, floor_frac=s['agc_floor'])),
    '5': ('PerTrace+Clip', 1.0, lambda d, s: _pertrace_clip(d)),
    '6': ('SpaTaper',      0.5, lambda d, s: _spa_taper(d, taper=s['taper'])),
}

def _apply_norm(d, state):
    return NORM_METHODS[state['norm']][2](d, state)


# ==================== PLOTTING ====================
def plot_seismic(data, times, title, state):
    """繪製 wiggle 圖，並綁定鍵盤 / 滑鼠事件。
    state 是共享的 dict，用來在資料夾切換間保留設定。"""
    nt, nx = data.shape
    dx = CFG.dx

    # 降取樣（僅用於顯示）
    step = max(1, int(np.ceil(nt / 50000)))
    d_view = data[::step, :]
    t_view = times[::step]

    offsets = np.arange(nx) * dx

    fig, ax = plt.subplots(figsize=(CFG.width, CFG.height))
    fig.canvas.manager.set_window_title(title)

    def redraw(keep_lim=False):
        xlim_before = ax.get_xlim() if keep_lim else None
        ylim_before = ax.get_ylim() if keep_lim else None

        ax.cla()
        pd = _apply_norm(d_view, state) * state['amp']
        for i in range(nx):
            d = pd[:, i]
            ax.fill_betweenx(t_view, offsets[i], offsets[i] + d, where=d > 0, facecolor='k', linewidth=0)

        T = np.tile(t_view[:, None], (1, nx))
        X = pd + offsets[None, :]
        segments = np.stack((X.T, T.T), axis=2)
        ax.add_collection(LineCollection(segments, colors='k', lw=CFG.line_width))

        if keep_lim and xlim_before:
            ax.set_xlim(xlim_before)
            ax.set_ylim(ylim_before)
        else:
            xlo = offsets[0] - dx
            xhi = offsets[-1] + dx
            if state['xlim']:
                xlo, xhi = state['xlim']
            ax.set_xlim(xlo, xhi)
            ax.set_ylim(t_view[-1], t_view[0])

        norm_name = NORM_METHODS[state['norm']][0]
        if state['norm'] == '4':
            extra = f"  floor={state['agc_floor']:.2f} ([/]調整)"
        elif state['norm'] == '6':
            extra = f"  taper={state['taper']:.2f} ([/]調整)"
        else:
            extra = ""
        ax.set_title(f"{title}  |  {norm_name}{extra}  amp×{state['amp']:.2f}\n"
                     "← → 換測點  ↑ ↓ 換敲擊  +/- 振幅  1~6 正規化  x 鎖定X軸  q 離開")
        ax.set_xlabel("Offset (m)", fontsize=CFG.axis_label_size)
        ax.set_ylabel("Time (s)", fontsize=CFG.axis_label_size)
        ax.tick_params(axis='both', labelsize=CFG.tick_label_size)
        fig.canvas.draw()

    redraw()

    current_vline = [None]

    def on_click(event):
        if event.inaxes != ax or not event.xdata:
            return
        ix = int(round(event.xdata / dx))
        if 0 <= ix < nx:
            if current_vline[0]:
                current_vline[0].remove()
            current_vline[0] = ax.axvline(ix * dx, color='r', alpha=0.3)
            print(f"  Ch: {ix}  |  Dist: {ix*dx:.1f} m  |  Time: {event.ydata:.4f} s")
            fig.canvas.draw()

    def on_key(event):
        k = event.key
        if k in ('right', 'left', 'up', 'down', 'q', 'r'):
            # 在關閉前記錄目前的 xlim
            state['xlim'] = ax.get_xlim() if state.get('lock_x') else state['xlim']
            state['nav'] = k
            plt.close(fig)
        elif k in ('1', '2', '3', '4', '5', '6') and k in NORM_METHODS:
            state['norm'] = k
            state['amp'] = NORM_METHODS[k][1]   # 切換模式時套用該模式的預設 amp
            redraw(keep_lim=True)
        elif k in ('+', '='):
            state['amp'] = min(state['amp'] * 1.5, 1000)
            redraw(keep_lim=True)
        elif k == '-':
            state['amp'] = max(state['amp'] / 1.5, 0.01)
            redraw(keep_lim=True)
        elif k == '[':
            if state['norm'] == '4':
                state['agc_floor'] = min(state['agc_floor'] + 0.05, 0.95)
                print(f"  AGC floor_frac = {state['agc_floor']:.2f}")
                redraw(keep_lim=True)
            elif state['norm'] == '6':
                state['taper'] = min(state['taper'] + 0.1, 1.0)
                print(f"  SpaTaper taper = {state['taper']:.2f}")
                redraw(keep_lim=True)
        elif k == ']':
            if state['norm'] == '4':
                state['agc_floor'] = max(state['agc_floor'] - 0.05, 0.01)
                print(f"  AGC floor_frac = {state['agc_floor']:.2f}")
                redraw(keep_lim=True)
            elif state['norm'] == '6':
                state['taper'] = max(state['taper'] - 0.1, 0.0)
                print(f"  SpaTaper taper = {state['taper']:.2f}")
                redraw(keep_lim=True)
        elif k == 'x':
            if state.get('lock_x'):
                state['lock_x'] = False
                state['xlim'] = None
                print("  X 軸解除鎖定（自動）")
            else:
                state['lock_x'] = True
                state['xlim'] = ax.get_xlim()
                print(f"  X 軸鎖定：{state['xlim'][0]:.1f} ~ {state['xlim'][1]:.1f} m")
            redraw(keep_lim=True)

    fig.canvas.mpl_connect('button_press_event', on_click)
    fig.canvas.mpl_connect('key_press_event', on_key)
    plt.tight_layout()
    plt.show()


# ==================== MAIN ====================
def main():
    root = CFG.ROOT
    folders = scan_folders(root)

    if not folders:
        print(f"找不到資料夾：{root}")
        return

    print(f"\nROOT: {root}")
    print(f"找到 {len(folders)} 個資料夾\n")

    # 列出所有可用資料夾
    p_groups = {}
    for p, s, _ in folders:
        p_groups.setdefault(p, []).append(s)
    for p, shots in p_groups.items():
        label = p if p else '(root)'
        print(f"  {label}: {', '.join(s if s else '(single)' for s in shots)}")

    # 選擇起始位置
    print("\n起始位置（直接 Enter 從第一個開始）：")
    raw = input("  輸入 P編號 S編號，例如 3 2 → P3/S2：").strip()
    idx = 0
    if raw:
        nums = re.findall(r'\d+', raw)
        if len(nums) >= 2:
            target_p = f"P{nums[0]}"
            target_s = f"S{nums[1]}"
            for i, (p, s, _) in enumerate(folders):
                if p == target_p and s == target_s:
                    idx = i
                    break
        elif len(nums) == 1:
            target_p = f"P{nums[0]}"
            for i, (p, s, _) in enumerate(folders):
                if p == target_p:
                    idx = i
                    break

    state = {
        'amp':       1.0,
        'norm':      '6',
        'xlim':      None,
        'lock_x':    False,
        'nav':       None,
        'agc_floor': 0.3,   # AGC floor_frac，mode 4 用 [ ] 調整
        'taper':     1.0,   # SpaTaper 空間衰減，mode 6 用 [ ] 調整
    }

    while 0 <= idx < len(folders):
        p, s, folder = folders[idx]
        label = f"{p} > {s}" if s else p if p else folder
        shot_info = f"  ({idx+1}/{len(folders)})"
        title = f"[{label}]{shot_info}"

        print(f"\n>> {title}")
        print(f"   {folder}")

        data, t = load_data(folder)
        if data is None:
            print("   (無 SAC 資料，跳過)")
            state['nav'] = 'right'
        else:
            print(f"   Shape: {data.shape}  dt={t[1]-t[0]:.4f}s")
            state['nav'] = None
            plot_seismic(data, t, title, state)

        nav = state.get('nav')
        if nav == 'down':
            idx += 1
        elif nav == 'up':
            idx -= 1
        elif nav == 'right':
            # 跳到同 S 的下一個 P
            cur_s = s
            for i in range(idx + 1, len(folders)):
                if folders[i][1] == cur_s:
                    idx = i
                    break
            else:
                idx += 1
        elif nav == 'left':
            # 跳到同 S 的上一個 P
            cur_s = s
            for i in range(idx - 1, -1, -1):
                if folders[i][1] == cur_s:
                    idx = i
                    break
            else:
                idx -= 1
        elif nav == 'q' or nav is None:
            break
        elif nav == 'r':
            pass  # 原地重新載入

        idx = max(0, min(idx, len(folders) - 1))

    print("\n結束。")


if __name__ == '__main__':
    main()
