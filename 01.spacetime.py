# =============================================================================
# Author: L.K
# 未經 L.K 授權，禁止複製、修改或散布本程式。
# =============================================================================

import os
import h5py
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from datetime import datetime, timedelta
from obspy import UTCDateTime

# ==================== CONFIGURATION (請在此調整參數) ====================
class CFG:
    # 📁 資料來源路徑
    source_dir = r"C:\Users\drago\Desktop\Activve\DATA\onyxAcquisition_2025-05-15_06.53.39_UTC_000007.h5"
    
    # 🌏 時區設定 (台灣 = 8)
    timezone_offset = 8 
    
    # ---------------------------------------------------------
    # ✂️ 裁切範圍設定
    # ---------------------------------------------------------
    
    # 1. 通道範圍 (Channel Index) -> (起始, 結束) | None = 全讀
    # 範例: (100, 300) 代表只看第 100 道到第 300 道
    # 國研院 DAS: 204 通道, dx=4.9m; ONYX DAS: 通道數較多, dx=0.53m
    channel_range = (0, 100)  # 超過上限會自動截到實際通道數
    # channel_range = (0, 200)

    # 2. 時間裁切方式 (二選一，優先使用 time_range_tw)
    # 方式 A: 台灣時間 (UTC+8) -> ("HH:MM:SS", "HH:MM:SS") | None = 全讀
    # 範例: ("16:36:00", "16:47:00") 代表台灣時間 16:36:00 ~ 16:47:00
    time_range_tw = ("14:53:39", "14:59:43")
    
    # 方式 B: 相對於檔案開頭的秒數 -> (起始秒, 結束秒) | None = 全讀
    time_range_sec = None
    # time_range_sec = (0, 60)

    # ---------------------------------------------------------
    # 🚀 顯示設定
    # ---------------------------------------------------------
    # 垂直方向最大解析度 (點數)，超過此數值會自動降取樣
    target_time_resolution = 181440 
    
    # 是否將數值強制正規化到 -1 ~ 1
    normalize_data = True  
    
    # 對比度調整 (排除前 2% 極端值)
    clim_percentile = 98   
    
    # 🎨 繪圖設定
    figsize = (12, 8)
    cmap = 'seismic'     
    time_fmt = '%H:%M:%S'

# ==================== UTILS & IO ====================
def get_h5_files(path):
    # 支援 .h5 與 .hdf5 副檔名
    if os.path.isfile(path) and (path.endswith('.h5') or path.endswith('.hdf5')): return [path]
    if os.path.exists(path) and os.path.isfile(path):
        # 檔案存在但副檔名不符，嘗試讀取（可能是大小寫問題）
        lower = path.lower()
        if lower.endswith('.h5') or lower.endswith('.hdf5'): return [path]
    if not os.path.isdir(path): return []
    files = sorted([f for f in os.listdir(path) if f.lower().endswith('.h5') or f.lower().endswith('.hdf5')])
    return [os.path.join(path, f) for f in files]

def find_dataset_smart(h5_obj):
    """智慧尋找 Dataset - 支援多種 DAS 格式"""
    if isinstance(h5_obj, h5py.Dataset) and h5_obj.ndim == 2: return h5_obj
    if isinstance(h5_obj, h5py.Group):
        # 優先搜尋已知路徑（按優先順序）
        known_paths = [
            'data_product/data',      # 國研院 DAS 格式
            'RawData',                 # ONYX 格式
            'RawDataTime',             # ONYX 格式
            'Acquisition/Raw[0]',      # 其他格式
        ]
        for name in known_paths:
            if name in h5_obj:
                return find_dataset_smart(h5_obj[name])
        # 遞迴搜尋所有 2D Dataset
        for key in h5_obj.keys():
            item = h5_obj[key]
            if isinstance(item, h5py.Dataset) and item.ndim == 2: return item
            if isinstance(item, h5py.Group):
                result = find_dataset_smart(item)
                if result is not None: return result
    return None

def parse_time_tw(time_str, base_date):
    """將台灣時間字串 (HH:MM:SS) 轉換為 datetime 物件
    使用 base_date 的日期部分，結合輸入的時間
    """
    try:
        time_parts = time_str.split(':')
        if len(time_parts) == 3:
            h, m, s = map(int, time_parts)
        elif len(time_parts) == 2:
            h, m = map(int, time_parts)
            s = 0
        else:
            raise ValueError(f"時間格式錯誤: {time_str}")
        
        # 使用 base_date 的日期，結合輸入的時間
        tw_time = base_date.replace(hour=h, minute=m, second=s, microsecond=0)
        return tw_time
    except Exception as e:
        raise ValueError(f"無法解析台灣時間 '{time_str}': {e}")

def parse_h5_attrs(h5_path):
    """解析 HDF5 屬性 - 支援多種 DAS 格式（ONYX、國研院等）"""
    with h5py.File(h5_path, 'r') as f:
        root_attrs = dict(f.attrs)

        # 嘗試不同格式的屬性來源
        attrs = {}
        if 'Acquisition' in f:
            attrs.update(dict(f['Acquisition'].attrs))
        attrs.update(root_attrs)  # Root 屬性優先級較高

        # ============ 空間採樣間距 dx ============
        dx = None
        for key in ['dx', 'SpatialSamplingInterval', 'spatial_sampling_interval']:
            if key in attrs:
                dx = float(attrs[key])
                break
        if dx is None:
            dx = 1.0
            print(f"   ⚠️ 找不到空間採樣間距，使用預設值 dx={dx} m")

        # ============ 時間採樣間距 dt ============
        dt = None
        # 方法1: 直接讀取 dt
        for key in ['dt_computer', 'dt', 'time_sampling_interval']:
            if key in attrs:
                dt = float(attrs[key])
                break
        # 方法2: 從 PulseRate 計算
        if dt is None:
            pr = attrs.get('PulseRate', attrs.get('pulse_rate', 0))
            if pr > 0:
                dt = 1.0 / pr
        if dt is None:
            dt = 0.001
            print(f"   ⚠️ 找不到時間採樣間距，使用預設值 dt={dt} s")

        # ============ 起始時間 ============
        t_start_utc = None

        # 方法1: ISO 時間字串格式
        time_str_keys = [
            "file_start_computer_time_string",  # 國研院格式
            "saving_start_computer_time_string",
            "PartStartTime",                     # ONYX 格式
            "StartTime",
            "MeasurementStartTime"
        ]
        for key in time_str_keys:
            if key in attrs:
                time_str = attrs[key]
                if isinstance(time_str, bytes): time_str = time_str.decode()
                try:
                    utc_time = UTCDateTime(time_str)
                    t_start_utc = utc_time.datetime
                    break
                except: continue

        # 方法2: Unix 時間戳（秒）
        if t_start_utc is None:
            for key in ['file_start_computer_time', 'saving_start_computer_time', 'file_start_gps_time']:
                if key in attrs:
                    ts = float(attrs[key])
                    if ts > 1e9:  # 合理的 Unix 時間戳 (> 2001年)
                        t_start_utc = datetime.utcfromtimestamp(ts)
                        break

        # 方法3: 微秒時間戳（ONYX 舊格式）
        if t_start_utc is None:
            t_start_us = attrs.get('AcquisitionStartTime', 0)
            if t_start_us > 1e15:  # 微秒時間戳
                t_start_utc = datetime.utcfromtimestamp(t_start_us / 1e6)

        # 如果仍然無法取得時間，使用假設時間
        if t_start_utc is None:
            print(f"   ⚠️ 無法從屬性讀取起始時間，使用當前時間")
            t_start_utc = datetime.utcnow()

        # ============ 資料維度 ============
        ds = find_dataset_smart(f)
        if ds is None: raise ValueError("無法找到 2D 數據集")

        shape = ds.shape
        # 判斷維度：通常 時間點數 > 通道數
        if shape[0] > shape[1]:
            n_time, n_ch = shape[0], shape[1]
        else:
            n_ch, n_time = shape[0], shape[1]

        # 嘗試從屬性讀取確切維度
        if 'nt' in attrs and 'nx' in attrs:
            n_time = int(attrs['nt'])
            n_ch = int(attrs['nx'])

    return {'dx': dx, 'dt': dt, 't_start_utc': t_start_utc, 'n_ch': n_ch, 'n_time': n_time}

def read_h5_slice(h5_path):
    """讀取資料 (使用 Channel Range)"""
    meta = parse_h5_attrs(h5_path)
    dx = meta['dx']
    dt = meta['dt']
    
    tw_start = meta['t_start_utc'] + timedelta(hours=CFG.timezone_offset)
    
    # 1. 計算 Channel Index (直接使用 CFG 設定)
    if CFG.channel_range:
        ch_start = max(0, int(CFG.channel_range[0]))
        ch_end = min(meta['n_ch'], int(CFG.channel_range[1]))
    else:
        ch_start, ch_end = 0, meta['n_ch']
        
    # 2. 計算 Time Index (優先使用台灣時間，其次使用相對秒數)
    if CFG.time_range_tw:
        # 將台灣時間轉換為相對於檔案起始的秒數
        try:
            # 除錯資訊
            print(f"\n🔍 時間轉換除錯資訊：")
            print(f"   檔案起始時間（UTC）：{meta['t_start_utc']}")
            print(f"   檔案起始時間（台灣時間）：{tw_start}")
            print(f"   使用者輸入時間（台灣時間）：{CFG.time_range_tw[0]} ~ {CFG.time_range_tw[1]}")
            
            # 使用檔案起始時間的日期部分，結合用戶輸入的時間
            base_local_date = tw_start.date()
            target_start_datetime = datetime.combine(base_local_date, datetime.strptime(CFG.time_range_tw[0], "%H:%M:%S").time())
            target_end_datetime = datetime.combine(base_local_date, datetime.strptime(CFG.time_range_tw[1], "%H:%M:%S").time())
            
            print(f"   組合後的台灣時間：{target_start_datetime} ~ {target_end_datetime}")
            
            # 轉回 UTC 時間（台灣時間 = UTC + 8小時，所以 UTC = 台灣時間 - 8小時）
            t_start_target_utc = target_start_datetime - timedelta(hours=CFG.timezone_offset)
            t_end_target_utc = target_end_datetime - timedelta(hours=CFG.timezone_offset)
            
            print(f"   轉換後時間（UTC）：{t_start_target_utc} ~ {t_end_target_utc}")
            
            # 計算相對於檔案起始的秒數
            t_start_sec = (t_start_target_utc - meta['t_start_utc']).total_seconds()
            t_end_sec = (t_end_target_utc - meta['t_start_utc']).total_seconds()
            
            print(f"   時間偏移量：{t_start_sec:.2f} 秒 ~ {t_end_sec:.2f} 秒")
            
            t_idx_start_raw = int(t_start_sec / dt)
            t_idx_end_raw = int(t_end_sec / dt)
            
            t_idx_start = max(0, min(t_idx_start_raw, meta['n_time']))
            t_idx_end = max(0, min(t_idx_end_raw, meta['n_time']))
            
            # 計算檔案結束時間（台灣時間）
            file_duration_sec = meta['n_time'] * dt
            file_end_tw = tw_start + timedelta(seconds=file_duration_sec)
            
            print(f"   計算出的索引（原始）：{t_idx_start_raw} ~ {t_idx_end_raw}")
            print(f"   計算出的索引（調整後）：{t_idx_start} ~ {t_idx_end}")
            print(f"   資料集總長度：{meta['n_time']} 個樣本 ({file_duration_sec:.1f} 秒)")
            print(f"   檔案時間範圍（台灣時間）：{tw_start.strftime('%H:%M:%S')} ~ {file_end_tw.strftime('%H:%M:%S')}")
            
            # 檢查時間範圍是否在檔案範圍內
            if t_idx_start_raw < 0 or t_idx_start_raw >= meta['n_time']:
                print(f"   ⚠️ 警告：起始時間超出檔案範圍！")
                print(f"      檔案範圍：{tw_start.strftime('%H:%M:%S')} ~ {file_end_tw.strftime('%H:%M:%S')}")
                print(f"      您輸入的起始時間：{CFG.time_range_tw[0]}")
            if t_idx_end_raw < 0 or t_idx_end_raw >= meta['n_time']:
                print(f"   ⚠️ 警告：結束時間超出檔案範圍！")
                print(f"      檔案範圍：{tw_start.strftime('%H:%M:%S')} ~ {file_end_tw.strftime('%H:%M:%S')}")
                print(f"      您輸入的結束時間：{CFG.time_range_tw[1]}")
            
            if t_idx_start != t_idx_start_raw or t_idx_end != t_idx_end_raw:
                print(f"   ⚠️ 索引已調整：{t_idx_start_raw} -> {t_idx_start}, {t_idx_end_raw} -> {t_idx_end}")
            
            print(f"   🕐 台灣時間範圍: {CFG.time_range_tw[0]} ~ {CFG.time_range_tw[1]}")
            print(f"   ⏱️  對應相對時間: {t_start_sec:.1f}s ~ {t_end_sec:.1f}s")
        except Exception as e:
            print(f"   ⚠️  台灣時間解析失敗: {e}，改用全時間範圍")
            import traceback
            traceback.print_exc()
            t_idx_start, t_idx_end = 0, meta['n_time']
    elif CFG.time_range_sec:
        t_idx_start = max(0, int(CFG.time_range_sec[0] / dt))
        t_idx_end = min(meta['n_time'], int(CFG.time_range_sec[1] / dt))
    else:
        t_idx_start, t_idx_end = 0, meta['n_time']
        
    # 防呆：檢查索引有效性
    if ch_start >= ch_end:
        print(f"   ⚠️ 通道範圍無效，改用全通道範圍")
        ch_start, ch_end = 0, meta['n_ch']
    if t_idx_start >= t_idx_end:
        print(f"   ⚠️ 時間範圍無效（start_idx={t_idx_start} >= end_idx={t_idx_end}），改用全時間範圍")
        t_idx_start, t_idx_end = 0, meta['n_time']

    # 3. 計算降取樣
    req_points = t_idx_end - t_idx_start
    target = CFG.target_time_resolution
    step = 1
    if req_points > target:
        step = int(req_points / target)
    
    real_dt = dt * step
    
    print(f"   🕒 檔案起始 (TW): {tw_start.strftime('%H:%M:%S')}")
    print(f"   📊 讀取通道: CH {ch_start} - {ch_end} | 時間索引 {t_idx_start*dt:.1f}-{t_idx_end*dt:.1f}s")
    if step > 1:
        print(f"   ⚡ 取樣優化: {req_points} 點 -> 降取樣 {step}x -> {req_points//step} 點")

    with h5py.File(h5_path, 'r') as f:
        ds = find_dataset_smart(f)
        if ds.shape[0] > ds.shape[1]: 
            raw = ds[t_idx_start:t_idx_end:step, ch_start:ch_end]
            data = raw 
        else:
            raw = ds[ch_start:ch_end, t_idx_start:t_idx_end:step]
            data = raw.T

    nt, nx = data.shape
    t_axis_start = meta['t_start_utc'] + timedelta(seconds=t_idx_start*dt)
    t_vec = [t_axis_start + timedelta(seconds=i*real_dt) for i in range(nt)]
    # 雖然用 Channel 選，但為了畫圖物理意義，這裡還是轉成距離向量
    d_vec = np.linspace(ch_start*dx, ch_end*dx, nx)
    
    return data, t_vec, d_vec, os.path.basename(h5_path)

# ==================== PLOTTING ENGINE ====================
def plot_waterfall(data_list, time_list, dist_vec, title_suffix=""):
    full_data = np.concatenate(data_list, axis=0)
    
    t_start_utc, t_end_utc = time_list[0][0], time_list[-1][-1]
    
    # 轉台灣時間
    offset = timedelta(hours=CFG.timezone_offset)
    t_start_tw = t_start_utc + offset
    t_end_tw = t_end_utc + offset
    
    if full_data.size == 0:
        print("❌ 無資料")
        return

    lim = np.percentile(np.abs(full_data), CFG.clim_percentile)
    if np.isnan(lim) or lim == 0: lim = 1e-9
    
    if CFG.normalize_data:
        full_data /= lim
        plot_vmin, plot_vmax = -1.0, 1.0
        label = "Normalized (a.u.)"
    else:
        plot_vmin, plot_vmax = -lim, lim
        label = "Raw Amplitude"

    fig, ax = plt.subplots(figsize=CFG.figsize)
    t_nums = mdates.date2num([t_start_tw, t_end_tw])
    
    im = ax.imshow(full_data, aspect='auto', cmap=CFG.cmap, 
                   vmin=plot_vmin, vmax=plot_vmax,
                   extent=[dist_vec[0], dist_vec[-1], t_nums[1], t_nums[0]])
    
    ax.xaxis.set_label_position('top') 
    ax.set_xlabel("Distance (m)")
    ax.set_ylabel(f"Time (UTC+{CFG.timezone_offset})")
    ax.yaxis_date()
    ax.yaxis.set_major_formatter(mdates.DateFormatter(CFG.time_fmt))
    
    plt.colorbar(im, ax=ax, label=label)
    plt.title(f"Space-Time Plot {title_suffix}", y=1.02)
    
    # 互動：滑鼠移動即時顯示時間 + 兩次點擊量測區間
    _dx = dist_vec[1] - dist_vec[0] if len(dist_vec) > 1 else 1.0
    _t0 = t_start_tw.replace(tzinfo=None)  # 顯示起點，用於計算相對秒數

    picked = {'t1': None, 'ann': []}

    def _fmt(t_obj):
        """回傳 (絕對時間字串, 相對秒數)"""
        abs_str = t_obj.strftime('%H:%M:%S.%f')[:-3]
        rel = (t_obj - _t0).total_seconds()
        return abs_str, rel

    def on_click(event):
        if event.inaxes != ax or event.ydata is None or event.xdata is None:
            return
        t_obj = mdates.num2date(event.ydata).replace(tzinfo=None)
        dist = event.xdata
        ch = int(round(dist / _dx))
        abs_str, rel = _fmt(t_obj)

        # 清除舊 annotation
        for ann in picked['ann']:
            try: ann.remove()
            except: pass
        picked['ann'].clear()

        if picked['t1'] is None:
            picked['t1'] = (t_obj, event.ydata, rel)
            print(f"🟢 Start: {abs_str}  +{rel:.3f}s  CH {ch}  {dist:.1f}m")
            ann = ax.annotate(f"Start\n{abs_str}",
                              xy=(dist, event.ydata), xytext=(12, 12),
                              textcoords='offset points',
                              bbox=dict(boxstyle='round', fc='lightgreen', alpha=0.9),
                              arrowprops=dict(arrowstyle='->'))
            picked['ann'].append(ann)
        else:
            t1_obj, t1_ydata, rel1 = picked['t1']
            # 確保 t1 < t2
            if t_obj < t1_obj:
                t1_obj, t_obj = t_obj, t1_obj
                rel1, rel = rel, rel1
                t1_ydata, event_ydata = event.ydata, t1_ydata
            else:
                event_ydata = event.ydata
            dur = (t_obj - t1_obj).total_seconds()
            abs1, _ = _fmt(t1_obj)
            abs2, _ = _fmt(t_obj)
            print(f"🔵 End:   {abs2}  +{rel:.3f}s  CH {ch}  {dist:.1f}m")
            print(f"✂️  區間:  +{rel1:.3f}s ~ +{rel:.3f}s  (Δ={dur:.3f}s)")
            ann = ax.annotate(f"End\n{abs2}",
                              xy=(dist, event_ydata), xytext=(12, -24),
                              textcoords='offset points',
                              bbox=dict(boxstyle='round', fc='lightblue', alpha=0.9),
                              arrowprops=dict(arrowstyle='->'))
            picked['ann'].append(ann)
            picked['t1'] = None

        fig.canvas.draw()

    fig.canvas.mpl_connect('button_press_event', on_click)
    plt.tight_layout()
    plt.show()

# ==================== MAIN LOGIC ====================
def main():
    print(f"🔍 檢查路徑: {CFG.source_dir}")
    print(f"   檔案存在: {os.path.exists(CFG.source_dir)}")
    print(f"   是檔案: {os.path.isfile(CFG.source_dir)}")
    files = get_h5_files(CFG.source_dir)
    if not files:
        path = input("找不到預設路徑，請輸入資料夾路徑: ").strip('"')
        files = get_h5_files(path)
        if not files: return

    print(f"📂 找到 {len(files)} 個 H5 檔案。")
    if CFG.time_range_tw:
        print(f"⚙️  設定範圍: 通道 {CFG.channel_range} | 台灣時間 {CFG.time_range_tw[0]} ~ {CFG.time_range_tw[1]}")
    elif CFG.time_range_sec:
        print(f"⚙️  設定範圍: 通道 {CFG.channel_range} | 相對時間 {CFG.time_range_sec[0]}s ~ {CFG.time_range_sec[1]}s")
    else:
        print(f"⚙️  設定範圍: 通道 {CFG.channel_range} | 時間範圍: 全讀")
    print("-" * 30)
    print("1. 逐檔檢視")
    print("2. 範圍拼接")
    print("3. 指定單檔繪圖")
    mode = input("Select (1/2/3): ").strip()
    
    if mode == '1':
        for i, f in enumerate(files):
            print(f"\n[{i+1}/{len(files)}] 讀取: {os.path.basename(f)} ...")
            try:
                data, t, d, name = read_h5_slice(f)
                plot_waterfall([data], [t], d, title_suffix=f"| {name}")
                if input("Enter 繼續 (q 離開): ").lower() == 'q': break
            except Exception as e:
                print(f"❌ 錯誤: {e}")

    elif mode == '2':
        print(f"\nStart: {os.path.basename(files[0])}")
        print(f"End  : {os.path.basename(files[-1])}")
        try:
            s = int(input("起始編號 (0起): "))
            e = int(input("結束編號: "))
            
            target = files[s : e+1]
            print(f"🔄 拼接 {len(target)} 檔...")
            
            dl, tl, dv = [], [], None
            for f in target:
                d, t, d_vec, _ = read_h5_slice(f)
                dl.append(d)
                tl.append(t)
                dv = d_vec
                
            plot_waterfall(dl, tl, dv, title_suffix=f"(Merged {len(target)})")
            
        except Exception as e:
            print(f"❌ 錯誤: {e}")

    elif mode == '3':
        print(f"\n📋 可用檔案列表:")
        for i, f in enumerate(files):
            print(f"  [{i}] {os.path.basename(f)}")
        user_input = None
        try:
            user_input = input(f"\n請選擇檔案編號 (0-{len(files)-1}): ").strip()
            idx = int(user_input)
            if 0 <= idx < len(files):
                target_file = files[idx]
                print(f"📂 讀取: {os.path.basename(target_file)} ...")
                try:
                    data, t, d, name = read_h5_slice(target_file)
                    plot_waterfall([data], [t], d, title_suffix=f"| {name}")
                except Exception as e:
                    print(f"❌ 讀取檔案時發生錯誤: {e}")
                    import traceback
                    traceback.print_exc()
            else:
                print(f"❌ 編號超出範圍 (0-{len(files)-1})")
        except ValueError:
            if user_input is not None:
                print(f"❌ 請輸入有效的數字（您輸入的是: '{user_input}'）")
            else:
                print("❌ 請輸入有效的數字")
        except Exception as e:
            print(f"❌ 錯誤: {e}")
            import traceback
            traceback.print_exc()

if __name__ == '__main__':
    main()
