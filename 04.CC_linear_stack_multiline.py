# =============================================================================
# Author: L.K
# 未經 L.K 授權，禁止複製、修改或散布本程式。
# =============================================================================

import matplotlib.pyplot as plt
import numpy as np
import os
from obspy import read
from obspy.core import Stream
import warnings
# 引入 sosfiltfilt 以解決濾波數值發散問題
from scipy.signal import correlate, butter, detrend, sosfiltfilt
warnings.filterwarnings('ignore')

# ====== 使用者參數設定區 ======
# 請在這裡修改所有需要的參數

# ====== 資料路徑設定 ======
# 結構：Output/shot/shot9/0.68_0.78/*.sac（由 04.Auto_cut_sac.py 輸出）
BASE_DIR = r"C:\Users\drago\Desktop\Activve\NYCU0804\shot"
REFERENCE_LINE = ""          # 空字串：shot01、shot02 等直接在 BASE_DIR 下
REFERENCE_CHANNEL = "CH005"  # 參考通道（檔名如 CH034_0.72_1.12.sac）
REFERENCE_TIME_FOLDER = "shot01"  # 參考槌次資料夾名稱

# 全域閾值設定
NOISE_THRESHOLD = 0.005 # 噪音閾值，統一修改這裡

# 濾波器設定（用於對齊 lag 計算，以及濾波版輸出）
FILTER_LOW = 10    # 低頻截止頻率 (Hz)
FILTER_HIGH = 80   # 高頻截止頻率 (Hz)
FILTER_ORDER = 4   # 濾波器階數

# ====== 對齊與疊加策略 ======
FILL_MODE = "zero"   # 可選 "zero" 或 "nan"

# ====== 繪圖長度策略 ======
# PLOT_LENGTH_POLICY = "min": 以最短長度裁齊（原行為）
# PLOT_LENGTH_POLICY = "pad_to_max": 以最長長度補齊（顯示完整波形）
PLOT_LENGTH_POLICY = "pad_to_max"

# ====== 品質檢查參數 ======
AMP_RATIO_MIN = 0.1   # 振幅比下限 (check_signal_quality 使用)
AMP_RATIO_MAX = 10.0  # 振幅比上限

# ====== 數值異常檢查 ======
MAX_AMPLITUDE_THRESHOLD = 1e10  # 數值異常閾值 (超過此值發出警告)
AMPLITUDE_AMPLIFICATION_WARNING_RATIO = 1000  # 濾波後振幅放大倍數警告閾值

# ====== 程式執行控制 ======
SHOW_PLOTS = True   # True: 顯示對齊詳細圖與 wiggle 圖；False: 只輸出 SAC

OUTPUT_STACKED_SAC     = True   # 輸出濾波後疊加的 SAC
OUTPUT_STACKED_SAC_RAW = True   # 輸出無濾波疊加的 SAC

OUTPUT_DIR_FILTERED = "stacked_filtered"
OUTPUT_DIR_RAW      = "stacked"

USE_VARIABLE_AREA = True

# ====== 衍生設定（勿修改）======
SHOW_WIGGLE_PLOT              = SHOW_PLOTS
SHOW_SINGLE_CHANNEL_PLOT      = SHOW_PLOTS
SHOW_ALL_SINGLE_CHANNEL_ALIGNMENT = False  # 通常不需要，獨立保留

# ====== 參數說明 ======
# NOISE_THRESHOLD: 用於檢測訊號起始點的閾值，如果濾波後振幅太小會自動調整
# FILTER_LOW/FILTER_HIGH: 帶通濾波器的頻率範圍，用於訊號檢測
# FILTER_ORDER: 濾波器階數，越高濾波效果越強但可能造成相位失真
# SHOW_WIGGLE_PLOT: 控制是否顯示所有通道的 wiggle 疊圖
# SHOW_SINGLE_CHANNEL_PLOT: 控制是否顯示單一通道的對齊詳細圖
# OUTPUT_STACKED_SAC: 控制是否輸出疊加後的 SAC 檔案
# SHOW_ALL_SINGLE_CHANNEL_ALIGNMENT: 控制是否顯示所有資料夾的參考通道對齊結果總覽
# USE_VARIABLE_AREA: 控制是否在 wiggle 圖中使用 variable area 填充顯示

# 設定中文字體
plt.rcParams['font.sans-serif'] = ['Microsoft JhengHei', 'SimHei', 'Arial Unicode MS', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

# ====== 工具函數 ======
def extract_channel_name(filename):
    """
    從檔名提取通道名稱

    支援兩種格式:
    - CH002.sac -> 提取 CH002
    - CH002_xxx.sac -> 提取 CH002

    Parameters:
    -----------
    filename : str
        檔案名稱或完整路徑

    Returns:
    --------
    channel_name : str
        通道名稱 (例如: CH002)
    """
    fname = os.path.basename(filename)
    if fname.startswith("CH") and "_" in fname:
        # 帶底線的格式：CH002_xxx.sac
        return fname.split('_')[0]
    # 直接格式：CH002.sac
    return fname.replace('.sac', '')

def shift_with_fill(data, shift):
    """
    使用 0 或 NaN 進行平移填補（由 FILL_MODE 控制）
    shift > 0: 右移；shift < 0: 左移
    """
    if FILL_MODE == "nan":
        result = np.full_like(data, np.nan)
    else:  # "zero"
        result = np.zeros_like(data)

    if shift > 0:          # 向右移
        result[shift:] = data[:-shift]
    elif shift < 0:        # 向左移
        result[:shift] = data[-shift:]
    else:                  # 不移
        result = data.copy()
    return result

def pad_to_length(data, target_length):
    """
    將一維資料補齊或裁切到指定長度。
    依據 FILL_MODE 使用 0 或 NaN 做尾端填補。
    """
    current_length = len(data)
    if current_length == target_length:
        return data.copy()
    if current_length > target_length:
        return data[:target_length]
    # 補到更長
    if FILL_MODE == "nan":
        result = np.full(target_length, np.nan, dtype=data.dtype)
    else:
        result = np.zeros(target_length, dtype=data.dtype)
    result[:current_length] = data
    return result

def apply_bandpass_filter(data, sampling_rate, low_freq=FILTER_LOW, high_freq=FILTER_HIGH, order=FILTER_ORDER, verbose=False):
    """
    對波形資料應用帶通濾波器，並進行去均值和去趨勢處理
    
    修正說明：
    改用 SOS (Second-Order Sections) 濾波算法，解決了在低頻截止頻率與高採樣率組合下，
    傳統 (b, a) 係數濾波器導致數值不穩定（振幅爆炸）的問題。
    """
    # 檢查原始資料
    original_max = np.max(np.abs(data))
    if verbose:
        print(f"    原始資料振幅範圍: {np.min(data):.6e} ~ {np.max(data):.6e}, 最大絕對值: {original_max:.6e}")
    
    # 修正 2: 先去均值和去趨勢，避免濾波時的邊界突波
    data = data - np.mean(data)
    data = detrend(data)
    
    # 計算正規化頻率
    nyquist = sampling_rate / 2.0
    low_norm = low_freq / nyquist
    high_norm = high_freq / nyquist
    
    # 檢查頻率範圍是否合理
    if low_norm >= 1.0 or high_norm >= 1.0:
        raise ValueError(f"濾波器頻率設定錯誤：低頻={low_freq} Hz, 高頻={high_freq} Hz, 採樣率={sampling_rate} Hz, Nyquist={nyquist} Hz")
    
    # 修正 3: 使用 output='sos' 設計更穩定的濾波器
    sos = butter(order, [low_norm, high_norm], btype='band', output='sos')
    
    # 修正 4: 使用 sosfiltfilt 進行零相位濾波
    filtered_data = sosfiltfilt(sos, data)
    
    # 檢查濾波後數值是否異常
    filtered_max = np.max(np.abs(filtered_data))
    if verbose:
        print(f"    濾波後振幅範圍: {np.min(filtered_data):.6e} ~ {np.max(filtered_data):.6e}, 最大絕對值: {filtered_max:.6e}")
    
    # 最終再次去趨勢（確保基準線水平）
    filtered_data = detrend(filtered_data)
    
    # 如果濾波後數值異常放大，發出警告
    if original_max > 0 and filtered_max > original_max * AMPLITUDE_AMPLIFICATION_WARNING_RATIO:
        print(f"    ⚠️ 警告：濾波後數值異常放大！原始最大: {original_max:.6e}, 濾波後最大: {filtered_max:.6e}")
    
    return filtered_data

def check_signal_quality(tr, ref, threshold=0.2):
    """振幅比法 - 直接用振幅比判斷品質（原始資料）"""
    # 直接用振幅比作為品質指標
    amp_ratio = np.max(np.abs(tr.data)) / np.max(np.abs(ref))

    # 振幅比在合理範圍內就接受
    if AMP_RATIO_MIN < amp_ratio < AMP_RATIO_MAX:
        return True, amp_ratio
    return False, amp_ratio

def check_signal_quality_filtered(tr_data, ref_data, threshold=0.2):
    """振幅比法 - 直接用振幅比判斷品質（濾波後的資料）"""
    # 直接用振幅比作為品質指標
    amp_ratio = np.max(np.abs(tr_data)) / np.max(np.abs(ref_data))

    # 振幅比在合理範圍內就接受
    if AMP_RATIO_MIN < amp_ratio < AMP_RATIO_MAX:
        return True, amp_ratio
    return False, amp_ratio

def find_signal_start_direct(data, noise_threshold=NOISE_THRESHOLD, verbose=False, sampling_rate=None):
    """
    直接方法：先濾波再用第一個超出閾值的點來對齊
    
    Parameters:
    -----------
    data : array
        波形資料
    noise_threshold : float
        背景噪音閾值
    verbose : bool
        是否輸出詳細診斷資訊
    sampling_rate : float
        採樣率 (Hz)
    
    Returns:
    --------
    signal_start : int
        訊號起始點的索引
    """
    # 如果沒有提供採樣率，使用預設值
    if sampling_rate is None:
        sampling_rate = 4000.0
    
    # 先進行帶通濾波
    filtered_data = apply_bandpass_filter(data, sampling_rate, FILTER_LOW, FILTER_HIGH, FILTER_ORDER)
    
    max_amplitude = np.max(np.abs(filtered_data))
    
    if verbose:
        print(f"  原始最大振幅: {np.max(np.abs(data)):.6f}")
        print(f"  濾波後最大振幅: {max_amplitude:.6f}")
        print(f"  閾值: {noise_threshold:.6f}")
        print(f"  濾波器設定: {FILTER_LOW}-{FILTER_HIGH} Hz, 階數: {FILTER_ORDER}")
    
    # 在濾波後的資料中尋找第一個超出閾值的點
    signal_points = np.where(np.abs(filtered_data) > noise_threshold)[0]
    
    if len(signal_points) == 0:
        if verbose:
            print(f"  ❌ 濾波後沒有找到超出閾值的點")
        return None
    
    # 直接使用第一個超出閾值的點
    signal_start = signal_points[0]
    
    if verbose:
        print(f"  ✅ 濾波後找到第一個超出閾值的點: {signal_start}")
        print(f"  該點的濾波後振幅: {filtered_data[signal_start]:.6f}")
    
    return signal_start

def calculate_lag_by_amplitude(tr, ref, noise_threshold=NOISE_THRESHOLD, verbose=False):
    """
    使用振幅閾值方法計算時間延遲（先濾波）- 舊版本，保留相容性
    """
    if verbose:
        print(f"  使用直接方法檢測訊號起始點（先濾波）...")
    
    # 使用直接方法檢測訊號起始點（包含濾波）
    tr_signal_start = find_signal_start_direct(tr.data, noise_threshold, verbose=verbose, 
                                              sampling_rate=tr.stats.sampling_rate)
    ref_signal_start = find_signal_start_direct(ref, noise_threshold, verbose=verbose, 
                                               sampling_rate=tr.stats.sampling_rate)
    
    if tr_signal_start is None or ref_signal_start is None:
        if verbose:
            print("⚠️ 無法找到訊號起始點，使用相關性方法")
        # 回退到相關性方法
        corr = correlate(tr.data, ref, mode='full')
        shift = np.argmax(corr) - (len(ref) - 1)
        return shift
    
    # 計算時間延遲
    lag = tr_signal_start - ref_signal_start
    
    if verbose:
        print(f"  目標波形訊號起始: {tr_signal_start}")
        print(f"  參考波形訊號起始: {ref_signal_start}")
        print(f"  計算出的 lag: {lag}")
    
    return lag

def calculate_lag_by_amplitude_filtered(tr_data, ref_data, noise_threshold=NOISE_THRESHOLD, sampling_rate=None, verbose=False):
    """
    使用振幅閾值方法計算時間延遲（使用已經濾波過的資料）
    
    Parameters:
    -----------
    tr_data : array
        目標波形（已濾波）
    ref_data : array
        參考波形（已濾波）
    noise_threshold : float
        背景噪音閾值
    sampling_rate : float
        採樣率（用於 verbose 輸出）
    verbose : bool
        是否輸出詳細診斷資訊
    
    Returns:
    --------
    lag : int
        時間延遲（樣本數）
    """
    if verbose:
        print(f"  使用直接方法檢測訊號起始點（資料已濾波）...")
    
    # 直接在濾波後的資料中尋找第一個超出閾值的點
    tr_signal_points = np.where(np.abs(tr_data) > noise_threshold)[0]
    ref_signal_points = np.where(np.abs(ref_data) > noise_threshold)[0]
    
    if len(tr_signal_points) == 0 or len(ref_signal_points) == 0:
        if verbose:
            print("⚠️ 無法找到訊號起始點，使用相關性方法")
        # 回退到相關性方法
        corr = correlate(tr_data, ref_data, mode='full')
        shift = np.argmax(corr) - (len(ref_data) - 1)
        return shift
    
    tr_signal_start = tr_signal_points[0]
    ref_signal_start = ref_signal_points[0]
    
    # 計算時間延遲
    lag = tr_signal_start - ref_signal_start
    
    if verbose:
        print(f"  目標波形訊號起始: {tr_signal_start}")
        print(f"  參考波形訊號起始: {ref_signal_start}")
        print(f"  計算出的 lag: {lag}")
    
    return lag

def resolve_time_data_dir(time_dir):
    """
    解析實際存放 SAC 的資料夾。
    若 time_dir 根目錄無 .sac，自動進入唯一的子資料夾（例如 0.80_1.00）。
    """
    if not os.path.isdir(time_dir):
        return time_dir
    if any(f.endswith(".sac") for f in os.listdir(time_dir)):
        return time_dir
    subdirs = [
        d for d in os.listdir(time_dir)
        if os.path.isdir(os.path.join(time_dir, d)) and not d.startswith("stacked")
    ]
    for d in sorted(subdirs):
        candidate = os.path.join(time_dir, d)
        if any(f.endswith(".sac") for f in os.listdir(candidate)):
            return candidate
    if len(subdirs) == 1:
        return os.path.join(time_dir, subdirs[0])
    return time_dir


def glob_sac_files(time_dir):
    """取得時間區段資料夾內所有 SAC 檔案路徑（支援巢狀切割視窗子資料夾）。"""
    import glob
    data_dir = resolve_time_data_dir(time_dir)
    return sorted(glob.glob(os.path.join(data_dir, "*.sac")))


def find_channel_files(time_dir, channel_pattern):
    """
    在指定時間區段資料夾中尋找指定通道的檔案
    
    Parameters:
    -----------
    time_dir : str
        時間區段資料夾路徑
    channel_pattern : str
        通道名稱模式（如 "CH601"）
    
    Returns:
    --------
    channel_files : list
        找到的通道檔案路徑列表
    """
    channel_files = []
    data_dir = resolve_time_data_dir(time_dir)
    if os.path.exists(data_dir):
        for fname in os.listdir(data_dir):
            # 支援兩種格式：
            # 1. CH002.sac (直接格式)
            # 2. CH002_xxx.sac (帶底線後綴格式)
            if (fname == channel_pattern + ".sac" or 
                (fname.startswith(channel_pattern + "_") and fname.endswith(".sac"))):
                channel_files.append(os.path.join(data_dir, fname))
    return sorted(channel_files)

def get_all_channels_from_reference_line(base_dir, reference_line):
    """
    從參考測線中取得所有可用的通道名稱
    
    Parameters:
    -----------
    base_dir : str
        基礎資料夾路徑
    reference_line : str
        參考測線名稱
    
    Returns:
    --------
    channels : list
        通道名稱列表
    """
    reference_line_dir = os.path.join(base_dir, reference_line)
    channels = []
    
    if os.path.exists(reference_line_dir):
        # 掃描參考測線下的所有時間區段資料夾
        for time_folder in os.listdir(reference_line_dir):
            time_dir = os.path.join(reference_line_dir, time_folder)
            if os.path.isdir(time_dir) and not time_folder.startswith("stacked"):
                data_dir = resolve_time_data_dir(time_dir)
                for fname in os.listdir(data_dir):
                    if fname.endswith(".sac"):
                        # 使用統一的通道名稱提取函數
                        channel_name = extract_channel_name(fname)
                        if channel_name not in channels:
                            channels.append(channel_name)
    
    return sorted(channels)

def get_time_folders(line_dir):
    """
    取得測線下的所有時間區段資料夾

    包含 S1/S2 或 Shot1/Shot2 等時間區段資料夾
    排除 stacked 等輸出資料夾

    Parameters:
    -----------
    line_dir : str
        測線資料夾路徑

    Returns:
    --------
    time_folders : list
        時間區段資料夾列表
    """
    import re
    time_folders = []
    if os.path.exists(line_dir):
        for item in os.listdir(line_dir):
            item_path = os.path.join(line_dir, item)
            # S1/S2、Shot1/Shot2，或 Auto_cut 時間窗（如 0.90_1.00）
            if os.path.isdir(item_path) and not item.startswith("stacked") and (
                re.match(r'^(?:S|Shot)\d+$', item, re.IGNORECASE)
                or re.match(r'^\d+\.\d+_\d+\.\d+$', item)
            ):
                time_folders.append(item)
    return sorted(time_folders)

def get_line_directories(base_dir):
    # 回傳所有測線資料夾
    line_dirs = []
    if os.path.exists(base_dir):
        for item in os.listdir(base_dir):
            item_path = os.path.join(base_dir, item)
            if os.path.isdir(item_path) and not item.startswith("stacked"):
                line_dirs.append(item)
    return sorted(line_dirs)

def align_multiline_data(base_dir, reference_line, reference_channel, noise_threshold=NOISE_THRESHOLD):
    """
    多測線對齊處理 - 在同一個測線內找其他時間區段進行對齊比較
    
    Parameters:
    -----------
    base_dir : str
        基礎資料夾路徑
    reference_line : str
        參考測線名稱
    reference_channel : str
        參考通道名稱
    noise_threshold : float
        噪音閾值
    
    Returns:
    --------
    aligned_data : dict
        對齊後的資料 {line_name: {time_folder: {channel: aligned_trace_data}}}
    lags : dict
        各測線的 lag 值 {line_name: lag}
    accepted_lines : list
        被接受的測線名稱列表
    """
    print("=== 多測線對齊處理 ===")
    print(f"濾波器設定: {FILTER_LOW}-{FILTER_HIGH} Hz, 階數: {FILTER_ORDER} (使用 SOS 模式)")
    print(f"閾值設定: {noise_threshold}")
    print(f"參考通道: {reference_channel} (只用此通道計算時間延遲)")
    
    # 讀取參考測線的參考通道作為對齊基準
    ref_line_dir = os.path.join(base_dir, reference_line)
    ref_time_folders = get_time_folders(ref_line_dir)
    
    if len(ref_time_folders) == 0:
        print(f"❌ 錯誤：在參考測線 {reference_line} 中沒有找到時間區段資料夾")
        return {}, {}, []
    
    print(f"參考測線時間區段：{ref_time_folders}")

    # 使用設定檔指定的參考時間區段
    ref_time_folder = REFERENCE_TIME_FOLDER  # 使用全域常數
    ref_time_dir = os.path.join(ref_line_dir, ref_time_folder)
    ref_channel_files = find_channel_files(ref_time_dir, reference_channel)
    
    if len(ref_channel_files) == 0:
        print(f"❌ 錯誤：在參考測線 {reference_line}/{ref_time_folder} 中找不到通道 {reference_channel}")
        return {}, {}, []
    
    # 讀取參考波形並立即濾波
    ref_st = read(ref_channel_files[0])
    ref_trace = ref_st[0]
    
    # 檢查原始參考資料的數值範圍
    ref_original_max = np.max(np.abs(ref_trace.data))
    ref_original_min = np.min(ref_trace.data)
    print(f"參考波形原始資料範圍: 最小值={ref_original_min:.6e}, 最大值={np.max(ref_trace.data):.6e}, 最大絕對值={ref_original_max:.6e}")
    
    ref_data = apply_bandpass_filter(
        ref_trace.data,
        ref_trace.stats.sampling_rate,
        FILTER_LOW,
        FILTER_HIGH,
        FILTER_ORDER,
        verbose=True
    )
    
    ref_filtered_max = np.max(np.abs(ref_data))
    print(f"✅ 成功讀取並濾波參考波形：{ref_channel_files[0]}")
    print(f"   參考波形濾波後最大絕對值: {ref_filtered_max:.6e}")
    
    # 對齊處理
    aligned_data = {}
    lags = {}
    accepted_lines = []
    
    # 在同一個測線內找其他時間區段進行對齊比較
    other_time_folders = [tf for tf in ref_time_folders if tf != ref_time_folder]
    
    if len(other_time_folders) == 0:
        print(f"⚠️ 只有參考時間區段 {ref_time_folder}，無法進行對齊比較")
        print(f"   建議：如果要查看對齊效果，請確保有其他時間區段資料")
        return {}, {}, []
    
    print(f"其他時間區段：{other_time_folders}")
    
    # 處理每個時間區段
    for time_folder in ref_time_folders:
        print(f"\n--- 處理時間區段 {time_folder} ---")
        
        time_dir = os.path.join(ref_line_dir, time_folder)
        line_channel_files = find_channel_files(time_dir, reference_channel)
        
        if len(line_channel_files) == 0:
            print(f"❌ 時間區段 {time_folder} 中找不到參考通道 {reference_channel}")
            continue
        
        # 讀取該時間區段的參考通道並立即濾波
        try:
            st = read(line_channel_files[0])
            line_trace = st[0]
            
            # 立即對波形進行濾波
            filtered_line_data = apply_bandpass_filter(
                line_trace.data,
                line_trace.stats.sampling_rate,
                FILTER_LOW,
                FILTER_HIGH,
                FILTER_ORDER
            )
            
            # 品質檢查（使用濾波後的資料）
            quality_ok, amp_ratio = check_signal_quality_filtered(filtered_line_data, ref_data, threshold=0.2)
            
            if quality_ok:
                # 只用參考通道計算 lag（使用濾波後的資料）
                print(f"  使用參考通道 {reference_channel} 計算時間延遲（濾波後）...")
                lag = calculate_lag_by_amplitude_filtered(filtered_line_data, ref_data, 
                                                         noise_threshold=noise_threshold, 
                                                         sampling_rate=line_trace.stats.sampling_rate,
                                                         verbose=True)
                
                # 記錄 lag
                lags[time_folder] = lag
                
                # 所有時間區段都加入疊加（包括參考時間區段）
                accepted_lines.append(time_folder)
                if time_folder == ref_time_folder:
                    print(f"✅ 參考時間區段 {time_folder} (lag = {lag}) - 參與疊加")
                else:
                    print(f"✅ 時間區段 {time_folder} accepted: Amp Ratio = {amp_ratio:.3f}, lag = {lag}")
                print(f"  將使用此 lag 對齊該時間區段的所有通道")
                
                # 繪製參考通道的對齊詳細圖（包括參考時間區段）
                if SHOW_SINGLE_CHANNEL_PLOT:
                    if time_folder == ref_time_folder:
                        print(f"  繪製 {reference_channel} 對齊詳細圖 (參考時間區段與自己比較)...")
                        # 參考時間區段與自己比較，lag = 0
                        # 創建臨時的 trace 物件用於繪圖（使用濾波後的資料）
                        line_trace_filtered = line_trace.copy()
                        line_trace_filtered.data = filtered_line_data
                        ref_trace_filtered = ref_trace.copy()
                        ref_trace_filtered.data = ref_data
                        plot_single_channel_alignment(line_trace_filtered, ref_trace_filtered, 0, reference_channel, noise_threshold)
                    else:
                        print(f"  繪製 {reference_channel} 對齊詳細圖...")
                        # 創建臨時的 trace 物件用於繪圖（使用濾波後的資料）
                        line_trace_filtered = line_trace.copy()
                        line_trace_filtered.data = filtered_line_data
                        ref_trace_filtered = ref_trace.copy()
                        ref_trace_filtered.data = ref_data
                        plot_single_channel_alignment(line_trace_filtered, ref_trace_filtered, lag, reference_channel, noise_threshold)
                else:
                    print(f"  跳過 {reference_channel} 對齊詳細圖 (SHOW_SINGLE_CHANNEL_PLOT = False)")
                
                # 對齊該時間區段的所有通道（使用相同的 lag）
                aligned_data[time_folder] = {}
                all_channels = get_all_channels_from_reference_line(base_dir, reference_line)
                
                for channel in all_channels:
                    channel_files = find_channel_files(time_dir, channel)
                    if len(channel_files) > 0:
                        try:
                            st_ch = read(channel_files[0])
                            channel_trace = st_ch[0]
                            
                            # 立即對波形進行濾波
                            filtered_channel_data = apply_bandpass_filter(
                                channel_trace.data,
                                channel_trace.stats.sampling_rate,
                                FILTER_LOW,
                                FILTER_HIGH,
                                FILTER_ORDER
                            )
                            
                            # 對濾波後的資料進行對齊
                            aligned_channel_data = shift_with_fill(filtered_channel_data, -lag)
                            
                            # 保存濾波後的對齊資料
                            aligned_data[time_folder][channel] = aligned_channel_data
                            
                            if channel == reference_channel:
                                print(f"    ✅ 濾波並對齊通道 {channel} (參考通道)")
                            else:
                                print(f"    ✅ 濾波並對齊通道 {channel} (使用相同 lag)")
                            
                        except Exception as e:
                            print(f"⚠️ 讀取時間區段 {time_folder} 通道 {channel} 失敗：{e}")
                            continue
                    else:
                        print(f"⚠️ 時間區段 {time_folder} 中找不到通道 {channel}")
                
            else:
                print(f"❌ 時間區段 {time_folder} rejected: Amp Ratio = {amp_ratio:.3f}")
                
        except Exception as e:
            print(f"❌ 讀取時間區段 {time_folder} 失敗：{e}")
            continue
    
    return aligned_data, lags, accepted_lines

def stack_multiline_channels(aligned_data, accepted_lines, channels):
    """
    跨時間區段堆疊處理（使用 NaN 忽略）
    注意：疊加的資料已經過濾波處理
    
    Parameters:
    -----------
    aligned_data : dict
        對齊並濾波後的資料 {time_folder: {channel: aligned_filtered_trace_data}}
    accepted_lines : list
        被接受的時間區段列表
    channels : list
        通道列表
    
    Returns:
    --------
    stacked_results : dict
        堆疊結果 {channel: stacked_data}（濾波後的疊加結果）
    """
    print(f"\n=== 跨時間區段堆疊處理（使用 NaN 忽略） ===")
    print(f"注意：疊加的資料已進行濾波處理 ({FILTER_LOW}-{FILTER_HIGH} Hz)")
    print(f"參與堆疊的時間區段：{accepted_lines}")
    print(f"處理通道數量：{len(channels)}")
    
    stacked_results = {}
    
    for channel in channels:
        # 收集該通道的所有對齊波形（從所有時間區段）
        channel_traces = []
        valid_sources = []
        
        for time_folder in accepted_lines:
            if time_folder in aligned_data:
                if channel in aligned_data[time_folder]:
                    channel_traces.append(aligned_data[time_folder][channel])
                    valid_sources.append(f"{time_folder}")
        
        if len(channel_traces) == 0:
            print(f"⚠️ 通道 {channel} 沒有有效的對齊資料")
            continue
        
        # 確保所有波形長度一致（取最短長度）
        trace_lengths = [len(trace) for trace in channel_traces]
        min_length = min(trace_lengths)
        max_length = max(trace_lengths)

        # 診斷資訊：顯示長度範圍
        print(f"  通道 {channel} 波形長度: 最短={min_length} ({min_length/4000.0:.3f}秒), 最長={max_length} ({max_length/4000.0:.3f}秒)")
        if max_length - min_length > 100:
            print(f"    ⚠️ 警告：波形長度差異較大 ({max_length - min_length} 個樣本)")
            # 顯示每個來源的長度
            for i, (source, length) in enumerate(zip(valid_sources, trace_lengths)):
                print(f"      {source}: {length} 樣本 ({length/4000.0:.3f}秒)")

        aligned_traces = []
        for trace in channel_traces:
            if len(trace) >= min_length:
                aligned_traces.append(trace[:min_length])
        
        if len(aligned_traces) == 0:
            print(f"⚠️ 通道 {channel} 沒有有效的對齊資料（長度問題）")
            continue
        
        # 檢查疊加前的振幅範圍
        trace_maxes = [np.max(np.abs(trace)) for trace in aligned_traces]
        trace_mins = [np.min(trace) for trace in aligned_traces]
        trace_maxes_max = [np.max(trace) for trace in aligned_traces]
        print(f"  疊加前振幅範圍檢查:")
        print(f"    最小值範圍: {np.min(trace_mins):.6e} ~ {np.max(trace_mins):.6e}")
        print(f"    最大值範圍: {np.min(trace_maxes_max):.6e} ~ {np.max(trace_maxes_max):.6e}")
        print(f"    最大絕對值範圍: {np.min(trace_maxes):.6e} ~ {np.max(trace_maxes):.6e}")
        
        # 檢查是否有異常大的數值
        if np.max(trace_maxes) > MAX_AMPLITUDE_THRESHOLD:
            print(f"    ⚠️ 警告：疊加前發現異常大的數值！最大絕對值: {np.max(trace_maxes):.6e}")
            print(f"    建議檢查濾波器設定或原始資料")
        
        # 使用對應填補策略進行堆疊
        if FILL_MODE == "nan":
            stacked_trace = np.nanmean(aligned_traces, axis=0)
        else:
            stacked_trace = np.mean(aligned_traces, axis=0)
        
        # 檢查疊加後的振幅範圍
        stacked_max = np.max(np.abs(stacked_trace))
        stacked_min = np.min(stacked_trace)
        stacked_max_val = np.max(stacked_trace)
        print(f"  疊加後振幅範圍:")
        print(f"    最小值: {stacked_min:.6e}, 最大值: {stacked_max_val:.6e}, 最大絕對值: {stacked_max:.6e}")
        
        # 如果疊加後數值異常，發出警告
        if stacked_max > MAX_AMPLITUDE_THRESHOLD:
            print(f"    ⚠️ 警告：疊加後數值異常大！最大絕對值: {stacked_max:.6e}")
            print(f"    建議檢查原始資料或濾波器設定")
        
        stacked_results[channel] = stacked_trace
        
        # 檢查有效資料點數
        if FILL_MODE == "nan":
            valid_counts = np.sum(~np.isnan(aligned_traces), axis=0)
        else:
            valid_counts = np.full(aligned_traces[0].shape, len(aligned_traces))
        min_valid = np.min(valid_counts)
        max_valid = np.max(valid_counts)
        print(f"通道 {channel}: 有效資料點數範圍 {min_valid}-{max_valid}")
    
    return stacked_results

def stack_raw_channels(base_dir, reference_line, accepted_lines, lags, channels):
    """
    用已算好的 lags 對齊原始（無濾波）資料後疊加。
    只做 demean + detrend，不做帶通濾波。
    """
    from scipy.signal import detrend as sp_detrend
    line_dir = os.path.join(base_dir, reference_line)
    stacked_results = {}

    for channel in channels:
        channel_traces = []
        for time_folder in accepted_lines:
            time_dir = os.path.join(line_dir, time_folder)
            ch_files = find_channel_files(time_dir, channel)
            if not ch_files:
                continue
            try:
                tr = read(ch_files[0])[0]
                raw = tr.data.astype(np.float64)
                raw = raw - np.mean(raw)
                raw = sp_detrend(raw)
                lag = lags.get(time_folder, 0)
                raw = shift_with_fill(raw, -lag)
                channel_traces.append(raw)
            except Exception as e:
                print(f"  警告：讀取 {time_folder}/{channel} 失敗：{e}")

        if not channel_traces:
            continue
        min_len = min(len(d) for d in channel_traces)
        stacked = np.mean([d[:min_len] for d in channel_traces], axis=0)
        stacked_results[channel] = stacked
        print(f"  Raw stack {channel}: {len(channel_traces)} shots")

    return stacked_results


def _write_sac_files(stacked_results, output_dir, base_dir, reference_line, sampling_rate=None):
    """將疊加結果寫出為 SAC 檔案。"""
    from obspy import Trace, UTCDateTime

    if sampling_rate is None:
        sampling_rate = 4000.0

    os.makedirs(output_dir, exist_ok=True)
    print(f"  輸出至：{output_dir}")

    for ch, data in stacked_results.items():
        sac_path = os.path.join(output_dir, f"{ch}.sac")
        tr = Trace()
        tr.data = data
        tr.stats.sampling_rate = sampling_rate
        tr.stats.starttime = UTCDateTime("2024-01-01T00:00:00.000000Z")
        tr.stats.station = "STACK"
        tr.stats.channel = ch
        tr.stats.network = "XX"
        tr.write(sac_path, format="SAC")
        print(f"    {ch}.sac")


def plot_alignment_results(aligned_data, reference_data, lags, accepted_lines, reference_channel, sampling_rate=4000.0):
    """繪製對齊結果"""
    print("=== 對齊結果視覺化 ===")
    
    # 計算子圖數量
    n_lines = len(accepted_lines)
    if n_lines == 0:
        print("❌ 沒有可視覺化的對齊資料")
        return
    
    # 創建子圖
    fig, axes = plt.subplots(n_lines, 1, figsize=(12, 2*n_lines))
    if n_lines == 1:
        axes = [axes]
    
    # 繪製每個測線的對齊結果
    for i, line_name in enumerate(accepted_lines):
        ax = axes[i]
        
        # 原始波形
        original_data = aligned_data[line_name]['original']
        time_original = np.arange(len(original_data)) / sampling_rate
        
        # 對齊後波形
        aligned_waveform = aligned_data[line_name]['aligned']
        time_aligned = np.arange(len(aligned_waveform)) / sampling_rate
        
        # 參考波形
        time_ref = np.arange(len(reference_data)) / sampling_rate
        
        # 繪製波形
        ax.plot(time_original, original_data, 'gray', alpha=0.7, label='原始波形')
        ax.plot(time_aligned, aligned_waveform, 'blue', label='對齊後波形')
        ax.plot(time_ref, reference_data, 'red', linewidth=2, label='參考波形')
        
        # 設定標題和標籤
        lag_samples = lags[line_name]
        lag_time = lag_samples / sampling_rate
        ax.set_title(f'測線 {line_name} - Lag: {lag_samples} 樣本 ({lag_time:.3f}s)')
        ax.set_xlabel('時間 (秒)')
        ax.set_ylabel('振幅')
        ax.legend()
        ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.show()

def plot_stack_results(stacked_data, reference_data, accepted_lines, reference_channel, sampling_rate=4000.0):
    """繪製堆疊結果"""
    print("=== 堆疊結果視覺化 ===")
    
    # 創建圖表
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 8))
    
    # 時間軸
    time = np.arange(len(stacked_data)) / sampling_rate
    
    # 上半部分：堆疊結果與參考波形比較
    ax1.plot(time, stacked_data, 'blue', linewidth=2, label='堆疊結果')
    ax1.plot(time, reference_data, 'red', linewidth=2, label='參考波形')
    ax1.set_title(f'堆疊結果 vs 參考波形 ({reference_channel})')
    ax1.set_xlabel('時間 (秒)')
    ax1.set_ylabel('振幅')
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    
    # 下半部分：參與堆疊的測線數量
    ax2.bar(range(len(accepted_lines)), [1]*len(accepted_lines), 
             color='green', alpha=0.7)
    ax2.set_title('參與堆疊的測線')
    ax2.set_xlabel('測線索引')
    ax2.set_ylabel('參與狀態')
    ax2.set_xticks(range(len(accepted_lines)))
    ax2.set_xticklabels(accepted_lines, rotation=45)
    ax2.set_ylim(0, 1.5)
    
    plt.tight_layout()
    plt.show()

# ========== Wiggle 疊圖功能 ========== #
def plot_wiggle_comparison(ref_dir, target_dir):
    import glob
    from obspy import read
    import matplotlib.pyplot as plt
    import numpy as np
    import os
    # 讀取參考資料夾
    ref_files = sorted(glob.glob(os.path.join(ref_dir, '*.sac')))
    ref_traces = {}
    for f in ref_files:
        st = read(f)
        tr = st[0]
        ch = os.path.basename(f).split('_')[0]  # 取 CH601 這種通道名
        ref_traces[ch] = tr
    # 依通道排序
    channels = sorted(ref_traces.keys())
    # 讀取目標資料夾
    target_files = {os.path.basename(f).split('_')[0]: f for f in glob.glob(os.path.join(target_dir, '*.sac'))}
    # 準備畫圖
    fig, ax = plt.subplots(figsize=(10, len(channels) * 0.4))
    for i, ch in enumerate(channels):
        if ch not in target_files:
            continue
        # 參考 trace
        ref_tr = ref_traces[ch]
        t = np.arange(ref_tr.stats.npts) / ref_tr.stats.sampling_rate
        offset = i
        ax.plot(t, ref_tr.data / np.max(np.abs(ref_tr.data)) + offset, color='r', alpha=0.5, lw=1)
        # 目標 trace
        st = read(target_files[ch])
        tr = st[0]
        ax.plot(t, tr.data / np.max(np.abs(tr.data)) + offset, color='b', lw=1)
    ax.set_yticks(range(len(channels)))
    ax.set_yticklabels(channels)
    ax.set_ylabel('通道')
    ax.set_xlabel('時間 (秒)')
    ax.set_title(f'Wiggle 疊圖\n參考: {os.path.basename(ref_dir)}  目標: {os.path.basename(target_dir)}')
    plt.tight_layout()
    plt.show()

def plot_wiggle_alignment_comparison(target_dir, ref_dir, lag, sampling_rate=None):
    import glob
    from obspy import read
    import matplotlib.pyplot as plt
    import numpy as np
    import os
    # 讀取參考資料夾
    ref_files = sorted(glob.glob(os.path.join(ref_dir, '*.sac')))
    ref_traces = {}
    for f in ref_files:
        st = read(f)
        tr = st[0]
        ch = os.path.basename(f).split('_')[0]
        ref_traces[ch] = tr
        # 如果沒有提供採樣率，從第一個trace中取得
        if sampling_rate is None:
            sampling_rate = tr.stats.sampling_rate
    # 讀取目標資料夾
    target_files = sorted(glob.glob(os.path.join(target_dir, '*.sac')))
    target_traces = {}
    for f in target_files:
        st = read(f)
        tr = st[0]
        ch = os.path.basename(f).split('_')[0]
        target_traces[ch] = tr
    # 取交集通道並排序（CH601開始）
    channels = sorted(set(ref_traces.keys()) & set(target_traces.keys()), key=lambda x: int(x.replace('CH','')))
    fig, axes = plt.subplots(1, 2, figsize=(16, len(channels) * 0.4), sharey=True)
    for i, ch in enumerate(channels):
        t = np.arange(target_traces[ch].stats.npts) / target_traces[ch].stats.sampling_rate
        offset = i
        # 左圖：原始
        axes[0].plot(t, target_traces[ch].data / np.max(np.abs(target_traces[ch].data)) + offset, color='b', lw=1)
        axes[0].plot(t, ref_traces[ch].data / np.max(np.abs(ref_traces[ch].data)) + offset, color='r', alpha=0.5, lw=1)
        # 右圖：對齊後
        aligned = shift_with_fill(target_traces[ch].data, -lag)
        axes[1].plot(t, aligned / np.max(np.abs(aligned)) + offset, color='b', lw=1)
        axes[1].plot(t, ref_traces[ch].data / np.max(np.abs(ref_traces[ch].data)) + offset, color='r', alpha=0.5, lw=1)
    axes[0].set_title('對齊前')
    axes[1].set_title('對齊後')
    for ax in axes:
        ax.set_yticks(range(len(channels)))
        ax.set_yticklabels(channels)
        ax.set_ylabel('通道')
        ax.set_xlabel('時間 (秒)')
    plt.tight_layout()
    plt.show()

def plot_single_channel_alignment(target_trace, ref_trace, lag, channel_name, noise_threshold=NOISE_THRESHOLD, is_filtered=True):
    """
    繪製單通道對齊的詳細比較圖

    Parameters:
    -----------
    target_trace : obspy.Trace
        目標波形
    ref_trace : obspy.Trace
        參考波形
    lag : int
        計算出的時間延遲
    channel_name : str
        通道名稱
    noise_threshold : float
        噪音閾值
    is_filtered : bool
        資料是否已經過濾波處理 (預設 True,避免重複濾波)
    """
    import matplotlib.pyplot as plt
    import numpy as np

    # 準備資料
    target_data = target_trace.data
    ref_data = ref_trace.data
    sampling_rate = target_trace.stats.sampling_rate
    
    # 長度處理：繪圖時避免截短
    if PLOT_LENGTH_POLICY == "pad_to_max":
        max_length = max(len(target_data), len(ref_data))
        target_data = pad_to_length(target_data, max_length)
        ref_data = pad_to_length(ref_data, max_length)
    else:
        # 以最短長度裁齊（原行為）
        min_length = min(len(target_data), len(ref_data))
        target_data = target_data[:min_length]
        ref_data = ref_data[:min_length]
    
    # 對齊後的目標資料（使用 shift_with_fill 避免循環平移）
    if lag != 0:
        aligned_target_data = shift_with_fill(target_data, -lag)
    else:
        aligned_target_data = target_data.copy()

    # 濾波後的資料（用於檢測）
    # 避免重複濾波：如果資料已經過濾波,直接使用
    if is_filtered:
        filtered_target = target_data
        filtered_ref = ref_data
    else:
        filtered_target = apply_bandpass_filter(target_data, sampling_rate, FILTER_LOW, FILTER_HIGH, FILTER_ORDER)
        filtered_ref = apply_bandpass_filter(ref_data, sampling_rate, FILTER_LOW, FILTER_HIGH, FILTER_ORDER)

    # 對齊後的濾波資料
    if lag != 0:
        aligned_filtered_target = shift_with_fill(filtered_target, -lag)
    else:
        aligned_filtered_target = filtered_target.copy()
    
    # 時間軸
    time = np.arange(len(target_data)) / sampling_rate
    
    # 創建 2x2 子圖
    fig, axes = plt.subplots(2, 2, figsize=(16, 10))
    
    # 左上：原始波形比較
    axes[0, 0].plot(time, target_data, 'blue', linewidth=1, label='目標波形')
    axes[0, 0].plot(time, ref_data, 'red', linewidth=1, label='參考波形')
    axes[0, 0].set_title(f'{channel_name} - 原始波形比較')
    axes[0, 0].set_xlabel('時間 (秒)')
    axes[0, 0].set_ylabel('振幅')
    axes[0, 0].legend()
    axes[0, 0].grid(True, alpha=0.3)
    
    # 右上：對齊後波形比較
    axes[0, 1].plot(time, aligned_target_data, 'blue', linewidth=1, label='對齊後目標波形')
    axes[0, 1].plot(time, ref_data, 'red', linewidth=1, label='參考波形')
    axes[0, 1].set_title(f'{channel_name} - 對齊後波形比較 (lag = {lag})')
    axes[0, 1].set_xlabel('時間 (秒)')
    axes[0, 1].set_ylabel('振幅')
    axes[0, 1].legend()
    axes[0, 1].grid(True, alpha=0.3)
    
    # 左下：濾波後波形比較（用於檢測）
    axes[1, 0].plot(time, filtered_target, 'blue', linewidth=1, label='濾波後目標波形')
    axes[1, 0].plot(time, filtered_ref, 'red', linewidth=1, label='濾波後參考波形')
    axes[1, 0].axhline(y=noise_threshold, color='green', linestyle='--', alpha=0.7, label=f'閾值: {noise_threshold:.6f}')
    axes[1, 0].axhline(y=-noise_threshold, color='green', linestyle='--', alpha=0.7)
    axes[1, 0].set_title(f'{channel_name} - 濾波後波形比較 (用於檢測)')
    axes[1, 0].set_xlabel('時間 (秒)')
    axes[1, 0].set_ylabel('振幅')
    axes[1, 0].legend()
    axes[1, 0].grid(True, alpha=0.3)
    
    # 右下：濾波後對齊波形圖
    axes[1, 1].plot(time, aligned_filtered_target, 'blue', linewidth=1, label='對齊後濾波目標波形')
    axes[1, 1].plot(time, filtered_ref, 'red', linewidth=1, label='濾波後參考波形')
    axes[1, 1].set_title(f'{channel_name} - 濾波後對齊波形')
    axes[1, 1].set_xlabel('時間 (秒)')
    axes[1, 1].set_ylabel('振幅')
    axes[1, 1].legend()
    axes[1, 1].grid(True, alpha=0.3)
    
    # 添加濾波器資訊
    filter_status = "資料已濾波" if is_filtered else "顯示原始+濾波資料"
    fig.suptitle(f'{channel_name} 對齊詳細分析 ({filter_status})\n濾波器: {FILTER_LOW}-{FILTER_HIGH} Hz, 階數: {FILTER_ORDER}', fontsize=14)
    
    plt.tight_layout()
    plt.show()

def plot_all_folder_reference_channel_alignment(base_dir, reference_line, reference_channel, reference_time_folder, lags, noise_threshold=NOISE_THRESHOLD):
    """
    將每個資料夾的參考通道對齊結果畫在同一張圖中
    
    Parameters:
    -----------
    base_dir : str
        基礎資料夾路徑
    reference_line : str
        參考測線名稱
    reference_channel : str
        參考通道名稱
    reference_time_folder : str
        參考時間區段資料夾名稱
    lags : dict
        各資料夾的 lag 值 {time_folder: lag}
    noise_threshold : float
        噪音閾值
    """
    import matplotlib.pyplot as plt
    import numpy as np
    import os
    import glob
    from obspy import read
    
    # 取得所有時間區段資料夾
    line_dir = os.path.join(base_dir, reference_line)
    all_time_folders = [d for d in os.listdir(line_dir) if os.path.isdir(os.path.join(line_dir, d)) and not d.startswith("stacked")]
    all_time_folders = sorted(all_time_folders)
    
    # 讀取參考資料夾的參考通道作為基準
    ref_time_dir = os.path.join(line_dir, reference_time_folder)
    ref_channel_files = find_channel_files(ref_time_dir, reference_channel)
    
    if len(ref_channel_files) == 0:
        print(f"❌ 找不到參考資料夾 {reference_time_folder} 中的 {reference_channel}")
        return
    
    ref_st = read(ref_channel_files[0])
    ref_trace = ref_st[0]
    ref_data = ref_trace.data
    sampling_rate = ref_trace.stats.sampling_rate
    
    # 收集所有資料夾的參考通道資料
    folder_data = {}
    folder_lags = {}
    
    for time_folder in all_time_folders:
        time_dir = os.path.join(line_dir, time_folder)
        channel_files = find_channel_files(time_dir, reference_channel)
        
        if len(channel_files) > 0:
            try:
                st = read(channel_files[0])
                trace = st[0]
                
                # 使用對應的 lag 進行對齊
                lag = lags.get(time_folder, 0)
                aligned_data = shift_with_fill(trace.data, -lag)
                
                folder_data[time_folder] = aligned_data
                folder_lags[time_folder] = lag
                
            except Exception as e:
                print(f"⚠️ 讀取資料夾 {time_folder} 的 {reference_channel} 失敗：{e}")
                continue
    
    if len(folder_data) == 0:
        print("❌ 沒有找到任何有效的資料夾資料")
        return
    
    # 繪製圖表 - 創建 2x1 子圖（原始波形 + 濾波波形）
    folders = sorted(folder_data.keys())
    fig, axes = plt.subplots(2, 1, figsize=(14, 12))
    
    print(f"🎨 繪製所有資料夾的 {reference_channel} 對齊結果（共 {len(folders)} 個資料夾）")
    
    # 計算最小長度
    all_data_lengths = [len(data) for data in folder_data.values()] + [len(ref_data)]
    min_len = min(all_data_lengths)
    t = np.arange(min_len) / sampling_rate
    
    # 準備濾波後的資料
    ref_data_filtered = apply_bandpass_filter(ref_data, sampling_rate, FILTER_LOW, FILTER_HIGH, FILTER_ORDER)
    folder_data_filtered = {}
    for folder, data in folder_data.items():
        folder_data_filtered[folder] = apply_bandpass_filter(data, sampling_rate, FILTER_LOW, FILTER_HIGH, FILTER_ORDER)
    
    # 準備灰色色彩（深淺不同）
    gray_colors = plt.cm.Greys(np.linspace(0.3, 0.8, len(folders)))
    
    # 上半部分：原始波形
    ax1 = axes[0]
    ref_data_norm = ref_data[:min_len] / np.max(np.abs(ref_data[:min_len]))
    ax1.plot(t, ref_data_norm, color='r', lw=1, alpha=0.8, label='參考波形')
    
    for i, folder in enumerate(folders):
        target_data = folder_data[folder]
        lag = folder_lags[folder]
        
        # 正規化振幅
        target_data_norm = target_data[:min_len] / np.max(np.abs(target_data[:min_len]))
        
        # 繪製對齊後的波形
        ax1.plot(t, target_data_norm, color=gray_colors[i], lw=1, alpha=0.7, 
                label=f'{folder} (lag={lag})' if i < 10 else "")
    
    ax1.set_xlabel("時間 (秒)")
    ax1.set_ylabel("正規化振幅")
    ax1.set_title(f"所有資料夾的 {reference_channel} 對齊結果總覽 - 原始波形")
    ax1.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
    ax1.grid(True, alpha=0.3)
    
    # 下半部分：濾波後波形
    ax2 = axes[1]
    ref_data_filtered_norm = ref_data_filtered[:min_len] / np.max(np.abs(ref_data_filtered[:min_len]))
    ax2.plot(t, ref_data_filtered_norm, color='r', lw=1, alpha=0.8, label='參考波形（濾波後）')
    
    for i, folder in enumerate(folders):
        target_data_filtered = folder_data_filtered[folder]
        lag = folder_lags[folder]
        
        # 正規化振幅
        target_data_filtered_norm = target_data_filtered[:min_len] / np.max(np.abs(target_data_filtered[:min_len]))
        
        # 繪製對齊後的濾波波形
        ax2.plot(t, target_data_filtered_norm, color=gray_colors[i], lw=1, alpha=0.7, 
                label=f'{folder} (lag={lag})' if i < 10 else "")
    
    ax2.set_xlabel("時間 (秒)")
    ax2.set_ylabel("正規化振幅")
    ax2.set_title(f"所有資料夾的 {reference_channel} 對齊結果總覽 - 濾波後波形 ({FILTER_LOW}-{FILTER_HIGH} Hz)")
    ax2.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
    ax2.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.show()

def plot_wiggle_alignment_comparison_multich(target_dir, ref_dir, noise_threshold=NOISE_THRESHOLD, show_plot=True):
    import glob
    from obspy import read
    import matplotlib.pyplot as plt
    import numpy as np
    import os
    # 使用全域 config 常數 (避免重複讀取檔案)
    reference_time_folder = REFERENCE_TIME_FOLDER
    base_dir = BASE_DIR
    reference_line = REFERENCE_LINE
    reference_channel = REFERENCE_CHANNEL  # 使用 config 中的參考通道
    # base 路徑自動化
    base = os.path.join(base_dir, reference_line)
    # 讀取參考資料夾並立即濾波
    ref_files = glob_sac_files(ref_dir)
    ref_traces = {}
    ref_traces_filtered = {}
    for f in ref_files:
        st = read(f)
        tr = st[0]
        # 使用統一的通道名稱提取函數
        ch = extract_channel_name(f)
        ref_traces[ch] = tr
        # 立即濾波
        filtered_data = apply_bandpass_filter(
            tr.data,
            tr.stats.sampling_rate,
            FILTER_LOW,
            FILTER_HIGH,
            FILTER_ORDER
        )
        ref_traces_filtered[ch] = filtered_data
    # 讀取目標資料夾並立即濾波
    target_files = glob_sac_files(target_dir)
    target_traces = {}
    target_traces_filtered = {}
    for f in target_files:
        st = read(f)
        tr = st[0]
        # 使用統一的通道名稱提取函數
        ch = extract_channel_name(f)
        target_traces[ch] = tr
        # 立即濾波
        filtered_data = apply_bandpass_filter(
            tr.data,
            tr.stats.sampling_rate,
            FILTER_LOW,
            FILTER_HIGH,
            FILTER_ORDER
        )
        target_traces_filtered[ch] = filtered_data
    # 取交集通道並排序（CH601開始）
    channels = sorted(set(ref_traces.keys()) & set(target_traces.keys()), key=lambda x: int(x.replace('CH','')))
    # 精簡輸出
    print(f"\n[對齊] 目標: {os.path.basename(target_dir)} 參考: {os.path.basename(ref_dir)} 共同通道數: {len(channels)}")
    lags = {}
    aligned_dict = {}
    # 只用參考通道計算 lag（使用濾波後的資料）
    if reference_channel in channels:
        ref_lag = calculate_lag_by_amplitude_filtered(
            target_traces_filtered[reference_channel], 
            ref_traces_filtered[reference_channel], 
            noise_threshold=noise_threshold,
            sampling_rate=target_traces[reference_channel].stats.sampling_rate
        )
        print(f"  {reference_channel} lag: {ref_lag} (使用濾波後資料)")
        
        # 繪製參考通道的對齊詳細圖
        if show_plot and SHOW_SINGLE_CHANNEL_PLOT:
            print(f"  繪製 {reference_channel} 對齊詳細圖...")
            # 創建臨時的 trace 物件用於繪圖（使用濾波後的資料）
            target_trace_filtered = target_traces[reference_channel].copy()
            target_trace_filtered.data = target_traces_filtered[reference_channel]
            ref_trace_filtered = ref_traces[reference_channel].copy()
            ref_trace_filtered.data = ref_traces_filtered[reference_channel]
            plot_single_channel_alignment(target_trace_filtered, ref_trace_filtered, 
                                        ref_lag, reference_channel, noise_threshold)
        elif show_plot and not SHOW_SINGLE_CHANNEL_PLOT:
            print(f"  跳過 {reference_channel} 對齊詳細圖 (SHOW_SINGLE_CHANNEL_PLOT = False)")
        
        # 所有通道都用同一個 lag（使用濾波後的資料）
        for ch in channels:
            lags[ch] = ref_lag
            aligned_dict[ch] = shift_with_fill(target_traces_filtered[ch], -ref_lag)
    else:
        print(f"  ⚠️ 找不到參考通道 {reference_channel}，無法計算 lag，全部不對齊")
        for ch in channels:
            lags[ch] = 0
            aligned_dict[ch] = target_traces_filtered[ch]
    # 標準化：用該資料夾所有通道的最大值（畫圖前再做，使用濾波後的資料）
    target_max = max(np.max(np.abs(data)) for data in target_traces_filtered.values())
    target_traces_filtered_norm = {ch: data / target_max if target_max != 0 else data 
                                   for ch, data in target_traces_filtered.items()}
    aligned_dict_norm = {ch: data / target_max if target_max != 0 else data 
                        for ch, data in aligned_dict.items()}
    ref_max = max(np.max(np.abs(data)) for data in ref_traces_filtered.values())
    ref_traces_filtered_norm = {ch: data / ref_max if ref_max != 0 else data 
                                for ch, data in ref_traces_filtered.items()}
    fig, axes = plt.subplots(1, 3, figsize=(18, len(channels) * 0.3), sharey=True)
    # 反轉順序，讓CH601在最上面
    channels_reversed = channels[::-1]
    for i, ch in enumerate(channels_reversed):
        # 取濾波後的資料
        target_data = target_traces_filtered_norm[ch]
        ref_data = ref_traces_filtered_norm[ch]
        aligned_data = aligned_dict_norm[ch]
        sr = target_traces[ch].stats.sampling_rate

        # 依策略決定繪圖長度
        if PLOT_LENGTH_POLICY == "pad_to_max":
            max_len = max(len(target_data), len(ref_data))
            td = pad_to_length(target_data, max_len)
            rd = pad_to_length(ref_data, max_len)
            t = np.arange(max_len) / sr
            aligned_data = pad_to_length(aligned_data, max_len)
        else:
            min_len = min(len(target_data), len(ref_data))
            td = target_data[:min_len]
            rd = ref_data[:min_len]
            t = np.arange(min_len) / sr
            aligned_data = aligned_data[:min_len]

        offset = i
        # 左圖：原始
        if USE_VARIABLE_AREA:
            # Variable area 顯示：填充到零線
            axes[0].fill_between(t, offset, td + offset, where=(td >= 0), 
                               color='k', alpha=0.3, interpolate=True)
            axes[0].fill_between(t, offset, td + offset, where=(td < 0), 
                               color='k', alpha=0.1, interpolate=True)
            axes[0].plot(t, td + offset, color='k', alpha=0.7, lw=0.5)
            axes[0].fill_between(t, offset, rd + offset, where=(rd >= 0), 
                               color='r', alpha=0.2, interpolate=True)
            axes[0].plot(t, rd + offset, color='r', alpha=0.5, lw=0.5)
        else:
            # 原始線條顯示
            axes[0].plot(t, td + offset, color='k', alpha=0.7, lw=1)
            axes[0].plot(t, rd + offset, color='r', alpha=0.5, lw=1)
        
        # 中圖：對齊後
        if USE_VARIABLE_AREA:
            # Variable area 顯示：填充到零線
            axes[1].fill_between(t, offset, aligned_data + offset, where=(aligned_data >= 0), 
                               color='k', alpha=0.3, interpolate=True)
            axes[1].fill_between(t, offset, aligned_data + offset, where=(aligned_data < 0), 
                               color='k', alpha=0.1, interpolate=True)
            axes[1].plot(t, aligned_data + offset, color='k', alpha=0.7, lw=0.5)
            axes[1].fill_between(t, offset, rd + offset, where=(rd >= 0), 
                               color='r', alpha=0.2, interpolate=True)
            axes[1].plot(t, rd + offset, color='r', alpha=0.5, lw=0.5)
        else:
            # 原始線條顯示
            axes[1].plot(t, aligned_data + offset, color='k', alpha=0.7, lw=1)
            axes[1].plot(t, rd + offset, color='r', alpha=0.5, lw=1)
    # 右圖：所有資料夾的所有通道對齊後波形
    all_dirs = get_time_folders(base)
    # 先讀取參考資料夾的參考通道作為對齊基準
    ref_reference_channel = None
    ref_dir_path = os.path.join(base, reference_time_folder)
    if os.path.exists(ref_dir_path):
        ref_files = find_channel_files(ref_dir_path, reference_channel)
        if ref_files:
            ref_st = read(ref_files[0])
            ref_trace = ref_st[0]
            # 立即濾波
            ref_reference_channel = apply_bandpass_filter(
                ref_trace.data,
                ref_trace.stats.sampling_rate,
                FILTER_LOW,
                FILTER_HIGH,
                FILTER_ORDER
            )
            print(f"✅ 成功讀取並濾波參考 {reference_channel}: {ref_files[0]}")
    # 計算每個資料夾的 timelag（只用參考通道）
    dir_lags = {}
    for dir_name in all_dirs:
        if dir_name == reference_time_folder:  # 參考資料夾
            dir_lags[dir_name] = 0
            print(f"資料夾 {dir_name}: 參考資料夾，lag = 0")
        else:
            # 計算該資料夾的參考通道對應參考資料夾的 lag
            dir_path = os.path.join(base, dir_name)
            if os.path.exists(dir_path):
                reference_channel_files = find_channel_files(dir_path, reference_channel)
                if reference_channel_files and ref_reference_channel is not None:
                    try:
                        st = read(reference_channel_files[0])
                        tr = st[0]
                        # 立即濾波
                        filtered_tr_data = apply_bandpass_filter(
                            tr.data,
                            tr.stats.sampling_rate,
                            FILTER_LOW,
                            FILTER_HIGH,
                            FILTER_ORDER
                        )
                        lag = calculate_lag_by_amplitude_filtered(
                            filtered_tr_data, 
                            ref_reference_channel, 
                            noise_threshold=noise_threshold,
                            sampling_rate=tr.stats.sampling_rate
                        )
                        dir_lags[dir_name] = lag
                        print(f"資料夾 {dir_name}: lag = {lag} (使用濾波後資料)")
                    except Exception as e:
                        print(f"⚠️ 計算資料夾 {dir_name} 的 lag 失敗：{e}")
                        dir_lags[dir_name] = 0
                else:
                    print(f"⚠️ 資料夾 {dir_name} 找不到 {reference_channel} 檔案")
                    dir_lags[dir_name] = 0
    # 收集所有資料夾的所有通道，準備疊加
    all_channels_data = {}  # {channel: [trace1, trace2, ...]}
    all_channels_list = []
    for dir_name in all_dirs:
        dir_path = os.path.join(base, dir_name)
        if os.path.exists(dir_path):
            dir_files = glob_sac_files(dir_path)
            for f in dir_files:
                try:
                    st = read(f)
                    tr = st[0]
                    # 使用統一的通道名稱提取函數
                    ch = extract_channel_name(f)
                    # 立即對波形進行濾波
                    filtered_data = apply_bandpass_filter(
                        tr.data,
                        tr.stats.sampling_rate,
                        FILTER_LOW,
                        FILTER_HIGH,
                        FILTER_ORDER
                    )
                    
                    # 使用該資料夾的 lag 對濾波後的資料進行對齊
                    lag = dir_lags[dir_name]
                    if lag != 0:
                        aligned_data = shift_with_fill(filtered_data, -lag)
                    else:
                        aligned_data = filtered_data
                    
                    if ch not in all_channels_data:
                        all_channels_data[ch] = []
                    all_channels_data[ch].append(aligned_data)
                    if ch not in all_channels_list:
                        all_channels_list.append(ch)
                except Exception as e:
                    continue
    # 排序所有通道
    all_channels_sorted = sorted(all_channels_list, key=lambda x: int(x.replace('CH','')))
    # 對每個通道進行疊加
    stacked_channels = {}
    for ch in all_channels_sorted:
        if ch in all_channels_data and len(all_channels_data[ch]) > 0:
            # 確保所有波形長度一致（取最短長度）
            min_length = min(len(data) for data in all_channels_data[ch])
            aligned_data_list = []
            for data in all_channels_data[ch]:
                if len(data) >= min_length:
                    aligned_data_list.append(data[:min_length])
            
            if aligned_data_list:
                # 依填補策略選擇平均方式
                if FILL_MODE == "nan":
                    stacked_trace = np.nanmean(aligned_data_list, axis=0)
                else:
                    stacked_trace = np.mean(aligned_data_list, axis=0)
                stacked_channels[ch] = stacked_trace
    # 標準化疊加後的通道
    if stacked_channels:
        all_max = max(np.max(np.abs(data)) for data in stacked_channels.values())
        for ch in stacked_channels:
            stacked_channels[ch] = stacked_channels[ch] / all_max if all_max != 0 else stacked_channels[ch]
    # 畫疊加後的波形
    all_channels_reversed = all_channels_sorted[::-1]  # 反轉順序，讓CH601在最上面
    for i, ch in enumerate(all_channels_reversed):
        if ch in stacked_channels:
            # 從參考trace中取得採樣率
            sampling_rate = ref_traces[ch].stats.sampling_rate if ch in ref_traces else 4000.0
            t = np.arange(len(stacked_channels[ch])) / sampling_rate
            offset = i
            stacked_data = stacked_channels[ch]
            
            if USE_VARIABLE_AREA:
                # Variable area 顯示：填充到零線
                axes[2].fill_between(t, offset, stacked_data + offset, where=(stacked_data >= 0), 
                                   color='k', alpha=0.3, interpolate=True)
                axes[2].fill_between(t, offset, stacked_data + offset, where=(stacked_data < 0), 
                                   color='k', alpha=0.1, interpolate=True)
                axes[2].plot(t, stacked_data + offset, color='k', alpha=0.7, lw=0.5)
            else:
                # 原始線條顯示
                axes[2].plot(t, stacked_data + offset, color='k', alpha=0.7, lw=1)
    axes[0].set_title(f'對齊前\n目標: {os.path.basename(target_dir)} 參考: {os.path.basename(ref_dir)}')
    axes[1].set_title(f'對齊後\n目標: {os.path.basename(target_dir)} 參考: {os.path.basename(ref_dir)}')
    axes[2].set_title('疊加後波型')
    for ax in axes:
        ax.set_yticks(range(len(channels)))
        ax.set_yticklabels(channels_reversed)
        ax.set_ylabel('通道')
        ax.set_xlabel('時間 (秒)')
    plt.tight_layout()
    plt.show()

# ====== 主程式執行 ======
if __name__ == "__main__":
    # 清除所有圖表快取
    plt.close('all')
    
    print("🚀 開始多測線對齊與堆疊處理")
    print(f"基礎資料夾：{BASE_DIR}")
    print(f"參考測線：{REFERENCE_LINE}")
    print(f"參考通道：{REFERENCE_CHANNEL}")

    # 檢查路徑是否存在
    if not os.path.exists(BASE_DIR):
        print(f"❌ 錯誤：路徑不存在 {BASE_DIR}")
        exit(1)

    # 步驟1：多測線對齊
    aligned_data, lags, accepted_lines = align_multiline_data(
        BASE_DIR, REFERENCE_LINE, REFERENCE_CHANNEL, noise_threshold=NOISE_THRESHOLD
    )

    if len(accepted_lines) == 0:
        print("❌ 錯誤：沒有測線通過品質檢查")
        exit(1)

    print(f"\n✅ 對齊完成：{len(accepted_lines)} 個測線被接受")
    print(f"Lag 值：{lags}")

    # 步驟2：取得所有通道
    channels = get_all_channels_from_reference_line(BASE_DIR, REFERENCE_LINE)
    print(f"找到通道：{channels}")
    
    # 步驟3：跨測線堆疊
    stacked_results = stack_multiline_channels(aligned_data, accepted_lines, channels)
    
    if len(stacked_results) == 0:
        print("❌ 錯誤：沒有成功堆疊任何通道")
        exit(1)
    
    print(f"\n✅ 堆疊完成：{len(stacked_results)} 個通道")

    # ====== 可選功能 ======
    
    # 0. 顯示所有資料夾的參考通道對齊總覽
    if SHOW_ALL_SINGLE_CHANNEL_ALIGNMENT:
        try:
            print("\n=== 顯示所有資料夾的參考通道對齊總覽 ===")
            plot_all_folder_reference_channel_alignment(
                BASE_DIR, REFERENCE_LINE, REFERENCE_CHANNEL, REFERENCE_TIME_FOLDER, lags
            )
        except Exception as e:
            print(f"⚠️ 顯示所有資料夾的參考通道對齊總覽時出錯: {e}")
    else:
        print(f"跳過所有資料夾的參考通道對齊總覽 (SHOW_ALL_SINGLE_CHANNEL_ALIGNMENT = False)")

    # 取得採樣率（從參考通道讀取）
    ref_time_dir = os.path.join(BASE_DIR, REFERENCE_LINE, REFERENCE_TIME_FOLDER)
    ref_channel_files = find_channel_files(ref_time_dir, REFERENCE_CHANNEL)
    sampling_rate = 4000.0
    if ref_channel_files:
        try:
            sampling_rate = read(ref_channel_files[0])[0].stats.sampling_rate
            print(f"採樣率：{sampling_rate} Hz")
        except Exception as e:
            print(f"⚠️ 無法讀取採樣率，使用預設值 {sampling_rate} Hz：{e}")

    # 1. 輸出濾波後疊加的 SAC 檔案
    if OUTPUT_STACKED_SAC:
        print(f"\n=== 輸出濾波後疊加 SAC（{FILTER_LOW}-{FILTER_HIGH} Hz）===")
        out_dir = os.path.join(BASE_DIR, REFERENCE_LINE, OUTPUT_DIR_FILTERED)
        _write_sac_files(stacked_results, out_dir, BASE_DIR, REFERENCE_LINE, sampling_rate)
        print(f"完成：{out_dir}")

    # 2. 輸出無濾波疊加的 SAC 檔案
    if OUTPUT_STACKED_SAC_RAW:
        print(f"\n=== 輸出無濾波疊加 SAC ===")
        raw_stacked = stack_raw_channels(BASE_DIR, REFERENCE_LINE, accepted_lines, lags, channels)
        if raw_stacked:
            out_dir_raw = os.path.join(BASE_DIR, REFERENCE_LINE, OUTPUT_DIR_RAW)
            _write_sac_files(raw_stacked, out_dir_raw, BASE_DIR, REFERENCE_LINE, sampling_rate)
            print(f"完成：{out_dir_raw}")
        else:
            print("⚠️ 無 raw 疊加結果")

    print(f"\n輸出完成。")

    # 3. 顯示 wiggle 圖（最後才跳出，不阻塞輸出）
    if SHOW_WIGGLE_PLOT:
        print(f"\n=== 顯示 Wiggle 圖 ===")
        base = os.path.join(BASE_DIR, REFERENCE_LINE)
        ref_dir = os.path.join(base, REFERENCE_TIME_FOLDER)
        import re
        target_dirs = sorted([
            d for d in os.listdir(base)
            if os.path.isdir(os.path.join(base, d))
            and not d.startswith("stacked")
            and re.match(r'^(?:S|Shot)\d+$', d, re.IGNORECASE)
        ])
        for i, td in enumerate(target_dirs):
            if i < 10:
                plot_wiggle_alignment_comparison_multich(os.path.join(base, td), ref_dir, show_plot=False)
            elif i == 10:
                print(f"... 其餘 {len(target_dirs)-10} 個資料夾省略輸出 ...")
                break