# =============================================================================
# Author: L.K
# 未經 L.K 授權，禁止複製、修改或散布本程式。
# =============================================================================

import os
import h5py
import numpy as np
from obspy import Trace, Stream, UTCDateTime
from datetime import datetime
from tqdm import tqdm
import sys

# ==========================================================
# ========== 使用者參數 ==========
# ==========================================================
input_dir = r"C:\Users\drago\Desktop\Activve\DATA"  # 要掃描的資料夾（非遞迴）
output_dir = r"C:\Users\drago\Desktop\Activve\NYCU_1\S1\S01"

# 📌 時間範圍設定（台灣時間，24小時制，設為 None 則取全檔）
target_start_time = "14:53:39"
target_end_time   = "14:53:43"
# 📌 通道範圍（檔內 local index，設為 None 則取全檔）
channel_start = 0
channel_end   = 80

# 📌 物理參數設定 (固定值)
wavelength = 1550.12 * 1e-9  # 波長 (m)
n_eff      = 1.4682          # 有效折射率
psi        = 0.78            # 光彈性係數

# 📌 額外輸出設定
SAVE_SEGY = True  # True: 同時輸出 SEG-Y

# ==========================================================
# ========== 主程式 ==========
# ==========================================================
os.makedirs(output_dir, exist_ok=True)

print("📥 開始掃描資料夾中的 HDF5 檔...")
h5_files = [os.path.join(input_dir, f) for f in os.listdir(input_dir) if f.lower().endswith('.h5')]
if not h5_files:
    print("❌ 資料夾內沒有 .h5 檔，程式結束")
    sys.exit(1)
print(f"🔎 找到 {len(h5_files)} 個 .h5 檔")

for h5_file in h5_files:
    print(f"\n📂 處理 HDF5：{h5_file}")
    
    sub_out_dir = os.path.join(output_dir, os.path.splitext(os.path.basename(h5_file))[0])
    os.makedirs(sub_out_dir, exist_ok=True)
    current_output_dir = sub_out_dir

    try:
        with h5py.File(h5_file, 'r') as file:
            acq = file["Acquisition"]
            raw0 = acq["Raw[0]"]
            dataset = raw0["RawData"]

            # 準備所有層級的屬性以供搜尋
            # 優先順序: Dataset屬性 -> Raw[0]屬性 -> Acquisition屬性
            attrs_list = [dataset.attrs, raw0.attrs, acq.attrs]

            # ==========================================
            # 1. 強制讀取關鍵參數
            # ==========================================
            
            # (A) OutputDataRate (取樣率)
            # 根據經驗 OutputDataRate 通常在 Raw[0].attrs
            if "OutputDataRate" in raw0.attrs:
                sampling_rate = round(float(raw0.attrs["OutputDataRate"]), 2)
            elif "OutputDataRate" in dataset.attrs:
                sampling_rate = round(float(dataset.attrs["OutputDataRate"]), 2)
            else:
                print(f"❌ 錯誤：檔案缺少 'OutputDataRate'！")
                continue
            dt = 1.0 / sampling_rate
        

            # (B) 起始時間修正：搜尋 PartStartTime
            file_starttime = None
            found_time_key = None
            
            # 依序在 Dataset, Raw[0], Acquisition 層級找時間標籤
            for attrs in attrs_list:
                if "PartStartTime" in attrs:
                    time_val = attrs["PartStartTime"]
                    found_time_key = "PartStartTime"
                elif "StartTime" in attrs:
                    time_val = attrs["StartTime"]
                    found_time_key = "StartTime"
                else:
                    continue
                
                # 找到後進行解析
                try:
                    # 處理 Byte String (b'2025...')
                    time_str = time_val.decode() if isinstance(time_val, bytes) else str(time_val)
                    file_starttime = UTCDateTime(time_str)
                    break # 找到就跳出迴圈
                except Exception as e:
                    print(f"⚠️ 發現時間標籤但解析失敗 ({found_time_key}): {e}")
                    continue
            
            if file_starttime is None:
                print(f"❌ 錯誤：無法在任何屬性層級找到有效起始時間 (PartStartTime)！")
                continue

            # (C) 自動單位識別 (RawDataUnit)
            input_unit = None
            raw_unit_str = "Unknown"
            
            # 同樣在各層級找 Unit
            for attrs in attrs_list:
                if "RawDataUnit" in attrs:
                    raw_unit_bytes = attrs["RawDataUnit"]
                    raw_unit_str = raw_unit_bytes.decode() if isinstance(raw_unit_bytes, bytes) else str(raw_unit_bytes)
                    
                    if 'strain/s' in raw_unit_str:
                        input_unit = 'strain_rate'
                    elif 'rad' in raw_unit_str:
                        input_unit = 'rad'
                    elif 'strain' in raw_unit_str: 
                        input_unit = 'strain'
                    break
            
            if input_unit is None:
                print(f"❌ 錯誤：找不到或無法辨識 'RawDataUnit'！(讀到: {raw_unit_str})")
                continue

            # ==========================================
            # 2. 讀取幾何與物理參數
            # ==========================================
            # 搜尋 GL
            gauge_length = 0.53 # 預設
            for attrs in attrs_list:
                if "GaugeLength" in attrs:
                    gauge_length = round(float(attrs["GaugeLength"]), 2)
                    break
            
            # 搜尋 Channel Spacing
            channel_spacing = 1.0
            for attrs in attrs_list:
                if "SpatialSamplingInterval" in attrs:
                    channel_spacing = round(float(attrs["SpatialSamplingInterval"]), 2)
                    break

            print(f"📊 參數檢查通過：")
            print(f"   - 採樣率: {sampling_rate} Hz")
            print(f"   - 起始時間: {file_starttime} (UTC)")
            print(f"   - 判定單位: {input_unit} (Raw: {raw_unit_str})")
            print(f"   - GL: {gauge_length} m")

            # ==========================================
            # 3. 時間切割
            # ==========================================
            if target_start_time is None or target_end_time is None:
                start_idx = 0
                end_idx   = dataset.shape[0]
                print("⏳ 取全檔資料")
            else:
                local_base_dt = (file_starttime + 8 * 3600).datetime
                base_local_date = local_base_dt.date()
                target_start_dt = datetime.combine(base_local_date, datetime.strptime(target_start_time, "%H:%M:%S").time())
                target_end_dt   = datetime.combine(base_local_date, datetime.strptime(target_end_time, "%H:%M:%S").time())

                t_start_utc = UTCDateTime(target_start_dt) - 8 * 3600
                t_end_utc   = UTCDateTime(target_end_dt)   - 8 * 3600

                start_idx = int((t_start_utc - file_starttime) * sampling_rate)
                end_idx   = int((t_end_utc   - file_starttime) * sampling_rate)

                start_idx = max(0, start_idx)
                end_idx   = min(dataset.shape[0], end_idx)
                
                print(f"🎯 鎖定時間：{target_start_time} ~ {target_end_time}")

            # ==========================================
            # 4. 數據讀取與計算
            # ==========================================
            n_loci = dataset.shape[1]
            ch_start = max(0, channel_start) if channel_start is not None else 0
            ch_end   = min(n_loci, channel_end) if channel_end is not None else n_loci

            print(f"📥 讀取數據... ({end_idx-start_idx} points)")
            data = dataset[start_idx:end_idx, ch_start:ch_end]

            if data.shape[0] == 0:
                print("❌ 資料長度為 0")
                continue

            stage_label = 'StrainRate'
            strain_rate_data = None

            if input_unit == 'rad':
                print("🚀 模式：Rad -> Strain -> Strain Rate")
                denominator = 4 * np.pi * n_eff * gauge_length * psi
                strain_data = (data * wavelength) / denominator
                strain_rate_data = np.gradient(strain_data, dt, axis=0)
                stage_label = 'StrainRate_from_Rad'

            elif input_unit == 'strain':
                print("🚀 模式：Strain -> Strain Rate")
                strain_rate_data = np.gradient(data, dt, axis=0)
                stage_label = 'StrainRate_from_Strain'

            elif input_unit == 'strain_rate':
                print("🚀 模式：Passthrough")
                strain_rate_data = data
                stage_label = 'StrainRate_Direct'

            # ==========================================
            # 5. 寫入 SAC
            # ==========================================
            print(f"💾 寫入 SAC 到: {current_output_dir}")
            segy_stream = Stream()
            
            pbar = tqdm(range(ch_start, ch_end), desc="寫入進度")
            for i, global_ch_idx in enumerate(pbar):
                trace_data = strain_rate_data[:, i].astype(np.float32)
                
                if not np.isfinite(trace_data).all():
                    trace_data = np.nan_to_num(trace_data)

                trace = Trace(data=trace_data)
                trace.stats.network = "XX"
                trace.stats.station = "ONYX"
                trace.stats.channel = f"CH{global_ch_idx+1:03d}"
                trace.stats.sampling_rate = sampling_rate
                trace.stats.starttime = file_starttime + start_idx * dt

                trace.stats.sac = {}
                trace.stats.sac['dist']   = 0.0 
                trace.stats.sac['delta']  = dt
                trace.stats.sac['npts']   = len(trace_data)
                trace.stats.sac['b']      = 0.0
                trace.stats.sac['e']      = (len(trace_data) - 1) * dt
                
                # Header Info
                trace.stats.sac['kuser0'] = stage_label
                trace.stats.sac['user0']  = wavelength
                trace.stats.sac['user1']  = gauge_length
                trace.stats.sac['user2']  = 4 * np.pi
                trace.stats.sac['user3']  = n_eff
                trace.stats.sac['user4']  = psi
                
                trace.detrend("demean")
                out_name = f"{trace.stats.channel}.sac"
                trace.write(os.path.join(current_output_dir, out_name), format="SAC")
                segy_stream.append(trace.copy())

            if SAVE_SEGY and len(segy_stream) > 0:
                segy_name = f"{os.path.splitext(os.path.basename(h5_file))[0]}_{ch_start+1:03d}_{ch_end:03d}.segy"
                segy_path = os.path.join(current_output_dir, segy_name)
                segy_stream.write(segy_path, format="SEGY", data_encoding=5)
                print(f"💾 已輸出 SEG-Y: {segy_path}")

            print(f"\n✅ 完成：{os.path.basename(h5_file)}")

    except Exception as e:
        print(f"\n❌ 錯誤：{e}")
        continue

print("\n🚀 任務結束")
