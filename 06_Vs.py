# =============================================================================
# Author: L.K
# 未經 L.K 授權，禁止複製、修改或散布本程式。
# =============================================================================

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.cm import ScalarMappable
from matplotlib.colors import Normalize
from scipy.interpolate import griddata
from scipy import stats
import os

# ==========================================
# 輸出設定 (Output Settings)
# ==========================================
OUTPUT_DIR = r"C:\Users\drago\Desktop\Active\FV"
SAVE_FIGURES = True  # 設為 True 儲存圖片，False 則只顯示
DPI = 300  # 圖片解析度

# ==========================================
# 1D Vs 對比：讀取 (X, depth, Vs) 三欄檔案
# ==========================================
# 每組：標題位置標籤、DAS 檔、Geophone 檔
PROFILE_COMPARE = [
    {
        "label": "x = 0 m",
        "x_m": 0.0,
        "das": r"C:\Users\drago\Desktop\Active\FV1\dispersion_stacked_filtered(Vs).txt",
        "geo": r"C:\Users\drago\Desktop\Active\dispersion_101(Vs).txt",
    },
    {
        "label": "x = 10 m",
        "x_m": 10.0,
        "das": r"C:\Users\drago\Desktop\Active\FV2\dispersion_stacked_filtered2(Vs).txt",
        "geo": r"C:\Users\drago\Desktop\Active\dispersion_106(Vs).txt",
    },
    {
        "label": "x = 20 m",
        "x_m": 20.0,
        "das": r"C:\Users\drago\Desktop\Active\FV3\dispersion_stacked_filtered(Vs).txt",
        "geo": r"C:\Users\drago\Desktop\Active\dispersion_111(Vs).txt",
    },
]
PROFILE_OUT_NAME = "1D_Vs_DAS_vs_Geophone_x0_x10_x20.png"
PROFILE_VS_XLIM = (100, 900)
# 2D 等高線圖（由上面三組剖面插值）
CONTOUR_OUT_NAME = "Vs_2D_DAS_Geophone_comparison.png"
CONTOUR_VS_RANGE = (100, 900)


def load_vs_profile(path: str):
    """讀取三欄 Vs 檔：X, depth, Vs → 回傳 (depth_m_positive, vs)。"""
    data = np.loadtxt(path)
    if data.ndim != 2 or data.shape[1] < 3:
        raise ValueError(f"Vs 檔格式錯誤（需 3 欄）: {path}")
    depth = np.abs(data[:, 1].astype(float))
    vs = data[:, 2].astype(float)
    order = np.argsort(depth)
    return depth[order], vs[order]


# 建立輸出資料夾
if SAVE_FIGURES and not os.path.exists(OUTPUT_DIR):
    os.makedirs(OUTPUT_DIR)
    print(f"Created output directory: {OUTPUT_DIR}")

# ==========================================
# 1. 數據輸入 (Data Input)
# ==========================================

# Geophone X 軸（與 data2 欄數一致）
x2_common = np.linspace(0, 15, 12)  # Geophone 數據的 X 軸座標 (12個點)

# --- 第一張圖數據 (DAS Vs) ---
y1_vals = np.array([
    -1.7, -3.7, -6.3, -9.5, -13.5,
    -18.6, -24.9, -32.8, -42.6, -53.2
])

data1 = np.array([
    [182, 219, 338, 390, 204, 391, 389, 401, 444, 458, 474, 446, 408, 431, 491, 434],
    [280, 249, 278, 362, 258, 368, 357, 378, 421, 419, 464, 422, 360, 380, 493, 417],
    [417, 457, 424, 377, 427, 385, 382, 379, 406, 398, 429, 403, 361, 401, 465, 321],
    [498, 492, 503, 467, 470, 457, 477, 454, 489, 548, 455, 489, 504, 532, 460, 486],
    [638, 559, 546, 522, 562, 525, 543, 517, 563, 653, 551, 570, 535, 547, 536, 611],
    [665, 656, 661, 589, 667, 613, 643, 608, 627, 692, 651, 625, 623, 576, 659, 570],
    [742, 717, 723, 646, 725, 697, 743, 693, 713, 731, 718, 670, 749, 761, 751, 718],
    [778, 733, 708, 680, 730, 739, 769, 727, 758, 763, 730, 710, 788, 859, 761, 927],
    [714, 717, 698, 700, 692, 734, 727, 702, 747, 751, 698, 717, 720, 693, 729, 619],
    [911, 898, 866, 943, 827, 944, 989, 901, 959, 911, 877, 880, 1077, 933, 946, 994]
])

# DAS X 軸：欄數須與 data1 一致（10 列 × 5 欄 → 5 個 station），測線長度 40 m
x_common = np.linspace(0, 15, data1.shape[1])

# --- 第二張圖數據 (Geophone Vs) ---
y2_vals = np.array([-0.2, -0.4, -0.7, -1.1, -1.5, -2.1, -2.7, -3.6, -4.7, -5.9])
data2 = np.array([
    [238, 196, 230, 148, 132, 204, 169, 186, 149, 202, 183, 215],
    [239, 240, 233, 271, 287, 252, 237, 226, 199, 202, 205, 220],
    [222, 223, 229, 257, 246, 253, 216, 212, 177, 187, 183, 207],
    [224, 220, 225, 203, 156, 226, 175, 199, 152, 193, 180, 201],
    [259, 270, 235, 262, 338, 201, 236, 230, 280, 241, 257, 226],
    [274, 267, 240, 255, 273, 228, 250, 237, 319, 260, 296, 254],
    [252, 232, 265, 229, 218, 276, 251, 246, 237, 250, 242, 254],
    [325, 335, 353, 351, 339, 378, 345, 357, 289, 317, 281, 304],
    [481, 537, 458, 545, 524, 494, 477, 490, 476, 439, 451, 422],
    [777, 858, 705, 878, 845, 797, 783, 784, 797, 699, 775, 718]
])

# --- 第三張數據：鑽孔真值 (Borehole Ground Truth) ---
# Vs 數據 (第一列: Vs m/s, 第二列: 深度 m)
drilling_vs_data = """209.3686705	2.035129948
227.7823266	2.283802297
246.1959827	2.552368433
264.6096387	2.835854911
283.0232948	3.146695346
301.4369508	3.455049059
319.8506069	3.604252468
338.264263	3.723615195
356.677919	3.847951369
375.0915751	3.977260991
393.5052312	4.196092657
411.9188872	4.479579135
427.6541933	4.937633601
445.3982619	5.078879495
463.8119179	5.16094137
482.225574	5.240516521
500.6392301	5.38864235
537.4665422	5.491399291
519.1575092	5.609173278
503.0106858	5.852138662
485.376574	6.174354329
502.3131988	6.536099458
520.7268548	6.618161333
539.1405109	6.707683378
557.554167	6.792231977
575.967823	6.876780575
594.3814791	6.968789344
612.7951351	7.239565901
630.3718068	7.478816331
612.7951351	7.717293113
594.3814791	7.794381541
575.569259	8.258462036
559.0311982	8.428642308
592.7075104	8.677168379
611.1211664	8.761716977
629.5348225	8.843778852
647.9484785	8.925840727
666.3621346	9.057637072
684.7757907	9.410751807
703.1894467	9.592282622
721.6031028	9.714132072
740.0167588	9.856621328
765.2784688	10.0771937
749.9559482	10.305506
729.9729464	10.56210478
711.5592904	10.66157372
693.1456343	10.75855594
674.7319783	10.85553815
656.3183222	10.95500709
637.9046661	11.04950258
619.4910101	11.1464848
601.077354	11.24595374
582.663698	11.34542268
564.2500419	11.43991817
545.8363858	11.549334
527.4227298	11.67118346
509.0090737	11.8029798
490.5954177	11.9298027
472.1817616	12.11382024
453.7681055	12.40974033
435.3544495	12.70776033
417.6382804	13.0466639
442.0503244	13.52130573
428.8347818	13.70138595
411.9188872	14.07335834
392.6038634	14.57338105
377.6669116	15.11625192
358.875003	15.67827932
346.6341066	16.25670156
328.2204506	16.65706404
319.8506069	17.51527158
330.7314037	17.89793906
337.2412821	18.46933286
339.6592369	19.16078014
324.8725131	19.28155201
308.0282027	19.68278485
320.6115018	20.3050874
330.7314037	20.92328686
331.8473828	21.71153676
343.2861692	22.3914484
346.1775697	23.0471145
332.5913689	23.72281253
340.4962213	24.59282037
349.9820441	25.28102109
355.2430887	26.0380863
358.3518878	26.72779682
355.8409347	27.60004616
360.0258565	28.28498306
377.6025282	28.65351548
386.9767531	29.11032659
405.2230123	29.37665467
423.6366683	29.66262787
442.0503244	29.93368073
460.4639805	30.39372458
458.7900117	30.88582178
454.7910864	31.66913743
464.3699075	32.15846935"""

# Vp 數據 (第一列: Vp m/s, 第二列: 深度 m)
drilling_vp_data = """1820.6	2.1
1803.3	2.8
1851.0	2.9
1732.3	3.0
1666.6	3.1
1600.8	3.1
1535.1	3.2
1469.4	3.3
1403.6	3.7
1343.9	4.1
1278.2	4.6
1331.9	5.1
1397.7	5.4
1412.6	6.0
1367.1	6.4
1427.5	6.9
1498.4	7.3
1521.2	7.5
1469.0	7.6
1403.3	8.0
1458.8	8.5
1442.2	9.3
1385.3	9.5
1474.8	10.0
1499.8	10.7
1539.8	11.4
1602.8	11.9
1585.9	12.3
1552.3	12.5
1612.8	13.1
1678.5	13.5
1723.3	14.4
1744.2	15.2
1774.1	15.5
1703.7	16.1
1744.2	16.9
1745.7	17.4
1736.6	17.8
1698.7	18.4
1644.1	19.2
1683.6	20.0
1628.5	20.5
1672.5	21.3
1708.8	22.0
1774.1	22.7
1768.1	23.1
1744.2	23.6
1711.4	24.2
1676.9	25.2
1744.2	25.8
1778.6	26.0
1714.4	26.4
1653.9	26.9
1714.4	27.4
1723.3	28.1
1738.3	28.5
1705.4	28.9
1682.7	30.0
1732.8	30.7
1767.7	31.3
1805.3	31.9"""

# 解析鑽孔數據
def parse_drilling_data(data_str):
    lines = [line.strip() for line in data_str.strip().split('\n') if line.strip()]
    values = []
    depths = []
    for line in lines:
        parts = line.split()
        if len(parts) >= 2:
            values.append(float(parts[0]))
            depths.append(-float(parts[1]))  # 深度轉為負值
    return np.array(values), np.array(depths)

borehole_vs, borehole_vs_depth = parse_drilling_data(drilling_vs_data)
borehole_vp, borehole_vp_depth = parse_drilling_data(drilling_vp_data)

# ==========================================
# 2. 內插處理 (Interpolation)
# ==========================================
def prepare_smooth_grid(x_vals, y_vals, data_matrix):
    X_raw, Y_raw = np.meshgrid(x_vals, y_vals)
    points = np.column_stack((X_raw.flatten(), Y_raw.flatten()))
    values = data_matrix.flatten()
    
    # 建立網格：X切500份, Y切200份以求平滑
    grid_x, grid_y = np.mgrid[np.min(x_vals):np.max(x_vals):500j, np.min(y_vals):0:200j]
    
    # 使用 cubic 內插
    grid_z = griddata(points, values, (grid_x, grid_y), method='cubic')
    return grid_x, grid_y, grid_z

# 產生繪圖數據
gx1, gy1, gz1 = prepare_smooth_grid(x_common, y1_vals, data1)
gx2, gy2, gz2 = prepare_smooth_grid(x2_common, y2_vals, data2)

# ==========================================
# 3. 繪圖設定 (Plotting)
# ==========================================

# 【定義變數】這裡計算最深深度，確保兩張圖 Y 軸一致
global_min_depth = min(np.min(y1_vals), np.min(y2_vals)) # 結果應為 -8.1

# 【定義變數】為每張圖分別設定數據範圍和等高線階數（與軟體輸出一致）
# DAS 數據範圍和等高線階數（軟體顯示：194, 214, 234, ..., 414）
das_min = np.nanmin(data1)
das_max = np.nanmax(data1)
# 軟體從數據最小值向下取整到20的倍數開始（194 -> 180）
# 但colorbar標註從194開始，實際顏色映射從180開始
das_min_rounded = max(0, int(das_min // 20) * 20)  # 向下取整到20的倍數（194 -> 180）
das_max_rounded = int(np.ceil(das_max / 20) * 20)  # 向上取整到20的倍數（417 -> 420）
# 生成等高線階數：每20一跳（180, 200, 220, ..., 420）
contour_levels_das = np.arange(das_min_rounded, das_max_rounded + 1, 20)
# 但為了匹配軟體的colorbar顯示（194, 214, ...），我們需要確保顏色映射正確
# 顏色映射的vmin/vmax應該從das_min_rounded開始，這樣194會落在180-200區間，顏色正確

# Geophone 數據範圍和等高線階數
geo_min = np.nanmin(data2)
geo_max = np.nanmax(data2)
geo_min_rounded = max(0, int(geo_min // 20) * 20 - 20)  # 向下取整到20的倍數
geo_max_rounded = int((geo_max // 20) * 20 + 20)  # 向上取整到20的倍數，再加20
contour_levels_geo = np.arange(geo_min_rounded, geo_max_rounded + 20, 20)

# 共用 colorbar 使用合併範圍（用於比較）
common_min = min(das_min_rounded, geo_min_rounded)
common_max = max(das_max_rounded, geo_max_rounded)
contour_levels_common = np.arange(common_min, common_max + 50, 50)

print(f"數據範圍: {das_min:.1f} - {das_max:.1f} m/s (DAS)")
print(f"DAS 等高線階數: {das_min_rounded} - {das_max_rounded} m/s (每20一跳), 共 {len(contour_levels_das)} 個階數")
print(f"DAS 等高線階數列表（前5個和後5個）: {contour_levels_das[:5]}, ..., {contour_levels_das[-5:]}")

# 設定畫布（只顯示 DAS 圖）
fig, ax1 = plt.subplots(1, 1, figsize=(6, 8))
cmap_style = 'jet' 

# --- DAS Vs 圖 ---
# 使用 DAS 專屬的顏色範圍，確保顏色映射正確顯示
# Colorbar 範圍設定為 100~600
cbar_min, cbar_max = 100, 1200
c1_filled = ax1.contourf(gx1, gy1, gz1, levels=contour_levels_das, cmap=cmap_style, 
                          extend='both', vmin=cbar_min, vmax=cbar_max)
c1_lines = ax1.contour(gx1, gy1, gz1, levels=contour_levels_das, colors='k', linewidths=0.5, alpha=0.5)
ax1.clabel(c1_lines, inline=True, fmt='%1.0f', fontsize=8, colors='k')

ax1.set_xlabel('Distance (m)', fontsize=12, fontweight='bold')
ax1.set_ylabel('Depth (m)', fontsize=12, fontweight='bold')
ax1.set_title('DAS Vs', fontsize=14, fontweight='bold')
ax1.set_ylim(np.min(y1_vals), 0)  # 使用 DAS 數據的深度範圍

# --- Colorbar ---
fig.subplots_adjust(right=0.85)
cbar_ax = fig.add_axes([0.88, 0.15, 0.02, 0.7]) 
# 創建一個使用指定範圍的 ScalarMappable 用於 colorbar
sm = ScalarMappable(norm=Normalize(vmin=cbar_min, vmax=cbar_max), cmap=cmap_style)
sm.set_array([])
cbar = fig.colorbar(sm, cax=cbar_ax)
cbar.set_label('Vs Velocity (m/s)', fontsize=12, fontweight='bold')
# 設定 colorbar 的刻度（100~600，每50顯示一個）
cbar.set_ticks(np.arange(cbar_min, cbar_max + 20, 20))

if SAVE_FIGURES:
    fig.savefig(os.path.join(OUTPUT_DIR, "01_DAS_2D_contour.png"), dpi=DPI, bbox_inches='tight')
    print("Saved: 01_DAS_2D_contour.png")
plt.show()

# ==========================================
# 4. 1D Vs 剖面對比 (DAS vs Geophone)
# ==========================================

n_panels = len(PROFILE_COMPARE)
fig2, axes = plt.subplots(1, n_panels, figsize=(4 * n_panels, 8), sharey=True)
if n_panels == 1:
    axes = [axes]

for idx, panel in enumerate(PROFILE_COMPARE):
    ax = axes[idx]
    d_das, v_das = load_vs_profile(panel["das"])
    d_geo, v_geo = load_vs_profile(panel["geo"])
    print(f"{panel['label']}: DAS={os.path.basename(panel['das'])} ({len(v_das)} pts), "
          f"Geophone={os.path.basename(panel['geo'])} ({len(v_geo)} pts)")

    ax.step(v_das, -d_das, 'r-', linewidth=2.2, where='post', label='DAS')
    ax.step(v_geo, -d_geo, 'b--', linewidth=2.2, where='post', label='Geophone')

    ax.set_xlabel('Vs (m/s)', fontsize=12, fontweight='bold')
    ax.set_title(panel["label"], fontsize=13, fontweight='bold')
    ax.legend(loc='lower right')
    ax.grid(True, alpha=0.3)
    ax.set_xlim(*PROFILE_VS_XLIM)

    if idx == 0:
        ax.set_ylabel('Depth (m)', fontsize=12, fontweight='bold')

fig2.suptitle('1D Vs Profile Comparison: DAS vs Geophone', fontsize=15, fontweight='bold')
plt.tight_layout()

if SAVE_FIGURES:
    out_path = os.path.join(OUTPUT_DIR, PROFILE_OUT_NAME)
    fig2.savefig(out_path, dpi=DPI, bbox_inches='tight')
    print(f"Saved: {out_path}")
plt.show()

# ==========================================
# 4b. 2D Vs 等高線：DAS / Geophone（由 PROFILE_COMPARE 插值）
# ==========================================

def profiles_to_grid(key: str, n_depth: int = 80, n_dist: int = 80):
    """把多個 1D Vs 剖面插成 2D 網格。key='das' 或 'geo'。"""
    pts_x, pts_z, pts_v = [], [], []
    for panel in PROFILE_COMPARE:
        depth, vs = load_vs_profile(panel[key])
        x = float(panel["x_m"])
        for d, v in zip(depth, vs):
            pts_x.append(x)
            pts_z.append(-float(d))  # 負深度（地表=0）
            pts_v.append(float(v))
    pts_x = np.asarray(pts_x)
    pts_z = np.asarray(pts_z)
    pts_v = np.asarray(pts_v)

    x_grid = np.linspace(pts_x.min(), pts_x.max(), n_dist)
    z_grid = np.linspace(pts_z.min(), 0.0, n_depth)
    gx, gz = np.meshgrid(x_grid, z_grid)
    gv = griddata(
        np.column_stack([pts_x, pts_z]), pts_v, (gx, gz), method="linear"
    )
    # 外圍用 nearest 補洞，避免大片空白
    mask = np.isnan(gv)
    if np.any(mask):
        gv_near = griddata(
            np.column_stack([pts_x, pts_z]), pts_v, (gx, gz), method="nearest"
        )
        gv[mask] = gv_near[mask]
    return gx, gz, gv


gx_das, gz_das, gv_das = profiles_to_grid("das")
gx_geo, gz_geo, gv_geo = profiles_to_grid("geo")

vmin_c, vmax_c = CONTOUR_VS_RANGE
contour_levels = np.arange(vmin_c, vmax_c + 1e-9, 50)

fig_c, (ax_d, ax_g) = plt.subplots(2, 1, figsize=(10, 8), sharex=True)
cmap_style = "jet"

for ax, gx, gz, gv, title in [
    (ax_d, gx_das, gz_das, gv_das, "DAS Vs"),
    (ax_g, gx_geo, gz_geo, gv_geo, "Geophone Vs"),
]:
    cf = ax.contourf(gx, gz, gv, levels=contour_levels, cmap=cmap_style, extend="both")
    cl = ax.contour(gx, gz, gv, levels=contour_levels, colors="k", linewidths=0.5, alpha=0.5)
    ax.clabel(cl, inline=True, fmt="%1.0f", fontsize=8, colors="k")
    ax.set_ylabel("Depth (m)", fontsize=12, fontweight="bold")
    ax.set_title(title, fontsize=14, fontweight="bold")
    ax.set_ylim(min(gz_das.min(), gz_geo.min()), 0)

ax_g.set_xlabel("Distance (m)", fontsize=12, fontweight="bold")

fig_c.subplots_adjust(right=0.85, hspace=0.25)
cbar_ax = fig_c.add_axes([0.88, 0.15, 0.02, 0.7])
cbar = fig_c.colorbar(cf, cax=cbar_ax)
cbar.set_label("Vs Velocity (m/s)", fontsize=12, fontweight="bold")
cbar.set_ticks(contour_levels[::2])

if SAVE_FIGURES:
    out_c = os.path.join(OUTPUT_DIR, CONTOUR_OUT_NAME)
    fig_c.savefig(out_c, dpi=DPI, bbox_inches="tight")
    print(f"Saved: {out_c}")
plt.show()

# ==========================================
# 5-9. Geophone 比較分析部分已移除（僅保留 DAS 圖）
# ==========================================
# 以下部分涉及 DAS vs Geophone 的比較，已註釋掉
# 如需使用，請取消註釋

"""
# 創建綜合分析圖表（DAS vs Geophone 比較 - 已註釋）
fig5 = plt.figure(figsize=(16, 12))

# --- (a) 散點圖 + 回歸線 ---
ax5a = fig5.add_subplot(2, 3, 1)
ax5a.scatter(geo_flat, das_flat, alpha=0.3, s=10, c='steelblue')
# 1:1 線
line_range = np.array([min(geo_flat.min(), das_flat.min()), max(geo_flat.max(), das_flat.max())])
ax5a.plot(line_range, line_range, 'k--', linewidth=2, label='1:1 Line')
# 回歸線
ax5a.plot(line_range, slope * line_range + intercept, 'r-', linewidth=2,
          label=f'Regression: y={slope:.2f}x+{intercept:.0f}')
# +/- 100 m/s 區域
ax5a.fill_between(line_range, line_range - THRESHOLD, line_range + THRESHOLD,
                   alpha=0.2, color='green', label=f'+/-{THRESHOLD} m/s')
ax5a.set_xlabel('Geophone Vs (m/s)', fontsize=10, fontweight='bold')
ax5a.set_ylabel('DAS Vs (m/s)', fontsize=10, fontweight='bold')
ax5a.set_title(f'(a) Correlation (R={r_corr:.3f})', fontsize=11, fontweight='bold')
ax5a.legend(loc='upper left', fontsize=8)
ax5a.set_aspect('equal')
ax5a.grid(True, alpha=0.3)

# --- (b) Bland-Altman 圖 ---
ax5b = fig5.add_subplot(2, 3, 2)
mean_both = (das_flat + geo_flat) / 2
loa_upper = mean_diff + 1.96 * std_diff
loa_lower = mean_diff - 1.96 * std_diff

ax5b.scatter(mean_both, diff_flat, alpha=0.3, s=10, c='steelblue')
ax5b.axhline(y=mean_diff, color='r', linestyle='-', linewidth=2, label=f'Mean: {mean_diff:.0f} m/s')
ax5b.axhline(y=loa_upper, color='gray', linestyle='--', linewidth=1.5, label=f'+1.96 SD: {loa_upper:.0f}')
ax5b.axhline(y=loa_lower, color='gray', linestyle='--', linewidth=1.5, label=f'-1.96 SD: {loa_lower:.0f}')
ax5b.axhline(y=THRESHOLD, color='green', linestyle=':', linewidth=1.5, alpha=0.7)
ax5b.axhline(y=-THRESHOLD, color='green', linestyle=':', linewidth=1.5, alpha=0.7, label=f'+/-{THRESHOLD} threshold')
ax5b.axhline(y=0, color='k', linestyle='-', linewidth=0.5, alpha=0.5)
ax5b.set_xlabel('Mean of DAS & Geophone (m/s)', fontsize=10, fontweight='bold')
ax5b.set_ylabel('Difference: DAS - Geophone (m/s)', fontsize=10, fontweight='bold')
ax5b.set_title('(b) Bland-Altman Plot', fontsize=11, fontweight='bold')
ax5b.legend(loc='upper right', fontsize=7)
ax5b.grid(True, alpha=0.3)

# --- (c) 差異直方圖 ---
ax5c = fig5.add_subplot(2, 3, 3)
bins = np.linspace(-400, 400, 41)
ax5c.hist(diff_flat, bins=bins, color='steelblue', edgecolor='white', alpha=0.7)
ax5c.axvline(x=0, color='k', linestyle='-', linewidth=2)
ax5c.axvline(x=mean_diff, color='r', linestyle='--', linewidth=2, label=f'Mean: {mean_diff:.0f} m/s')
ax5c.axvline(x=THRESHOLD, color='green', linestyle=':', linewidth=2)
ax5c.axvline(x=-THRESHOLD, color='green', linestyle=':', linewidth=2, label=f'+/-{THRESHOLD} m/s')
ax5c.axvspan(-THRESHOLD, THRESHOLD, alpha=0.15, color='green')
ax5c.set_xlabel('Difference: DAS - Geophone (m/s)', fontsize=10, fontweight='bold')
ax5c.set_ylabel('Frequency', fontsize=10, fontweight='bold')
ax5c.set_title(f'(c) Difference Distribution ({within_threshold:.1f}% within threshold)', fontsize=11, fontweight='bold')
ax5c.legend(loc='upper left', fontsize=8)
ax5c.grid(True, alpha=0.3, axis='y')

# --- (d) 深度平均 Vs 剖面 ---
ax5d = fig5.add_subplot(2, 3, 4)
das_depth_mean = np.mean(data1, axis=1)
geo_depth_mean = np.mean(data2, axis=1)
das_depth_std = np.std(data1, axis=1)
geo_depth_std = np.std(data2, axis=1)

ax5d.fill_betweenx(y1_vals, das_depth_mean - das_depth_std, das_depth_mean + das_depth_std,
                    alpha=0.3, color='red')
ax5d.fill_betweenx(y2_vals, geo_depth_mean - geo_depth_std, geo_depth_mean + geo_depth_std,
                    alpha=0.3, color='blue')
ax5d.step(das_depth_mean, y1_vals, 'r-', linewidth=2, label='DAS (mean +/- std)', where='mid')
ax5d.step(geo_depth_mean, y2_vals, 'b-', linewidth=2, label='Geophone (mean +/- std)', where='mid')
ax5d.set_xlabel('Vs (m/s)', fontsize=10, fontweight='bold')
ax5d.set_ylabel('Depth (m)', fontsize=10, fontweight='bold')
ax5d.set_title('(d) Depth-averaged Vs Profile', fontsize=11, fontweight='bold')
ax5d.legend(loc='lower right', fontsize=8)
ax5d.grid(True, alpha=0.3)
ax5d.set_xlim(50, 900)

# --- (e) 水平變異係數 (CV) ---
ax5e = fig5.add_subplot(2, 3, 5)
cv_das = [np.std(data1[i,:]) / np.mean(data1[i,:]) * 100 for i in range(len(y1_vals))]
cv_geo = [np.std(data2[i,:]) / np.mean(data2[i,:]) * 100 for i in range(len(y2_vals))]

ax5e.step(cv_das, y1_vals, 'r-', linewidth=2, label=f'DAS (avg: {np.mean(cv_das):.1f}%)', where='mid')
ax5e.step(cv_geo, y2_vals, 'b-', linewidth=2, label=f'Geophone (avg: {np.mean(cv_geo):.1f}%)', where='mid')
ax5e.set_xlabel('Coefficient of Variation (%)', fontsize=10, fontweight='bold')
ax5e.set_ylabel('Depth (m)', fontsize=10, fontweight='bold')
ax5e.set_title('(e) Horizontal Variability (CV)', fontsize=11, fontweight='bold')
ax5e.legend(loc='lower right', fontsize=8)
ax5e.grid(True, alpha=0.3)

# --- (f) 深度層合格率條形圖 ---
ax5f = fig5.add_subplot(2, 3, 6)
depth_pass_rates = []
depth_mean_abs_diff = []

for d_min, d_max in depth_bins:
    depth_mask = (grid_y_common >= d_min) & (grid_y_common < d_max) & valid_mask
    if np.sum(depth_mask) > 0:
        layer_diff = np.abs(vs_das_grid[depth_mask] - vs_geo_grid[depth_mask])
        pass_rate = np.sum(layer_diff <= THRESHOLD) / len(layer_diff) * 100
        mean_abs = np.mean(layer_diff)
        depth_pass_rates.append(pass_rate)
        depth_mean_abs_diff.append(mean_abs)

x_pos = np.arange(len(depth_labels))
bars = ax5f.bar(x_pos, depth_pass_rates, color=['green' if p >= 80 else 'orange' if p >= 60 else 'red'
                                                  for p in depth_pass_rates], edgecolor='black', alpha=0.7)
ax5f.axhline(y=80, color='green', linestyle='--', linewidth=2, label='80% Pass Line')
ax5f.axhline(y=60, color='orange', linestyle='--', linewidth=1.5, label='60% Warning Line')

# 在條形上方標註數值
for i, (bar, rate, mean_diff_val) in enumerate(zip(bars, depth_pass_rates, depth_mean_abs_diff)):
    ax5f.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 2,
              f'{rate:.0f}%\n({mean_diff_val:.0f})', ha='center', va='bottom', fontsize=9)

ax5f.set_xticks(x_pos)
ax5f.set_xticklabels(depth_labels)
ax5f.set_xlabel('Depth Range', fontsize=10, fontweight='bold')
ax5f.set_ylabel(f'Pass Rate (within +/-{THRESHOLD} m/s)', fontsize=10, fontweight='bold')
ax5f.set_title(f'(f) Acceptance Rate by Depth (threshold={THRESHOLD} m/s)', fontsize=11, fontweight='bold')
ax5f.set_ylim(0, 110)
ax5f.legend(loc='lower right', fontsize=8)
ax5f.grid(True, alpha=0.3, axis='y')

fig5.suptitle('DAS vs Geophone Vs Comparison: Comprehensive Analysis', fontsize=14, fontweight='bold')
plt.tight_layout()

if SAVE_FIGURES:
    fig5.savefig(os.path.join(OUTPUT_DIR, "05_comprehensive_analysis.png"), dpi=DPI, bbox_inches='tight')
    print("Saved: 05_comprehensive_analysis.png")
plt.show()

# ==========================================
# 9. 統計摘要輸出 (Extended Summary)
# ==========================================
print("\n" + "="*70)
print("Comprehensive Analysis Summary")
print("="*70)
print(f"\n[Correlation]")
print(f"  Pearson r: {r_corr:.4f}")
print(f"  R-squared: {r_value**2:.4f}")
print(f"  Regression: DAS = {slope:.3f} * Geophone + {intercept:.1f}")

print(f"\n[Bland-Altman]")
print(f"  Mean difference (bias): {mean_diff:+.1f} m/s")
print(f"  Std of difference: {std_diff:.1f} m/s")
print(f"  95% Limits of Agreement: [{loa_lower:.0f}, {loa_upper:.0f}] m/s")

print(f"\n[Acceptance Test (threshold = {THRESHOLD} m/s)]")
print(f"  Overall pass rate: {within_threshold:.1f}%")
for label, rate in zip(depth_labels, depth_pass_rates):
    status = "PASS" if rate >= 80 else "MARGINAL" if rate >= 60 else "CHECK"
    print(f"  {label}: {rate:.1f}% [{status}]")

print(f"\n[Variability]")
print(f"  DAS avg horizontal CV: {np.mean(cv_das):.1f}%")
print(f"  Geophone avg horizontal CV: {np.mean(cv_geo):.1f}%")
print(f"  -> DAS shows {'higher' if np.mean(cv_das) > np.mean(cv_geo) else 'lower'} variability")

print("\n" + "="*70)
print("CONCLUSION")
print("="*70)
if within_threshold >= 80:
    print("Overall agreement is ACCEPTABLE (>80% within threshold)")
elif within_threshold >= 60:
    print("Overall agreement is MARGINAL - some depth ranges need attention")
else:
    print("Overall agreement NEEDS REVIEW - significant differences observed")

bias_dir = "slower" if mean_diff < 0 else "faster"
print(f"DAS is systematically {abs(mean_diff):.0f} m/s {bias_dir} than Geophone on average")
print("="*70)
"""

# ==========================================
# 10. 鑽孔真值比較 (Borehole Ground Truth Comparison) - 僅 DAS
# ==========================================
from scipy.interpolate import interp1d

# 定義閾值
THRESHOLD = 100  # m/s acceptance threshold

# 計算 DAS 的深度平均值
das_depth_mean = np.mean(data1, axis=1)

# 找共同深度範圍 (鑽孔 vs DAS)
borehole_shallow_mask = (borehole_vs_depth >= np.min(y1_vals)) & (borehole_vs_depth <= np.max(y1_vals))
borehole_vs_shallow = borehole_vs[borehole_shallow_mask]
borehole_depth_shallow = borehole_vs_depth[borehole_shallow_mask]

# 創建鑽孔比較圖
fig6 = plt.figure(figsize=(12, 8))

# --- (a) DAS vs Borehole Vs 剖面比較 ---
ax6a = fig6.add_subplot(2, 2, 1)
ax6a.step(das_depth_mean, y1_vals, 'r-', linewidth=2, label='DAS (mean)', where='mid')
ax6a.plot(borehole_vs_shallow, borehole_depth_shallow, 'k-', linewidth=2.5, label='Borehole (Ground Truth)')
ax6a.set_xlabel('Vs (m/s)', fontsize=10, fontweight='bold')
ax6a.set_ylabel('Depth (m)', fontsize=10, fontweight='bold')
ax6a.set_title('(a) Vs Profile: DAS vs Borehole', fontsize=11, fontweight='bold')
ax6a.legend(loc='lower right', fontsize=8)
ax6a.grid(True, alpha=0.3)
ax6a.set_xlim(0, 900)
ax6a.set_ylim(np.min(y1_vals), 0)

# --- (b) DAS vs Borehole 散點圖 ---
ax6b = fig6.add_subplot(2, 2, 2)

# 內插鑽孔數據到 DAS 深度
f_borehole = interp1d(borehole_vs_depth, borehole_vs, kind='linear', bounds_error=False, fill_value=np.nan)
borehole_at_das_depth = f_borehole(y1_vals)

# 移除 NaN
valid_das_mask = ~np.isnan(borehole_at_das_depth)
das_valid = das_depth_mean[valid_das_mask]
borehole_das_valid = borehole_at_das_depth[valid_das_mask]

if len(das_valid) > 1:
    r_das_bh, _ = stats.pearsonr(das_valid, borehole_das_valid)
    ax6b.scatter(borehole_das_valid, das_valid, s=80, c='red', edgecolor='black', alpha=0.7)
    line_range_b = np.array([min(borehole_das_valid.min(), das_valid.min()),
                              max(borehole_das_valid.max(), das_valid.max())])
    ax6b.plot(line_range_b, line_range_b, 'k--', linewidth=2, label='1:1 Line')
    ax6b.fill_between(line_range_b, line_range_b - THRESHOLD, line_range_b + THRESHOLD,
                       alpha=0.2, color='green', label=f'+/-{THRESHOLD} m/s')
    ax6b.set_xlabel('Borehole Vs (m/s)', fontsize=10, fontweight='bold')
    ax6b.set_ylabel('DAS Vs (m/s)', fontsize=10, fontweight='bold')
    ax6b.set_title(f'(b) DAS vs Borehole (R={r_das_bh:.3f})', fontsize=11, fontweight='bold')
    ax6b.legend(loc='upper left', fontsize=8)
    ax6b.set_aspect('equal')
    ax6b.grid(True, alpha=0.3)

# --- (c) 差異隨深度變化 ---
ax6c = fig6.add_subplot(2, 2, 3)

# 計算差異
diff_das_bh = das_valid - borehole_das_valid
depth_das_valid = y1_vals[valid_das_mask]

ax6c.barh(depth_das_valid, diff_das_bh, height=0.15, color='red', alpha=0.7, label='DAS - Borehole')
ax6c.axvline(x=0, color='k', linestyle='-', linewidth=1)
ax6c.axvline(x=THRESHOLD, color='green', linestyle=':', linewidth=2, alpha=0.7)
ax6c.axvline(x=-THRESHOLD, color='green', linestyle=':', linewidth=2, alpha=0.7)
ax6c.axvspan(-THRESHOLD, THRESHOLD, alpha=0.1, color='green')
ax6c.set_xlabel('Difference from Borehole (m/s)', fontsize=10, fontweight='bold')
ax6c.set_ylabel('Depth (m)', fontsize=10, fontweight='bold')
ax6c.set_title('(c) Difference from Ground Truth by Depth', fontsize=11, fontweight='bold')
ax6c.legend(loc='lower right', fontsize=8)
ax6c.grid(True, alpha=0.3, axis='x')

# --- (d) 誤差統計條形圖 ---
ax6d = fig6.add_subplot(2, 2, 4)

# 計算統計量
das_mae = np.mean(np.abs(diff_das_bh))
das_rmse = np.sqrt(np.mean(diff_das_bh**2))
das_bias = np.mean(diff_das_bh)

x_stats = np.arange(3)
bars = ax6d.bar(x_stats, [das_mae, das_rmse, das_bias], color='red', alpha=0.7)

ax6d.axhline(y=THRESHOLD, color='green', linestyle='--', linewidth=2, label=f'{THRESHOLD} m/s threshold')
ax6d.axhline(y=0, color='k', linestyle='-', linewidth=0.5)
ax6d.set_xticks(x_stats)
ax6d.set_xticklabels(['MAE', 'RMSE', 'Bias'])
ax6d.set_ylabel('Error (m/s)', fontsize=10, fontweight='bold')
ax6d.set_title('(d) Error Metrics vs Borehole', fontsize=11, fontweight='bold')
ax6d.legend(loc='upper right', fontsize=8)
ax6d.grid(True, alpha=0.3, axis='y')

# 標註數值
for bar in bars:
    height = bar.get_height()
    ax6d.text(bar.get_x() + bar.get_width()/2., height + 5, f'{height:.0f}',
              ha='center', va='bottom', fontsize=9, color='red')

fig6.suptitle('Ground Truth Comparison: DAS vs Borehole', fontsize=14, fontweight='bold')
plt.tight_layout()

if SAVE_FIGURES:
    fig6.savefig(os.path.join(OUTPUT_DIR, "06_borehole_comparison.png"), dpi=DPI, bbox_inches='tight')
    print("Saved: 06_borehole_comparison.png")
plt.show()

# ==========================================
# 11. 鑽孔比較統計摘要
# ==========================================
# 計算合格率
das_pass_rate = np.sum(np.abs(diff_das_bh) <= THRESHOLD) / len(diff_das_bh) * 100

print("\n" + "="*70)
print("Ground Truth (Borehole) Comparison Summary")
print("="*70)

print(f"\n[DAS vs Borehole]")
print(f"  Correlation (R): {r_das_bh:.4f}")
print(f"  MAE: {das_mae:.1f} m/s")
print(f"  RMSE: {das_rmse:.1f} m/s")
print(f"  Bias: {das_bias:+.1f} m/s ({'underestimate' if das_bias < 0 else 'overestimate'})")
print(f"  Pass rate (within {THRESHOLD} m/s): {das_pass_rate:.1f}%")

print("\n" + "="*70)
print("GROUND TRUTH CONCLUSION")
print("="*70)
print(f"DAS vs Borehole - MAE: {das_mae:.0f} m/s, RMSE: {das_rmse:.0f} m/s")
print(f"DAS pass rate (within {THRESHOLD} m/s): {das_pass_rate:.1f}%")
print("="*70)