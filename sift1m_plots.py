#!/usr/bin/env python3
"""
SIFT1M 基准测试可视化：固定精筛比例下，recall 和延迟随聚类数变化
"""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager

# 数据：精筛 1% 和 2% 的向量
n_clusters = [100, 1000, 10000]

# 精筛 1%
recall_1pct = [0.570, 0.871, 0.967]
latency_1pct = [47.5338, 48.9697, 81.5565]

# 精筛 2%
recall_2pct = [0.748, 0.945, 0.989]
latency_2pct = [61.725, 67.5857, 146.726]

# 设置中文字体：显式加载 Noto Sans CJK（含中英文）
font_path = '/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc'
try:
    font_manager.fontManager.addfont(font_path)
    prop = font_manager.FontProperties(fname=font_path)
    plt.rcParams['font.sans-serif'] = [prop.get_name()] + plt.rcParams['font.sans-serif']
except Exception:
    pass
plt.rcParams['axes.unicode_minus'] = False

fig, axes = plt.subplots(1, 2, figsize=(12, 5))

# ========== 图1：Recall vs 聚类数 ==========
ax1 = axes[0]
ax1.plot(n_clusters, recall_1pct, 'o-', label='精筛 1%', linewidth=2, markersize=8)
ax1.plot(n_clusters, recall_2pct, 's-', label='精筛 2%', linewidth=2, markersize=8)
ax1.set_xscale('log')
ax1.set_xlabel('聚类数 (n_clusters)', fontsize=12)
ax1.set_ylabel('Recall', fontsize=12)
ax1.set_title('Recall vs 聚类数 (SIFT1M)', fontsize=14)
ax1.legend(loc='lower right', fontsize=10)
ax1.grid(True, alpha=0.3)
ax1.set_xticks(n_clusters)
ax1.set_xticklabels([str(x) for x in n_clusters])

# ========== 图2：延迟 vs 聚类数 ==========
ax2 = axes[1]
ax2.plot(n_clusters, latency_1pct, 'o-', label='精筛 1%', linewidth=2, markersize=8)
ax2.plot(n_clusters, latency_2pct, 's-', label='精筛 2%', linewidth=2, markersize=8)
ax2.set_xscale('log')
ax2.set_xlabel('聚类数 (n_clusters)', fontsize=12)
ax2.set_ylabel('延迟 (ms)', fontsize=12)
ax2.set_title('延迟 vs 聚类数 (SIFT1M)', fontsize=14)
ax2.legend(loc='upper left', fontsize=10)
ax2.grid(True, alpha=0.3)
ax2.set_xticks(n_clusters)
ax2.set_xticklabels([str(x) for x in n_clusters])

plt.tight_layout()
out_path = '/home/diy/lzx/InSituANN/sift1m_benchmark_plots.png'
plt.savefig(out_path, dpi=150, bbox_inches='tight')
print(f"Saved to {out_path}")
plt.close()
