#!/usr/bin/env python3
"""
可视化 GT Top-k 邻居集中程度分析结果

用法:
    python plot_gt_neighbor_dispersion.py <csv_file>
    python plot_gt_neighbor_dispersion.py gt_neighbor_dispersion_10M.csv
"""

import sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

def load_data(csv_path):
    """加载 CSV 数据"""
    df = pd.read_csv(csv_path)
    return df

def plot_histograms(df, output_dir):
    """绘制各指标的分布直方图"""
    fig, axes = plt.subplots(2, 3, figsize=(15, 10))
    fig.suptitle('GT Top-k Neighbor Dispersion Distributions', fontsize=14)

    metrics = [
        ('max_pw_dist', 'Max Pairwise Distance'),
        ('mean_pw_dist', 'Mean Pairwise Distance'),
        ('pw_dist_cv', 'Pairwise Distance CV'),
        ('radius_ratio', 'Radius Ratio'),
        ('centroid_dist', 'Centroid Distance'),
        ('anomaly_ratio', 'Anomaly Ratio')
    ]

    for idx, (col, title) in enumerate(metrics):
        ax = axes[idx // 3, idx % 3]
        if col in df.columns:
            data = df[col].dropna()
            ax.hist(data, bins=50, alpha=0.7, color='steelblue', edgecolor='black')
            ax.axvline(data.median(), color='red', linestyle='--', label=f'Median: {data.median():.3f}')
            ax.axvline(data.mean(), color='green', linestyle='--', label=f'Mean: {data.mean():.3f}')
            ax.set_xlabel(title)
            ax.set_ylabel('Count')
            ax.legend()
            ax.grid(True, alpha=0.3)

    plt.tight_layout()
    output_path = output_dir / 'dispersion_histograms.png'
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    print(f'Saved: {output_path}')
    plt.close()

def plot_scatter_analysis(df, output_dir):
    """绘制散点图分析关系"""
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    fig.suptitle('GT Neighbor Dispersion Scatter Analysis', fontsize=14)

    # 图1: Centroid Distance vs Max Pairwise Distance
    ax = axes[0]
    if 'centroid_dist' in df.columns and 'max_pw_dist' in df.columns:
        ax.scatter(df['centroid_dist'], df['max_pw_dist'], alpha=0.3, s=10)
        ax.set_xlabel('Centroid Distance')
        ax.set_ylabel('Max Pairwise Distance')
        ax.set_title('Centroid Distance vs Max Pairwise Distance')
        ax.grid(True, alpha=0.3)

        # 计算相关系数
        corr = df['centroid_dist'].corr(df['max_pw_dist'])
        ax.text(0.05, 0.95, f'Correlation: {corr:.3f}', transform=ax.transAxes,
                bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))

    # 图2: Anomaly Ratio vs Radius Ratio (按 CV 着色)
    ax = axes[1]
    if 'anomaly_ratio' in df.columns and 'radius_ratio' in df.columns and 'pw_dist_cv' in df.columns:
        scatter = ax.scatter(df['anomaly_ratio'], df['radius_ratio'],
                           c=df['pw_dist_cv'], cmap='viridis', alpha=0.5, s=10)
        ax.set_xlabel('Anomaly Ratio')
        ax.set_ylabel('Radius Ratio')
        ax.set_title('Anomaly vs Radius Ratio (colored by CV)')
        ax.grid(True, alpha=0.3)
        plt.colorbar(scatter, ax=ax, label='Pairwise Distance CV')

    plt.tight_layout()
    output_path = output_dir / 'dispersion_scatter.png'
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    print(f'Saved: {output_path}')
    plt.close()

def plot_neighbor_distance_curves(df, output_dir, max_queries=100):
    """绘制邻居距离随排名变化的曲线"""
    # 找出 neighbor_i_dist 列
    neighbor_cols = [col for col in df.columns if col.startswith('neighbor_') and col.endswith('_dist')]
    if len(neighbor_cols) < 2:
        print("Not enough neighbor distance columns found")
        return

    neighbor_cols = sorted(neighbor_cols, key=lambda x: int(x.split('_')[1]))

    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    fig.suptitle('GT Top-k Neighbor Distance Curves', fontsize=14)

    # 图1: 每个 query 的邻居距离曲线（抽样）
    ax = axes[0]
    n_queries = min(max_queries, len(df))
    sample_indices = np.random.choice(len(df), n_queries, replace=False)

    for idx in sample_indices:
        distances = [df.iloc[idx][col] for col in neighbor_cols]
        ax.plot(range(1, len(distances) + 1), distances, alpha=0.3, color='steelblue', linewidth=0.5)

    # 绘制平均线
    mean_distances = [df[col].mean() for col in neighbor_cols]
    ax.plot(range(1, len(mean_distances) + 1), mean_distances,
            color='red', linewidth=2, label='Mean', marker='o')

    # 绘制 P90 线
    p90_distances = [df[col].quantile(0.9) for col in neighbor_cols]
    ax.plot(range(1, len(p90_distances) + 1), p90_distances,
            color='orange', linewidth=2, linestyle='--', label='P90', marker='s')

    ax.set_xlabel('Neighbor Rank (1 = closest)')
    ax.set_ylabel('Distance to Query')
    ax.set_title(f'Neighbor Distance vs Rank (showing {n_queries} random queries)')
    ax.legend()
    ax.grid(True, alpha=0.3)

    # 图2: 邻居间距离差异（连续邻居之间的距离）
    ax = axes[1]
    diff_cols = []
    for i in range(len(neighbor_cols) - 1):
        col_name = f'diff_{i+1}_{i+2}'
        df[col_name] = df[neighbor_cols[i+1]] - df[neighbor_cols[i]]
        diff_cols.append(col_name)

    mean_diffs = [df[col].mean() for col in diff_cols]
    std_diffs = [df[col].std() for col in diff_cols]
    x_pos = range(1, len(mean_diffs) + 1)

    ax.bar(x_pos, mean_diffs, yerr=std_diffs, alpha=0.7, color='steelblue',
           capsize=5, error_kw={'alpha': 0.5})
    ax.set_xlabel('Neighbor Pair (i, i+1)')
    ax.set_ylabel('Distance Difference')
    ax.set_title('Distance Gap Between Consecutive Neighbors')
    ax.grid(True, alpha=0.3, axis='y')

    plt.tight_layout()
    output_path = output_dir / 'neighbor_distance_curves.png'
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    print(f'Saved: {output_path}')
    plt.close()

def plot_heatmap_sample(df, output_dir, n_queries=10):
    """绘制部分 query 的邻居间距离热力图"""
    neighbor_cols = [col for col in df.columns if col.startswith('neighbor_') and col.endswith('_dist')]
    if len(neighbor_cols) < 2:
        return

    # 选择有代表性的 queries（异常比例高和低的）
    if 'anomaly_ratio' in df.columns:
        high_anomaly = df.nlargest(n_queries//2, 'anomaly_ratio').index
        low_anomaly = df.nsmallest(n_queries//2, 'anomaly_ratio').index
        sample_indices = list(high_anomaly) + list(low_anomaly)
    else:
        sample_indices = np.random.choice(len(df), n_queries, replace=False)

    # 创建热力图数据（计算这些 queries 的邻居间两两距离）
    fig, axes = plt.subplots(2, n_queries//2, figsize=(16, 8))
    fig.suptitle('Neighbor Pairwise Distance Heatmap (Sample Queries)', fontsize=14)

    for idx, query_idx in enumerate(sample_indices[:n_queries]):
        ax = axes[idx // (n_queries//2), idx % (n_queries//2)]

        # 获取这个 query 的邻居距离
        distances = [df.iloc[query_idx][col] for col in neighbor_cols]

        # 计算两两距离矩阵（近似）
        k = len(distances)
        dist_matrix = np.zeros((k, k))
        for i in range(k):
            for j in range(k):
                # 用绝对差值近似向量空间距离
                dist_matrix[i, j] = abs(distances[i] - distances[j])

        im = ax.imshow(dist_matrix, cmap='hot', interpolation='nearest')
        ax.set_title(f'Query {query_idx}')
        ax.set_xlabel('Neighbor Rank')
        ax.set_ylabel('Neighbor Rank')

        # 添加异常比例标注
        if 'anomaly_ratio' in df.columns:
            anomaly = df.iloc[query_idx]['anomaly_ratio']
            ax.text(0.5, -0.15, f'Anomaly: {anomaly:.2f}',
                   transform=ax.transAxes, ha='center', fontsize=8)

    plt.colorbar(im, ax=axes, label='Approx. Distance')
    plt.tight_layout()
    output_path = output_dir / 'neighbor_heatmap_sample.png'
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    print(f'Saved: {output_path}')
    plt.close()

def print_statistics(df):
    """打印关键统计信息"""
    print("\n" + "="*60)
    print("GT Neighbor Dispersion Statistics Summary")
    print("="*60)

    metrics = [
        'max_pw_dist', 'mean_pw_dist', 'pw_dist_cv',
        'radius_ratio', 'anomaly_ratio', 'centroid_dist'
    ]

    for metric in metrics:
        if metric in df.columns:
            data = df[metric].dropna()
            print(f"\n{metric}:")
            print(f"  Mean: {data.mean():.4f}")
            print(f"  Median: {data.median():.4f}")
            print(f"  P90: {data.quantile(0.9):.4f}")
            print(f"  P95: {data.quantile(0.95):.4f}")
            print(f"  P99: {data.quantile(0.99):.4f}")
            print(f"  Max: {data.max():.4f}")

    # 异常 query 统计
    if 'anomaly_ratio' in df.columns:
        high_anomaly = (df['anomaly_ratio'] > 0.5).sum()
        print(f"\nHigh anomaly queries (>0.5): {high_anomaly} ({100*high_anomaly/len(df):.1f}%)")

    if 'pw_dist_cv' in df.columns:
        high_cv = (df['pw_dist_cv'] > 0.6).sum()
        print(f"High dispersion queries (CV>0.6): {high_cv} ({100*high_cv/len(df):.1f}%)")

    if 'radius_ratio' in df.columns:
        high_radius = (df['radius_ratio'] > 3.0).sum()
        print(f"High radius ratio queries (>3.0): {high_radius} ({100*high_radius/len(df):.1f}%)")

    print("\n" + "="*60)

def main():
    if len(sys.argv) < 2:
        print("Usage: python plot_gt_neighbor_dispersion.py <csv_file>")
        print("Example: python plot_gt_neighbor_dispersion.py gt_neighbor_dispersion_10M.csv")
        sys.exit(1)

    csv_path = Path(sys.argv[1])
    if not csv_path.exists():
        print(f"Error: File not found: {csv_path}")
        sys.exit(1)

    print(f"Loading data from: {csv_path}")
    df = load_data(csv_path)
    print(f"Loaded {len(df)} queries")

    # 创建输出目录 - 默认输出到 experiments/plots
    default_out = Path("experiments/plots")
    default_out.mkdir(parents=True, exist_ok=True)
    output_dir = default_out / f"plots_{csv_path.stem}"
    output_dir.mkdir(exist_ok=True)
    print(f"Output directory: {output_dir}")

    # 打印统计信息
    print_statistics(df)

    # 生成图表
    print("\nGenerating plots...")
    plot_histograms(df, output_dir)
    plot_scatter_analysis(df, output_dir)
    plot_neighbor_distance_curves(df, output_dir)
    plot_heatmap_sample(df, output_dir)

    print(f"\nAll plots saved to: {output_dir}")

if __name__ == '__main__':
    main()
