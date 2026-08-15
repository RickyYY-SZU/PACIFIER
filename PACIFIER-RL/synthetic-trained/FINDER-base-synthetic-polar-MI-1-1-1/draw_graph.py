#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
自适应权重可视化工具 - 支持任意权重值的热力图显示
"""

import os
import argparse
import numpy as np
import networkx as nx
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap


def visualize_graph(data_root: str, cost: str, range_name: str = None, graph_index: int = None):
    """
    可视化图数据 - 自适应权重显示
    """
    # 自动检测可用范围
    if range_name is None:
        ranges = detect_ranges(data_root, cost)
        if not ranges:
            print("错误: 未找到可用的数据范围")
            return
        range_name = ranges[0]  # 使用第一个可用范围

    # 构建路径并验证
    graph_path = build_graph_path(data_root, cost, range_name, graph_index)
    if not graph_path or not os.path.exists(graph_path):
        print(f"错误: 图文件不存在 {graph_path}")
        return

    print(f"正在可视化: {graph_path}")

    # 读取并分析图数据
    g, weights = load_and_analyze_graph(graph_path)
    if g is None:
        return

    # 创建可视化
    create_visualization(g, weights, range_name, graph_index)


def detect_ranges(data_root: str, cost: str):
    """检测可用的数据范围"""
    base_dir = os.path.join(data_root, cost)
    if not os.path.exists(base_dir):
        return []

    return [d for d in os.listdir(base_dir)
            if os.path.isdir(os.path.join(base_dir, d))]


def build_graph_path(data_root: str, cost: str, range_name: str, graph_index: int = None):
    """构建图文件路径"""
    graph_dir = os.path.join(data_root, cost, range_name)

    if graph_index is not None:
        return os.path.join(graph_dir, f"g_{graph_index}")
    else:
        # 随机选择图文件
        graph_files = [f for f in os.listdir(graph_dir) if f.startswith("g_")]
        return os.path.join(graph_dir, np.random.choice(graph_files)) if graph_files else None


def load_and_analyze_graph(graph_path: str):
    """读取图数据并分析权重分布"""
    try:
        g = nx.read_gml(graph_path)
        weights = np.array([g.nodes[node].get('weight', 0) for node in g.nodes()])

        # 权重统计
        weight_stats = {
            'min': np.min(weights),
            'max': np.max(weights),
            'mean': np.mean(weights),
            'std': np.std(weights)
        }

        print(f"权重统计: 最小值={weight_stats['min']:.3f}, 最大值={weight_stats['max']:.3f}, "
              f"均值={weight_stats['mean']:.3f}, 标准差={weight_stats['std']:.3f}")

        return g, weights

    except Exception as e:
        print(f"读取图数据错误: {e}")
        return None, None


def create_visualization(g, weights, range_name, graph_index):
    """创建自适应权重可视化"""
    # 创建颜色映射 - 基于权重范围动态调整
    vmin, vmax = np.min(weights), np.max(weights)

    # 创建红蓝渐变色系，中性色为白色
    cmap = LinearSegmentedColormap.from_list('red_blue', ['blue', 'white', 'red'])

    # 节点大小基于度动态调整
    degrees = np.array([g.degree(node) for node in g.nodes()])
    node_sizes = 50 + (degrees - np.min(degrees)) / (np.max(degrees) - np.min(degrees)) * 200

    # 创建布局
    pos = nx.spring_layout(g, seed=42, iterations=50)

    # 创建图形
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))

    # 子图1: 网络结构可视化
    nodes = nx.draw_networkx_nodes(g, pos, ax=ax1,
                                   node_color=weights,
                                   node_size=node_sizes,
                                   cmap=cmap,
                                   vmin=vmin, vmax=vmax,
                                   alpha=0.8)

    nx.draw_networkx_edges(g, pos, ax=ax1, alpha=0.3, width=0.8)

    # 添加颜色条
    plt.colorbar(nodes, ax=ax1, label='节点权重')
    ax1.set_title(f'网络结构 - {range_name}' + (f' [图{graph_index}]' if graph_index else ''))
    ax1.axis('off')

    # 子图2: 权重分布直方图
    ax2.hist(weights, bins=20, alpha=0.7, color='lightblue', edgecolor='black')
    ax2.axvline(np.mean(weights), color='red', linestyle='--', label=f'均值: {np.mean(weights):.3f}')
    ax2.set_xlabel('节点权重')
    ax2.set_ylabel('节点数量')
    ax2.set_title('权重分布直方图')
    ax2.legend()
    ax2.grid(alpha=0.3)

    plt.tight_layout()
    plt.show()

    # 打印详细信息
    print_summary(g, weights)


def print_summary(g, weights):
    """打印图数据摘要"""
    print(f"\n=== 图数据摘要 ===")
    print(f"节点数量: {len(g.nodes())}")
    print(f"边数量: {len(g.edges())}")
    print(f"图密度: {nx.density(g):.4f}")

    # 权重分布统计
    unique_weights = np.unique(weights)
    print(f"唯一权重值数量: {len(unique_weights)}")
    print(f"权重范围: [{np.min(weights):.3f}, {np.max(weights):.3f}]")

    # 显示最常见的权重值
    if len(unique_weights) <= 10:
        for w in sorted(unique_weights):
            count = np.sum(weights == w)
            print(f"  权重 {w:.3f}: {count} 个节点 ({count / len(weights) * 100:.1f}%)")


def main():
    parser = argparse.ArgumentParser(description="自适应权重图可视化工具")
    parser.add_argument("--root", default="./data/synthetic", help="数据根目录")
    parser.add_argument("--cost", default="random_cost", help="成本类型")
    parser.add_argument("--range", help="指定范围，如 '30-50'")
    parser.add_argument("--index", type=int, help="指定图索引")

    args = parser.parse_args()

    visualize_graph(args.root, args.cost, getattr(args, 'range'), args.index)


if __name__ == "__main__":
    main()