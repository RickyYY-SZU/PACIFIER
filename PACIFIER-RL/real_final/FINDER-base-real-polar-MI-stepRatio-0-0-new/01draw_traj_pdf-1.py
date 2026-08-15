import os
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
import matplotlib.cm as cm


def is_pacifier_method(method_name: str) -> bool:
    return method_name in ("PACIFIER", "finder")


def unified_method_name(src: str, raw_method: str) -> str:
    if src == "rl":
        if is_pacifier_method(raw_method):
            return "PACIFIER-RL"
        return raw_method

    if src == "greedy":
        return "PACIFIER-Greedy"

    return raw_method


def list_datasets(base_dir: str):
    if not os.path.exists(base_dir):
        return []
    return [f for f in os.listdir(base_dir) if os.path.isdir(os.path.join(base_dir, f))]


def read_traj_csv(traj_file: str):
    with open(traj_file, 'r') as f:
        first_line = f.readline().strip()

    if ',' in first_line:
        delimiter = ','
    elif '\t' in first_line:
        delimiter = '\t'
    else:
        delimiter = None

    df = pd.read_csv(traj_file, delimiter=delimiter, header=None)

    if df.shape[1] >= 3:
        x_col = 1
        y_col = 2
        has_extra_col = True
    else:
        x_col = 0
        y_col = 1
        has_extra_col = False

    if has_extra_col:
        first_col = df.iloc[:, 0]
        ratios = pd.to_numeric(df.iloc[:, x_col], errors='coerce')
        polar_indices = pd.to_numeric(df.iloc[:, y_col], errors='coerce')
    else:
        ratios = pd.to_numeric(df.iloc[:, x_col], errors='coerce')
        polar_indices = pd.to_numeric(df.iloc[:, y_col], errors='coerce')
        first_col = None

    valid_mask = ratios.notna() & polar_indices.notna()
    valid_ratios = ratios[valid_mask].values
    valid_polar = polar_indices[valid_mask].values

    if first_col is not None:
        first_col = first_col[valid_mask].values

    return has_extra_col, first_col, valid_ratios, valid_polar


def standardize_to_ratio_1(valid_ratios, valid_polar, first_col=None):
    if len(valid_ratios) == 0:
        return None, np.array([]), np.array([]), ["无有效数据"]

    final_ratio = valid_ratios[-1]
    needs_append_1_0 = False
    interpolation_needed = False
    interpolation_point = None
    plot_first = None

    if final_ratio < 1:
        needs_append_1_0 = True
        plot_ratios = np.append(valid_ratios, 1.0)
        plot_polar = np.append(valid_polar, 0.0)
        if first_col is not None:
            plot_first = np.append(first_col, first_col[-1])

    elif final_ratio > 1:
        last_idx = np.where(valid_ratios <= 1)[0]
        if len(last_idx) > 0:
            last_idx = last_idx[-1]

            if valid_ratios[last_idx] == 1.0:
                plot_ratios = valid_ratios[:last_idx + 1]
                plot_polar = valid_polar[:last_idx + 1]
                if first_col is not None:
                    plot_first = first_col[:last_idx + 1]
            else:
                r1, r2 = valid_ratios[last_idx], valid_ratios[last_idx + 1]
                p1, p2 = valid_polar[last_idx], valid_polar[last_idx + 1]
                t = (1.0 - r1) / (r2 - r1)
                interpolated_polar = p1 + t * (p2 - p1)

                plot_ratios = np.append(valid_ratios[:last_idx + 1], 1.0)
                plot_polar = np.append(valid_polar[:last_idx + 1], interpolated_polar)

                if first_col is not None:
                    f1 = first_col[last_idx]
                    f2 = first_col[last_idx + 1]
                    interpolated_first = f1 + t * (f2 - f1) if isinstance(f1, (int, float, np.integer, np.floating)) else f1
                    plot_first = np.append(first_col[:last_idx + 1], interpolated_first)

                interpolation_needed = True
                interpolation_point = (1.0, interpolated_polar)
        else:
            plot_ratios = np.array([0.0, 1.0])
            plot_polar = np.array([valid_polar[0], 0.0])
            if first_col is not None:
                plot_first = np.array([first_col[0], first_col[0]])
            needs_append_1_0 = True

    else:
        plot_ratios = valid_ratios
        plot_polar = valid_polar
        if first_col is not None:
            plot_first = first_col

    process_info = []
    if needs_append_1_0:
        process_info.append("补充了(1, 0)点")
    if interpolation_needed and interpolation_point is not None:
        process_info.append(f"插值了ratio=1的点: polar_index={interpolation_point[1]:.6f}")

    return plot_first, plot_ratios, plot_polar, process_info


# ----------------------------
# 下面是“好看版”的关键改动
# ----------------------------

def pretty_method_style(method_name: str, fallback_color):
    """
    给不同方法设定更有层次的样式：
    - PACIFIER-RL: 最突出
    - PACIFIER-Greedy: 次突出
    - 其他 baseline: 更克制
    """
    if method_name == "PACIFIER-RL":
        return {
            "color": "#d62728",   # 深红
            "linewidth": 3.2,
            "linestyle": "-",
            "alpha": 0.98,
            "zorder": 5,
        }
    elif method_name == "PACIFIER-Greedy":
        return {
            "color": "#1f77b4",   # 蓝
            "linewidth": 2.8,
            "linestyle": "--",
            "alpha": 0.95,
            "zorder": 4,
        }
    else:
        return {
            "color": fallback_color,
            "linewidth": 2.0,
            "linestyle": "-",
            "alpha": 0.82,
            "zorder": 2,
        }


def beautify_axes(ax):
    # 去掉难看的上/右边框
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    # 边框细一点
    ax.spines["left"].set_linewidth(1.0)
    ax.spines["bottom"].set_linewidth(1.0)

    # 网格更柔和
    ax.grid(True, linestyle="--", linewidth=0.8, alpha=0.22)

    # 刻度更舒服
    ax.tick_params(axis='both', which='major', labelsize=11, width=0.8, length=4)

    # 背景纯白
    ax.set_facecolor("white")


def get_method_colors(all_methods):
    """
    给 baseline 分配一组更柔和、适合论文的颜色。
    PACIFIER 系列颜色固定，不走这里。
    """
    base_palette = [
        "#4c78a8", "#f58518", "#54a24b", "#e45756",
        "#72b7b2", "#b279a2", "#ff9da6", "#9d755d",
        "#bab0ac", "#8c8c8c", "#2f4b7c", "#a05195",
        "#665191", "#d45087", "#f95d6a", "#ffa600"
    ]

    non_pac_methods = [m for m in all_methods if m not in ("PACIFIER-RL", "PACIFIER-Greedy")]
    method_colors = {}

    for i, method in enumerate(non_pac_methods):
        method_colors[method] = base_palette[i % len(base_palette)]

    # PACIFIER 固定高亮色
    method_colors["PACIFIER-RL"] = "#d62728"
    method_colors["PACIFIER-Greedy"] = "#1f77b4"

    return method_colors


def method_sort_key(name: str):
    """
    控制图例/绘图顺序：
    baseline 在前，PACIFIER-Greedy 倒二，PACIFIER-RL 最后
    """
    if name == "PACIFIER-Greedy":
        return (1, name)
    if name == "PACIFIER-RL":
        return (2, name)
    return (0, name.lower())


def plot_trajectories():
    pdf_dir = "./traj_pdf/"
    os.makedirs(pdf_dir, exist_ok=True)

    final_dir = "./traj_result_final/"
    os.makedirs(final_dir, exist_ok=True)

    data_dir_rl = "./traj_result/"
    data_dir_greedy = "./traj_result_greedy/"

    if not os.path.exists(data_dir_rl):
        print(f"错误: 目录 {data_dir_rl} 不存在")
        return

    greedy_exists = os.path.exists(data_dir_greedy)

    rl_datasets = set(list_datasets(data_dir_rl))
    greedy_datasets = set(list_datasets(data_dir_greedy)) if greedy_exists else set()
    dataset_folders = sorted(list(rl_datasets | greedy_datasets))

    if not dataset_folders:
        print("错误: 未找到任何数据集文件夹")
        return

    print("正在统计所有方法（整合 RL + Greedy）...")
    all_methods = set()

    for dataset in rl_datasets:
        dataset_path = os.path.join(data_dir_rl, dataset)
        method_folders = [f for f in os.listdir(dataset_path)
                          if os.path.isdir(os.path.join(dataset_path, f))]
        for m in method_folders:
            all_methods.add(unified_method_name("rl", m))

    if greedy_exists:
        for dataset in greedy_datasets:
            dataset_path = os.path.join(data_dir_greedy, dataset)
            method_folders = [f for f in os.listdir(dataset_path)
                              if os.path.isdir(os.path.join(dataset_path, f))]
            for m in method_folders:
                if is_pacifier_method(m):
                    all_methods.add(unified_method_name("greedy", m))

    all_methods = sorted(list(all_methods))
    method_colors = get_method_colors(all_methods)

    print(f"找到 {len(all_methods)} 个唯一方法: {all_methods}")
    print("方法颜色分配:")
    for method, color in method_colors.items():
        print(f"  {method}: {color}")

    for dataset in dataset_folders:
        print(f"\n处理数据集: {dataset}")

        final_dataset_dir = os.path.join(final_dir, dataset)
        os.makedirs(final_dataset_dir, exist_ok=True)

        # 更紧凑、更适合论文插图
        fig, ax = plt.subplots(figsize=(8.8, 5.8), dpi=200)
        plotted_methods = []
        curves = {}

        # ---------- 1) RL ----------
        if dataset in rl_datasets:
            dataset_path = os.path.join(data_dir_rl, dataset)
            method_folders = [f for f in os.listdir(dataset_path)
                              if os.path.isdir(os.path.join(dataset_path, f))]

            for raw_method in sorted(method_folders):
                method_path = os.path.join(dataset_path, raw_method)
                traj_file = os.path.join(method_path, "traj.csv")
                if not os.path.exists(traj_file):
                    print(f"警告: 文件 {traj_file} 不存在")
                    continue

                final_method = unified_method_name("rl", raw_method)

                try:
                    has_extra_col, first_col, valid_ratios, valid_polar = read_traj_csv(traj_file)
                    if len(valid_ratios) == 0:
                        print(f"警告: {traj_file} 中没有有效数据")
                        continue

                    plot_first, plot_ratios, plot_polar, process_info = standardize_to_ratio_1(
                        valid_ratios, valid_polar, first_col if has_extra_col else None
                    )

                    final_method_dir = os.path.join(final_dataset_dir, final_method)
                    os.makedirs(final_method_dir, exist_ok=True)
                    final_traj_file = os.path.join(final_method_dir, "traj.csv")

                    if has_extra_col and plot_first is not None:
                        standardized_df = pd.DataFrame({
                            "col0": plot_first,
                            "ratio": plot_ratios,
                            "polar_index": plot_polar
                        })
                    else:
                        standardized_df = pd.DataFrame({
                            "ratio": plot_ratios,
                            "polar_index": plot_polar
                        })

                    standardized_df.to_csv(final_traj_file, index=False, header=False)

                    if process_info:
                        print(f"标准化处理: {final_method} ({'，'.join(process_info)})")
                    print(f"保存标准化轨迹: {final_traj_file} ({len(plot_ratios)}个点)")

                    curves[final_method] = (plot_ratios, plot_polar)
                    print(f"成功处理(RL): {raw_method} -> {final_method}")

                except Exception as e:
                    print(f"处理文件 {traj_file} 时出错: {e}")
                    continue

        # ---------- 2) Greedy ----------
        if greedy_exists and dataset in greedy_datasets:
            dataset_path = os.path.join(data_dir_greedy, dataset)
            method_folders = [f for f in os.listdir(dataset_path)
                              if os.path.isdir(os.path.join(dataset_path, f))]

            greedy_pac_methods = [m for m in method_folders if is_pacifier_method(m)]
            if len(greedy_pac_methods) == 0:
                print(f"提示: greedy 数据集 {dataset} 下没有找到 PACIFIER 方法文件夹")
            else:
                greedy_pac_methods.sort(key=lambda x: 0 if x == "PACIFIER" else 1)
                raw_method = greedy_pac_methods[0]

                method_path = os.path.join(dataset_path, raw_method)
                traj_file = os.path.join(method_path, "traj.csv")

                if os.path.exists(traj_file):
                    final_method = unified_method_name("greedy", raw_method)

                    try:
                        has_extra_col, first_col, valid_ratios, valid_polar = read_traj_csv(traj_file)
                        if len(valid_ratios) > 0:
                            plot_first, plot_ratios, plot_polar, process_info = standardize_to_ratio_1(
                                valid_ratios, valid_polar, first_col if has_extra_col else None
                            )

                            final_method_dir = os.path.join(final_dataset_dir, final_method)
                            os.makedirs(final_method_dir, exist_ok=True)
                            final_traj_file = os.path.join(final_method_dir, "traj.csv")

                            if has_extra_col and plot_first is not None:
                                standardized_df = pd.DataFrame({
                                    "col0": plot_first,
                                    "ratio": plot_ratios,
                                    "polar_index": plot_polar
                                })
                            else:
                                standardized_df = pd.DataFrame({
                                    "ratio": plot_ratios,
                                    "polar_index": plot_polar
                                })

                            standardized_df.to_csv(final_traj_file, index=False, header=False)

                            curves[final_method] = (plot_ratios, plot_polar)
                            print(f"成功处理(Greedy): {raw_method} -> {final_method}")

                    except Exception as e:
                        print(f"处理文件 {traj_file} 时出错: {e}")

        if len(curves) == 0:
            print(f"警告: 数据集 {dataset} 没有成功绘制任何曲线")
            plt.close(fig)
            continue

        # 按视觉优先级排序
        sorted_methods = sorted(curves.keys(), key=method_sort_key)

        for method in sorted_methods:
            plot_ratios, plot_polar = curves[method]
            fallback_color = method_colors.get(method, "#666666")
            style = pretty_method_style(method, fallback_color)

            ax.plot(
                plot_ratios,
                plot_polar,
                label=method,
                color=style["color"],
                linewidth=style["linewidth"],
                linestyle=style["linestyle"],
                alpha=style["alpha"],
                zorder=style["zorder"],
                solid_capstyle="round"
            )
            plotted_methods.append(method)

        beautify_axes(ax)

        ax.set_xlabel("Intervention Ratio", fontsize=13, fontweight="semibold")
        ax.set_ylabel("Polarization Index", fontsize=13, fontweight="semibold")
        ax.set_title(dataset, fontsize=15, fontweight="bold", pad=12)

        ax.set_xlim(0, 1)

        # 自动留一点顶部空间，避免最高点贴边
        all_y = np.concatenate([curves[m][1] for m in curves])
        y_max = np.max(all_y) if len(all_y) > 0 else 1.0
        ax.set_ylim(bottom=0, top=y_max * 1.08 if y_max > 0 else 1.0)

        # 图例更紧凑
        legend = ax.legend(
            loc="upper right",
            fontsize=9.5,
            frameon=True,
            fancybox=True,
            framealpha=0.92,
            edgecolor="#dddddd",
            ncol=1
        )
        legend.get_frame().set_linewidth(0.8)

        plt.tight_layout()

        output_file = os.path.join(pdf_dir, f"{dataset}.pdf")
        plt.savefig(output_file, bbox_inches="tight")
        plt.close(fig)

        print(f"已保存图表: {output_file}, 包含 {len(plotted_methods)} 条曲线")

        summary_file = os.path.join(final_dataset_dir, "processing_summary.txt")
        with open(summary_file, "w", encoding="utf-8") as f:
            f.write(f"数据集: {dataset}\n")
            f.write(f"处理方法数量: {len(plotted_methods)}\n")
            f.write(f"处理方法: {', '.join(plotted_methods)}\n")
            f.write(f"处理时间: {pd.Timestamp.now()}\n")
            f.write("\n标准化处理说明:\n")
            f.write("1. 所有轨迹的ratio范围被标准化到[0, 1]\n")
            f.write("2. 如果最后一点ratio<1，补充(1, 0)点\n")
            f.write("3. 如果轨迹超过ratio=1，会截断或插值到ratio=1\n")
            f.write("4. 标准化后的文件保存在 traj_result_final/数据集/方法/traj.csv\n")
            f.write("\n整合说明:\n")
            f.write("A. traj_result/ 中的 PACIFIER/finder 被重命名为 PACIFIER-RL\n")
            f.write("B. traj_result_greedy/ 仅提取 PACIFIER/finder，被重命名为 PACIFIER-Greedy\n")


if __name__ == "__main__":
    print("开始处理轨迹数据...")
    print("=" * 60)

    plot_trajectories()

    print("\n" + "=" * 60)
    print("所有图表生成完成！")