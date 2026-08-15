import os
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
import matplotlib.cm as cm


def is_pacifier_method(method_name: str) -> bool:
    """
    识别“PACIFIER方法”的文件夹名。
    你之前的代码用 method == 'finder' 显示为 'PACIFIER'，所以这里同时兼容：
      - 'PACIFIER'
      - 'finder'
    如你实际文件夹名就是 'PACIFIER'，也没问题。
    """
    return method_name in ("PACIFIER", "finder")


def unified_method_name(src: str, raw_method: str) -> str:
    """
    把不同来源的 method 统一成最终展示/输出用的 method 名。
    src:
      - 'rl'     : 来自 ./traj_result/（原始）
      - 'greedy' : 来自 ./traj_result_greedy/（只取 PACIFIER）
    """
    if src == "rl":
        if is_pacifier_method(raw_method):
            return "PACIFIER-RL"
        # 其它方法不变
        return raw_method

    if src == "greedy":
        # greedy 只会被调用在 PACIFIER 上
        return "PACIFIER-Greedy"

    # fallback
    return raw_method


def list_datasets(base_dir: str):
    if not os.path.exists(base_dir):
        return []
    return [f for f in os.listdir(base_dir) if os.path.isdir(os.path.join(base_dir, f))]


def read_traj_csv(traj_file: str):
    """
    读取 traj.csv，兼容逗号/制表符分隔、2列/3列（带额外列）格式。
    返回：
      has_extra_col(bool), first_col(np.ndarray or None), ratios(np.ndarray), polar(np.ndarray)
    """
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
    """
    保持你原来的逻辑：
      - final_ratio < 1: 追加 (1,0)
      - final_ratio > 1: 截断或插值到 ratio=1
      - final_ratio == 1: 原样
    返回：
      plot_first(or None), plot_ratios, plot_polar, process_info(list[str])
    """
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
                    interpolated_first = f1 + t * (f2 - f1) if isinstance(f1, (int, float)) else f1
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


def plot_trajectories():
    # 输出目录
    pdf_dir = './traj_pdf/'
    os.makedirs(pdf_dir, exist_ok=True)

    final_dir = './traj_result_final/'
    os.makedirs(final_dir, exist_ok=True)

    # 两个输入目录
    data_dir_rl = './traj_result/'
    data_dir_greedy = './traj_result_greedy/'

    if not os.path.exists(data_dir_rl):
        print(f"错误: 目录 {data_dir_rl} 不存在")
        return

    # greedy 可选：不存在就只画 RL 的
    greedy_exists = os.path.exists(data_dir_greedy)

    # 收集数据集：以 RL 为主；如果 greedy 有额外数据集，也合并进来
    rl_datasets = set(list_datasets(data_dir_rl))
    greedy_datasets = set(list_datasets(data_dir_greedy)) if greedy_exists else set()
    dataset_folders = sorted(list(rl_datasets | greedy_datasets))

    if not dataset_folders:
        print("错误: 未找到任何数据集文件夹")
        return

    # 第一步：统计最终“统一后的方法名”（用于颜色固定）
    print("正在统计所有方法（整合 RL + Greedy）...")
    all_methods = set()

    # RL：读取所有方法
    for dataset in rl_datasets:
        dataset_path = os.path.join(data_dir_rl, dataset)
        method_folders = [f for f in os.listdir(dataset_path)
                          if os.path.isdir(os.path.join(dataset_path, f))]
        for m in method_folders:
            all_methods.add(unified_method_name("rl", m))

    # Greedy：只读取 PACIFIER 方法
    if greedy_exists:
        for dataset in greedy_datasets:
            dataset_path = os.path.join(data_dir_greedy, dataset)
            method_folders = [f for f in os.listdir(dataset_path)
                              if os.path.isdir(os.path.join(dataset_path, f))]
            for m in method_folders:
                if is_pacifier_method(m):
                    all_methods.add(unified_method_name("greedy", m))

    # 排序确保一致性
    all_methods = sorted(list(all_methods))
    print(f"找到 {len(all_methods)} 个唯一方法: {all_methods}")

    # 固定颜色分配（保持你原有逻辑）
    colors = ['blue', 'red', 'green', 'orange', 'purple', 'brown',
              'pink', 'gray', 'olive', 'cyan', 'magenta', 'yellow',
              'navy', 'teal', 'coral', 'indigo', 'maroon', 'gold']

    if len(all_methods) > len(colors):
        cmap = cm.get_cmap('tab20', len(all_methods))
        method_colors = {method: cmap(i / len(all_methods)) for i, method in enumerate(all_methods)}
    else:
        method_colors = {method: colors[i] for i, method in enumerate(all_methods)}

    print("方法颜色分配:")
    for method, color in method_colors.items():
        print(f"  {method}: {color}")

    # 第二步：逐数据集绘图（合并 RL + Greedy）
    for dataset in dataset_folders:
        print(f"\n处理数据集: {dataset}")

        # 输出目录（标准化轨迹）
        final_dataset_dir = os.path.join(final_dir, dataset)
        os.makedirs(final_dataset_dir, exist_ok=True)

        plt.figure(figsize=(12, 8))
        plotted_methods = []

        # 用 dict 收集本数据集要画的“最终方法名 -> (plot_ratios, plot_polar)”
        # 避免重复（比如 RL 里也有同名方法）
        curves = {}

        # ---------- 1) RL 来源：读取所有方法 ----------
        if dataset in rl_datasets:
            dataset_path = os.path.join(data_dir_rl, dataset)
            method_folders = [f for f in os.listdir(dataset_path)
                              if os.path.isdir(os.path.join(dataset_path, f))]

            for raw_method in sorted(method_folders):
                method_path = os.path.join(dataset_path, raw_method)
                traj_file = os.path.join(method_path, 'traj.csv')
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

                    # 保存标准化轨迹到 final：使用“最终方法名”作为文件夹名
                    final_method_dir = os.path.join(final_dataset_dir, final_method)
                    os.makedirs(final_method_dir, exist_ok=True)
                    final_traj_file = os.path.join(final_method_dir, 'traj.csv')

                    if has_extra_col and plot_first is not None:
                        standardized_df = pd.DataFrame({
                            'col0': plot_first,
                            'ratio': plot_ratios,
                            'polar_index': plot_polar
                        })
                    else:
                        standardized_df = pd.DataFrame({
                            'ratio': plot_ratios,
                            'polar_index': plot_polar
                        })

                    standardized_df.to_csv(final_traj_file, index=False, header=False)

                    if process_info:
                        print(f"标准化处理: {final_method} ({'，'.join(process_info)})")
                    print(f"保存标准化轨迹: {final_traj_file} ({len(plot_ratios)}个点)")

                    curves[final_method] = (plot_ratios, plot_polar)

                    print(f"成功处理(RL): {raw_method} -> {final_method}, 原始点: {len(valid_ratios)}, 标准化后: {len(plot_ratios)}")

                except Exception as e:
                    print(f"处理文件 {traj_file} 时出错: {e}")
                    import traceback
                    traceback.print_exc()
                    continue

        # ---------- 2) Greedy 来源：只读取 PACIFIER 方法 ----------
        if greedy_exists and dataset in greedy_datasets:
            dataset_path = os.path.join(data_dir_greedy, dataset)
            method_folders = [f for f in os.listdir(dataset_path)
                              if os.path.isdir(os.path.join(dataset_path, f))]

            # 只提取 PACIFIER（或 finder）
            greedy_pac_methods = [m for m in method_folders if is_pacifier_method(m)]
            if len(greedy_pac_methods) == 0:
                print(f"提示: greedy 数据集 {dataset} 下没有找到 PACIFIER 方法文件夹（PACIFIER/finder）")
            else:
                # 如果同时存在 'PACIFIER' 和 'finder'，优先用 'PACIFIER'
                greedy_pac_methods.sort(key=lambda x: 0 if x == "PACIFIER" else 1)
                raw_method = greedy_pac_methods[0]

                method_path = os.path.join(dataset_path, raw_method)
                traj_file = os.path.join(method_path, 'traj.csv')
                if not os.path.exists(traj_file):
                    print(f"警告: 文件 {traj_file} 不存在")
                else:
                    final_method = unified_method_name("greedy", raw_method)

                    try:
                        has_extra_col, first_col, valid_ratios, valid_polar = read_traj_csv(traj_file)
                        if len(valid_ratios) == 0:
                            print(f"警告: {traj_file} 中没有有效数据")
                        else:
                            plot_first, plot_ratios, plot_polar, process_info = standardize_to_ratio_1(
                                valid_ratios, valid_polar, first_col if has_extra_col else None
                            )

                            final_method_dir = os.path.join(final_dataset_dir, final_method)
                            os.makedirs(final_method_dir, exist_ok=True)
                            final_traj_file = os.path.join(final_method_dir, 'traj.csv')

                            if has_extra_col and plot_first is not None:
                                standardized_df = pd.DataFrame({
                                    'col0': plot_first,
                                    'ratio': plot_ratios,
                                    'polar_index': plot_polar
                                })
                            else:
                                standardized_df = pd.DataFrame({
                                    'ratio': plot_ratios,
                                    'polar_index': plot_polar
                                })

                            standardized_df.to_csv(final_traj_file, index=False, header=False)

                            if process_info:
                                print(f"标准化处理: {final_method} ({'，'.join(process_info)})")
                            print(f"保存标准化轨迹: {final_traj_file} ({len(plot_ratios)}个点)")

                            curves[final_method] = (plot_ratios, plot_polar)

                            print(f"成功处理(Greedy): {raw_method} -> {final_method}, 原始点: {len(valid_ratios)}, 标准化后: {len(plot_ratios)}")

                    except Exception as e:
                        print(f"处理文件 {traj_file} 时出错: {e}")
                        import traceback
                        traceback.print_exc()

        # ---------- 绘制整合后的曲线 ----------
        if len(curves) == 0:
            print(f"警告: 数据集 {dataset} 没有成功绘制任何曲线")
            plt.close()
            continue

        # 按最终方法名排序绘制（你也可以在这里强制 PACIFIER-Greedy 倒二、PACIFIER-RL 倒一）
        # 这里按字母序绘制即可；如果你想固定顺序，我也可以按你之前的规则改。
        for method in sorted(curves.keys()):
            plot_ratios, plot_polar = curves[method]
            line_color = method_colors.get(method, 'black')
            plt.plot(plot_ratios, plot_polar, color=line_color, label=method, linewidth=2)
            plotted_methods.append(method)

        plt.xlabel('ratio', fontsize=12)
        plt.ylabel('polar_index', fontsize=12)
        plt.title(f'Trajectory - {dataset}', fontsize=14, fontweight='bold')
        plt.xlim(0, 1)
        plt.grid(True, alpha=0.3, linestyle='--')

        if plotted_methods:
            plt.legend(loc='best', fontsize=10)

        output_file = os.path.join(pdf_dir, f"{dataset}.pdf")
        plt.savefig(output_file, bbox_inches='tight')
        plt.close()

        print(f"已保存图表: {output_file}, 包含 {len(plotted_methods)} 条曲线")
        print(f"本数据集方法: {', '.join(plotted_methods)}")

        summary_file = os.path.join(final_dataset_dir, 'processing_summary.txt')
        with open(summary_file, 'w') as f:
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
    print("\n输出目录结构:")
    print("1. traj_pdf/ - 存放生成的可视化图表（PDF）")
    print("2. traj_result_final/ - 存放标准化后的轨迹数据")
    print("   └── 数据集名称/")
    print("       ├── 方法名称/")
    print("       │   └── traj.csv (标准化后的轨迹)")
    print("       └── processing_summary.txt (处理摘要)")