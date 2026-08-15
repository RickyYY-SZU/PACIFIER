import os
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
import matplotlib.cm as cm


def plot_trajectories():
    # 创建保存图片的目录
    png_dir = './traj_png/'
    os.makedirs(png_dir, exist_ok=True)

    # 创建保存标准化轨迹的目录
    final_dir = './traj_result_final/'
    os.makedirs(final_dir, exist_ok=True)

    # 遍历数据集文件夹
    data_dir = './traj_result/'
    if not os.path.exists(data_dir):
        print(f"错误: 目录 {data_dir} 不存在")
        return

    # 第一步：统计所有的方法名称
    print("正在统计所有方法...")
    all_methods = set()

    # 获取所有数据集文件夹
    dataset_folders = [f for f in os.listdir(data_dir)
                       if os.path.isdir(os.path.join(data_dir, f))]

    for dataset in dataset_folders:
        dataset_path = os.path.join(data_dir, dataset)

        # 获取所有方法文件夹
        method_folders = [f for f in os.listdir(dataset_path)
                          if os.path.isdir(os.path.join(dataset_path, f))]

        all_methods.update(method_folders)

    # 排序方法名称以确保一致性
    all_methods = sorted(list(all_methods))
    print(f"找到 {len(all_methods)} 个唯一方法: {all_methods}")

    # 为每个方法分配固定颜色
    colors = ['blue', 'red', 'green', 'orange', 'purple', 'brown',
              'pink', 'gray', 'olive', 'cyan', 'magenta', 'yellow',
              'navy', 'teal', 'coral', 'indigo', 'maroon', 'gold']

    # 如果方法数量超过预设颜色，使用颜色映射
    if len(all_methods) > len(colors):
        cmap = cm.get_cmap('tab20', len(all_methods))
        method_colors = {method: cmap(i / len(all_methods)) for i, method in enumerate(all_methods)}
    else:
        method_colors = {method: colors[i] for i, method in enumerate(all_methods)}

    print("方法颜色分配:")
    for method, color in method_colors.items():
        print(f"  {method}: {color}")

    # 第二步：为每个数据集绘制图表
    for dataset in dataset_folders:
        print(f"\n处理数据集: {dataset}")

        dataset_path = os.path.join(data_dir, dataset)

        # 创建标准化后的数据集目录
        final_dataset_dir = os.path.join(final_dir, dataset)
        os.makedirs(final_dataset_dir, exist_ok=True)

        # 获取所有方法文件夹
        method_folders = [f for f in os.listdir(dataset_path)
                          if os.path.isdir(os.path.join(dataset_path, f))]

        if not method_folders:
            print(f"在 {dataset} 下没有找到方法文件夹")
            continue

        # 创建图形
        plt.figure(figsize=(12, 8))

        # 遍历方法文件夹
        plotted_methods = []

        for method in sorted(method_folders):  # 排序以确保一致性
            method_path = os.path.join(dataset_path, method)
            traj_file = os.path.join(method_path, 'traj.csv')

            if not os.path.exists(traj_file):
                print(f"警告: 文件 {traj_file} 不存在")
                continue

            try:
                # 读取CSV文件
                with open(traj_file, 'r') as f:
                    first_line = f.readline().strip()

                # 根据分隔符判断格式
                if ',' in first_line:
                    delimiter = ','
                elif '\t' in first_line:
                    delimiter = '\t'
                else:
                    delimiter = None

                # 读取CSV文件
                df = pd.read_csv(traj_file, delimiter=delimiter, header=None)

                # 自动选择列
                if df.shape[1] >= 3:
                    # 格式1: 有三列，假设第二列是ratio，第三列是polar_index
                    x_col = 1
                    y_col = 2
                    has_extra_col = True
                else:
                    # 格式2: 只有两列，假设第一列是ratio，第二列是polar_index
                    x_col = 0
                    y_col = 1
                    has_extra_col = False

                # 转换为数值类型
                if has_extra_col:
                    # 如果是三列格式，保留第一列
                    first_col = df.iloc[:, 0]
                    ratios = pd.to_numeric(df.iloc[:, x_col], errors='coerce')
                    polar_indices = pd.to_numeric(df.iloc[:, y_col], errors='coerce')
                else:
                    # 如果是两列格式
                    ratios = pd.to_numeric(df.iloc[:, x_col], errors='coerce')
                    polar_indices = pd.to_numeric(df.iloc[:, y_col], errors='coerce')
                    first_col = None

                # 处理数据点
                valid_mask = ratios.notna() & polar_indices.notna()
                valid_ratios = ratios[valid_mask].values
                valid_polar = polar_indices[valid_mask].values

                # 如果需要，也过滤第一列
                if first_col is not None:
                    first_col = first_col[valid_mask].values

                if len(valid_ratios) == 0:
                    print(f"警告: {traj_file} 中没有有效数据")
                    continue

                # 检查是否需要补充(1, 0)点
                final_ratio = valid_ratios[-1] if len(valid_ratios) > 0 else 0
                needs_append_1_0 = False
                interpolation_needed = False
                interpolation_point = None

                if final_ratio < 1:
                    # 需要补充(1, 0)点
                    needs_append_1_0 = True
                    plot_ratios = np.append(valid_ratios, 1.0)
                    plot_polar = np.append(valid_polar, 0.0)
                    if first_col is not None:
                        # 对于第一列，补充最后一个值（保持相同）
                        plot_first = np.append(first_col, first_col[-1])
                elif final_ratio > 1:
                    # 找到最后一个小于等于1的点
                    last_idx = np.where(valid_ratios <= 1)[0]
                    if len(last_idx) > 0:
                        last_idx = last_idx[-1]

                        # 如果正好有ratio=1的点
                        if valid_ratios[last_idx] == 1.0:
                            plot_ratios = valid_ratios[:last_idx + 1]
                            plot_polar = valid_polar[:last_idx + 1]
                            if first_col is not None:
                                plot_first = first_col[:last_idx + 1]
                        else:
                            # 需要插值找到ratio=1的点
                            # 获取最后两个点
                            r1, r2 = valid_ratios[last_idx], valid_ratios[last_idx + 1]
                            p1, p2 = valid_polar[last_idx], valid_polar[last_idx + 1]

                            # 线性插值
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
                        # 如果没有小于等于1的点，创建从0到1的线
                        plot_ratios = np.array([0.0, 1.0])
                        plot_polar = np.array([valid_polar[0], 0.0])
                        if first_col is not None:
                            plot_first = np.array([first_col[0], first_col[0]])
                        needs_append_1_0 = True
                else:
                    # 最后一个点正好是1
                    plot_ratios = valid_ratios
                    plot_polar = valid_polar
                    if first_col is not None:
                        plot_first = first_col

                # 创建标准化后的轨迹数据框
                if has_extra_col and first_col is not None:
                    # 三列格式
                    standardized_df = pd.DataFrame({
                        'col0': plot_first,
                        'ratio': plot_ratios,
                        'polar_index': plot_polar
                    })
                else:
                    # 两列格式
                    standardized_df = pd.DataFrame({
                        'ratio': plot_ratios,
                        'polar_index': plot_polar
                    })

                # 创建标准化后的方法目录
                final_method_dir = os.path.join(final_dataset_dir, method)
                os.makedirs(final_method_dir, exist_ok=True)

                # 保存标准化后的轨迹
                final_traj_file = os.path.join(final_method_dir, 'traj.csv')
                standardized_df.to_csv(final_traj_file, index=False, header=False)

                # 输出处理信息
                process_info = []
                if needs_append_1_0:
                    process_info.append("补充了(1, 0)点")
                if interpolation_needed:
                    process_info.append(f"插值了ratio=1的点: polar_index={interpolation_point[1]:.6f}")

                if process_info:
                    info_str = "，".join(process_info)
                    print(f"标准化处理: {method} ({info_str})")

                print(f"保存标准化轨迹: {final_traj_file} ({len(plot_ratios)}个点)")

                # 使用预先分配的颜色
                line_color = method_colors.get(method, 'black')  # 如果方法不在字典中，使用黑色

                # 修改：当方法名为'finder'时，用'PACIFIER'替换
                label_name = 'PACIFIER' if method == 'finder' else method

                # 绘制曲线，使用修改后的标签名
                plt.plot(plot_ratios, plot_polar, color=line_color,
                         label=label_name, linewidth=2)

                plotted_methods.append(label_name)

                print(
                    f"成功处理: {method} (标签: {label_name}), 原始数据点: {len(valid_ratios)}, 标准化后: {len(plot_ratios)}, 颜色: {line_color}")

            except Exception as e:
                print(f"处理文件 {traj_file} 时出错: {e}")
                import traceback
                traceback.print_exc()
                continue

        if len(plotted_methods) == 0:
            print(f"警告: 数据集 {dataset} 没有成功绘制任何曲线")
            plt.close()
            continue

        # 设置图形属性
        plt.xlabel('ratio', fontsize=12)
        plt.ylabel('polar_index', fontsize=12)
        plt.title(f'Trajectory - {dataset}', fontsize=14, fontweight='bold')
        plt.xlim(0, 1)

        # 添加网格
        plt.grid(True, alpha=0.3, linestyle='--')

        # 添加图例，使用修改后的方法名
        if plotted_methods:
            plt.legend(loc='best', fontsize=10)

        # 设置坐标轴范围
        plt.xlim(0, 1)

        # 保存图片
        output_file = os.path.join(png_dir, f"{dataset}.png")
        plt.savefig(output_file, dpi=300, bbox_inches='tight')
        plt.close()

        print(f"已保存图表: {output_file}, 包含 {len(plotted_methods)} 条曲线")
        print(f"本数据集方法: {', '.join(plotted_methods)}")

        # 保存数据集汇总信息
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
            f.write("4. 标准化后的文件保存在对应的方法目录下的traj.csv中\n")


if __name__ == "__main__":
    print("开始处理轨迹数据...")
    print("=" * 60)

    plot_trajectories()

    print("\n" + "=" * 60)
    print("所有图表生成完成！")
    print("\n输出目录结构:")
    print("1. traj_png/ - 存放生成的可视化图表")
    print("2. traj_result_final/ - 存放标准化后的轨迹数据")
    print("   └── 数据集名称/")
    print("       ├── 方法名称/")
    print("       │   └── traj.csv (标准化后的轨迹)")
    print("       └── processing_summary.txt (处理摘要)")