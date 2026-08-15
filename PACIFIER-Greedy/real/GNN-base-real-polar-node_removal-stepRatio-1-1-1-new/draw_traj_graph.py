import os
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
import matplotlib.cm as cm


def plot_trajectories():
    # 创建保存图片的目录
    png_dir = './traj_png/'
    os.makedirs(png_dir, exist_ok=True)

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
                else:
                    # 格式2: 只有两列，假设第一列是ratio，第二列是polar_index
                    x_col = 0
                    y_col = 1

                # 转换为数值类型
                ratios = pd.to_numeric(df.iloc[:, x_col], errors='coerce')
                polar_indices = pd.to_numeric(df.iloc[:, y_col], errors='coerce')

                # 处理数据点
                valid_mask = ratios.notna() & polar_indices.notna()
                valid_ratios = ratios[valid_mask].values
                valid_polar = polar_indices[valid_mask].values

                if len(valid_ratios) == 0:
                    print(f"警告: {traj_file} 中没有有效数据")
                    continue

                # 检查是否需要补充(1, 0)点
                final_ratio = valid_ratios[-1] if len(valid_ratios) > 0 else 0

                if final_ratio < 1:
                    # 补充(1, 0)点
                    plot_ratios = np.append(valid_ratios, 1.0)
                    plot_polar = np.append(valid_polar, 0.0)
                elif final_ratio > 1:
                    # 找到最后一个小于等于1的点
                    last_idx = np.where(valid_ratios <= 1)[0]
                    if len(last_idx) > 0:
                        last_idx = last_idx[-1]
                        plot_ratios = valid_ratios[:last_idx + 1]
                        plot_polar = valid_polar[:last_idx + 1]
                        # 补充(1, 0)点
                        plot_ratios = np.append(plot_ratios, 1.0)
                        plot_polar = np.append(plot_polar, 0.0)
                    else:
                        # 如果没有小于等于1的点，创建从0到1的线
                        plot_ratios = np.array([0.0, 1.0])
                        plot_polar = np.array([valid_polar[0], 0.0])
                else:
                    # 最后一个点正好是1
                    plot_ratios = valid_ratios
                    plot_polar = valid_polar

                # 使用预先分配的颜色
                line_color = method_colors.get(method, 'black')  # 如果方法不在字典中，使用黑色

                # 修改：当方法名为'finder'时，用'PACIFIER'替换
                label_name = 'PACIFIER' if method == 'finder' else method

                # 绘制曲线，使用修改后的标签名
                plt.plot(plot_ratios, plot_polar, color=line_color,
                         label=label_name, linewidth=2)

                plotted_methods.append(label_name)

                print(f"成功处理: {method} (标签: {label_name}), 数据点数量: {len(valid_ratios)}, 颜色: {line_color}")

            except Exception as e:
                print(f"处理文件 {traj_file} 时出错: {e}")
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

        print(f"已保存: {output_file}, 包含 {len(plotted_methods)} 条曲线")
        print(f"本数据集方法: {', '.join(plotted_methods)}")


if __name__ == "__main__":
    plot_trajectories()
    print("\n所有图表生成完成！")