import os
import pandas as pd
import numpy as np


def calculate_auc_simple():
    """
    简化的AUC计算脚本
    读取标准化轨迹，计算AUC分数，并输出表格
    """

    # 输入和输出路径
    data_dir = './traj_result_final/'
    output_dir = './auc_results/'

    # 创建输出目录
    os.makedirs(output_dir, exist_ok=True)

    if not os.path.exists(data_dir):
        print(f"错误: 目录 {data_dir} 不存在")
        print("请先运行轨迹标准化脚本生成标准化轨迹数据")
        return

    # 获取所有数据集
    datasets = sorted([d for d in os.listdir(data_dir)
                       if os.path.isdir(os.path.join(data_dir, d))])

    if not datasets:
        print(f"警告: 目录 {data_dir} 下没有找到任何数据集")
        return

    print(f"找到 {len(datasets)} 个数据集")

    # 收集所有唯一的方法名
    all_methods = set()
    for dataset in datasets:
        dataset_path = os.path.join(data_dir, dataset)
        methods = [m for m in os.listdir(dataset_path)
                   if os.path.isdir(os.path.join(dataset_path, m))]
        all_methods.update(methods)

    all_methods = sorted(list(all_methods))

    # 修改：将方法名中的'finder'替换为'PACIFIER'，与绘图脚本保持一致
    display_methods = ['PACIFIER' if method == 'finder' else method for method in all_methods]
    print(f"找到 {len(all_methods)} 个方法: {', '.join(display_methods)}")

    # 创建结果表格
    results = {}

    # 计算每个数据集的AUC
    for dataset in datasets:
        print(f"\n处理数据集: {dataset}")
        dataset_path = os.path.join(data_dir, dataset)

        # 初始化这个数据集的结果行
        row = {}

        for method in all_methods:
            traj_file = os.path.join(dataset_path, method, 'traj.csv')

            if not os.path.exists(traj_file):
                # 如果算法在该数据集中不存在，用空值填充
                row[method] = np.nan
                display_name = 'PACIFIER' if method == 'finder' else method
                print(f"  {display_name}: 不存在")
                continue

            try:
                # 读取CSV文件
                df = pd.read_csv(traj_file, header=None)

                # 确定列索引
                if df.shape[1] >= 3:
                    # 三列格式：假设第1列是ratio，第2列是polar_index
                    x_col = 1
                    y_col = 2
                else:
                    # 两列格式：假设第0列是ratio，第1列是polar_index
                    x_col = 0
                    y_col = 1

                # 提取数据
                x = df.iloc[:, x_col].astype(float).values
                y = df.iloc[:, y_col].astype(float).values

                # 确保x是递增的
                if not np.all(np.diff(x) >= 0):
                    sort_idx = np.argsort(x)
                    x = x[sort_idx]
                    y = y[sort_idx]

                # 计算AUC（梯形法）
                auc = np.trapz(y, x)
                row[method] = auc
                display_name = 'PACIFIER' if method == 'finder' else method
                print(f"  {display_name}: {auc:.6f}")

            except Exception as e:
                display_name = 'PACIFIER' if method == 'finder' else method
                print(f"  {display_name}: 错误 - {e}")
                row[method] = np.nan

        results[dataset] = row

    # 创建DataFrame
    auc_df = pd.DataFrame.from_dict(results, orient='index')
    auc_df.index.name = 'Dataset'

    # 修改：在计算统计信息前，将列名中的'finder'替换为'PACIFIER'
    auc_df_renamed = auc_df.rename(columns={'finder': 'PACIFIER'})

    # 计算每个方法的平均AUC（忽略NaN）- 使用重命名后的列
    avg_auc = auc_df_renamed.mean(axis=0)
    avg_auc.name = 'Average_AUC'

    # 计算每个方法的有效数据集数量
    count_auc = auc_df_renamed.count(axis=0)
    count_auc.name = 'Valid_Datasets'

    # 计算每个方法的中位数AUC
    median_auc = auc_df_renamed.median(axis=0)
    median_auc.name = 'Median_AUC'

    # 计算每个方法的标准差
    std_auc = auc_df_renamed.std(axis=0)
    std_auc.name = 'Std_AUC'

    # 计算每个方法的最小值
    min_auc = auc_df_renamed.min(axis=0)
    min_auc.name = 'Min_AUC'

    # 计算每个方法的最大值
    max_auc = auc_df_renamed.max(axis=0)
    max_auc.name = 'Max_AUC'

    # 创建综合统计表
    stats_df = pd.DataFrame({
        'Average_AUC': avg_auc,
        'Median_AUC': median_auc,
        'Std_AUC': std_auc,
        'Min_AUC': min_auc,
        'Max_AUC': max_auc,
        'Valid_Datasets': count_auc
    })

    # 按平均AUC升序排序（AUC越小排名越高）
    stats_df = stats_df.sort_values('Average_AUC', ascending=True)

    # 修改：重新排列主表格的列，使用重命名后的列名
    auc_df_for_save = auc_df_renamed.copy()
    auc_df = auc_df_renamed[stats_df.index]

    # 文件路径
    auc_file = os.path.join(output_dir, 'auc_scores.csv')
    auc_file_dash = os.path.join(output_dir, 'auc_scores_with_dash.csv')
    stats_file = os.path.join(output_dir, 'auc_statistics.csv')
    rank_file = os.path.join(output_dir, 'auc_ranks.csv')
    summary_file = os.path.join(output_dir, 'summary_report.txt')

    # 保存原始AUC表格（带NaN）
    print(f"\n保存结果到目录: {output_dir}")
    auc_df.to_csv(auc_file)
    print(f"  - AUC分数表（原始）: auc_scores.csv")

    # 保存用"-"替换NaN的AUC表格
    auc_df_dash = auc_df_for_save.fillna('-')
    auc_df_dash.to_csv(auc_file_dash)
    print(f"  - AUC分数表（用-占位）: auc_scores_with_dash.csv")

    # 保存统计信息
    stats_df.to_csv(stats_file)
    print(f"  - 统计信息: auc_statistics.csv")

    # 计算排名 - AUC越小排名越高（排名数字越小），NaN值排末尾
    print("计算排名（AUC越小排名越高，NaN值排末尾）...")
    rank_df = pd.DataFrame(index=auc_df.index, columns=auc_df.columns)

    for dataset in auc_df.index:
        dataset_scores = auc_df.loc[dataset]

        # 分离有值和无值的方法
        valid_methods = dataset_scores.dropna()
        nan_methods = dataset_scores[dataset_scores.isna()]

        if len(valid_methods) > 0:
            # 对有值的方法进行排名（AUC越小排名越靠前，ascending=True表示升序排名）
            valid_ranks = valid_methods.rank(ascending=True, method='min')

            # 对NaN值的方法，分配排名为有效方法数量+1（即排在最后）
            nan_count = len(nan_methods)
            if nan_count > 0:
                # 所有NaN值方法共享最后一个排名
                nan_rank = len(valid_methods) + 1
                nan_ranks = pd.Series([nan_rank] * nan_count, index=nan_methods.index)

                # 合并排名
                all_ranks = pd.concat([valid_ranks, nan_ranks])
            else:
                all_ranks = valid_ranks
        else:
            # 如果所有方法都是NaN，都排名为1
            all_ranks = pd.Series([1] * len(dataset_scores), index=dataset_scores.index)

        # 按原始列顺序排序
        rank_df.loc[dataset] = all_ranks.reindex(auc_df.columns)

    # 转换为整数类型
    rank_df = rank_df.astype('Int64')  # 使用可处理NaN的整数类型

    rank_df.to_csv(rank_file)
    print(f"  - 排名表: auc_ranks.csv")

    # 保存详细排名（包含AUC值）- AUC越小排名越高
    detailed_rank_file = os.path.join(output_dir, 'detailed_ranking.csv')
    detailed_ranks = []

    for dataset in auc_df.index:
        dataset_row = auc_df.loc[dataset]
        # 先排序有效值（升序，AUC越小越靠前），然后是NaN值
        valid_sorted = dataset_row.dropna().sort_values(ascending=True)
        nan_methods = dataset_row[dataset_row.isna()].index

        # 有效值的排名
        for rank, (method, auc) in enumerate(valid_sorted.items(), 1):
            # 修改：在详细排名中，将'PACIFIER'作为显示名称
            display_method = 'PACIFIER' if method == 'finder' else method
            detailed_ranks.append({
                'Dataset': dataset,
                'Method': display_method,
                'AUC': auc,
                'Rank': rank
            })

        # NaN值的排名（排在最后）
        nan_rank = len(valid_sorted) + 1
        for method in nan_methods:
            # 修改：在详细排名中，将'PACIFIER'作为显示名称
            display_method = 'PACIFIER' if method == 'finder' else method
            detailed_ranks.append({
                'Dataset': dataset,
                'Method': display_method,
                'AUC': '-',
                'Rank': nan_rank
            })

    detailed_rank_df = pd.DataFrame(detailed_ranks)
    detailed_rank_df.to_csv(detailed_rank_file, index=False)
    print(f"  - 详细排名: detailed_ranking.csv")

    # 生成总结报告
    with open(summary_file, 'w', encoding='utf-8') as f:
        f.write("=" * 80 + "\n")
        f.write("                     AUC 分 析 报 告\n")
        f.write("=" * 80 + "\n\n")

        f.write(f"分析时间: {pd.Timestamp.now()}\n")
        f.write(f"数据集数量: {len(datasets)}\n")
        f.write(f"方法数量: {len(all_methods)}\n")
        f.write(f"输出目录: {os.path.abspath(output_dir)}\n\n")

        f.write("-" * 80 + "\n")
        f.write("数据集列表:\n")
        for i, dataset in enumerate(datasets, 1):
            f.write(f"  {i:2d}. {dataset}\n")

        f.write("\n" + "-" * 80 + "\n")
        f.write("方法列表:\n")
        for i, method in enumerate(display_methods, 1):  # 修改：使用display_methods
            f.write(f"  {i:2d}. {method}\n")

        f.write("\n" + "-" * 80 + "\n")
        f.write("综 合 排 名 (AUC越小排名越高):\n")
        f.write("-" * 80 + "\n")
        for i, (method, row) in enumerate(stats_df.iterrows(), 1):
            f.write(f"{i:2d}. {method:20s} 平均AUC: {row['Average_AUC']:.6f}  "
                    f"中位数: {row['Median_AUC']:.6f}  "
                    f"有效数据集: {int(row['Valid_Datasets'])}/{len(datasets)}\n")

        f.write("\n" + "-" * 80 + "\n")
        f.write("每 个 数 据 集 的 最 佳 方 法 (AUC最小):\n")
        f.write("-" * 80 + "\n")
        for dataset in auc_df.index:
            dataset_row = auc_df.loc[dataset]
            valid_scores = dataset_row.dropna()
            if len(valid_scores) == 0:
                f.write(f"{dataset:30s}: 所有方法都缺失\n")
            else:
                # AUC最小的为最佳
                best_method = valid_scores.idxmin()
                best_auc = valid_scores.min()
                # 修改：显示名称时使用'PACIFIER'
                display_method = 'PACIFIER' if best_method == 'finder' else best_method
                f.write(f"{dataset:30s}: {display_method:20s} (AUC: {best_auc:.6f})\n")

        f.write("\n" + "-" * 80 + "\n")
        f.write("排 名 规 则:\n")
        f.write("-" * 80 + "\n")
        f.write("1. AUC值越小，排名越靠前（排名数字越小）\n")
        f.write("2. 相同AUC值的方法共享相同排名\n")
        f.write("3. 缺失值（-）在所有有效值之后，共享最后一个排名\n")
        f.write("4. 如果所有方法都缺失，都排名为1\n")
        f.write("注意：排名是按AUC越小排名越高，但AUC本身是性能指标，AUC越大表示性能越好\n")

        f.write("\n" + "-" * 80 + "\n")
        f.write("生 成 的 文 件:\n")
        f.write("-" * 80 + "\n")
        f.write("1. auc_scores.csv           - 主AUC分数表格（原始，含NaN）\n")
        f.write("2. auc_scores_with_dash.csv - AUC分数表格（用-占位NaN）\n")
        f.write("3. auc_statistics.csv       - 方法统计信息\n")
        f.write("4. auc_ranks.csv            - 每个数据集的方法排名\n")
        f.write("5. detailed_ranking.csv     - 详细排名（包含AUC值）\n")
        f.write("6. summary_report.txt       - 本总结报告\n")

        f.write("\n" + "=" * 80 + "\n")
        f.write("                       分 析 完 成\n")
        f.write("=" * 80 + "\n")

    print(f"  - 总结报告: summary_report.txt")

    # 打印控制台摘要（用-显示NaN值）
    print("\n" + "=" * 80)
    print("AUC 分 数 表 (用-表示缺失值，前5行)")
    print("=" * 80)
    auc_display = auc_df.copy()
    for col in auc_display.columns:
        auc_display[col] = auc_display[col].apply(lambda x: f"{x:.6f}" if not pd.isna(x) else "-")
    print(auc_display.head().to_string())

    print("\n" + "=" * 80)
    print("方 法 统 计 (AUC越小排名越高)")
    print("=" * 80)
    print(stats_df.to_string())

    # 打印每个数据集的最佳方法（AUC最小）- 修改：使用重命名后的列名
    print("\n" + "=" * 80)
    print("每 个 数 据 集 的 最 佳 方 法 (AUC最小)")
    print("=" * 80)
    for dataset in auc_df.index:
        dataset_row = auc_df.loc[dataset]
        valid_scores = dataset_row.dropna()
        if len(valid_scores) == 0:
            print(f"{dataset:20s}: 所有方法都缺失")
        else:
            # AUC最小的为最佳
            best_method = valid_scores.idxmin()
            best_auc = valid_scores.min()
            # 修改：显示名称时使用'PACIFIER'
            display_method = 'PACIFIER' if best_method == 'finder' else best_method
            print(f"{dataset:20s}: {display_method:20s} (AUC: {best_auc:.6f})")

    # 打印总排名（AUC越小排名越高）
    print("\n" + "=" * 80)
    print("总 排 名 (AUC越小排名越高)")
    print("=" * 80)
    for i, (method, row) in enumerate(stats_df.iterrows(), 1):
        print(f"{i:2d}. {method:20s} 平均AUC: {row['Average_AUC']:.6f}  "
              f"中位数: {row['Median_AUC']:.6f}  "
              f"有效数据集: {int(row['Valid_Datasets'])}/{len(datasets)}")

    # 打印排名表示例
    print("\n" + "=" * 80)
    print("排 名 表 示 例 (前3个数据集，AUC越小排名越高)")
    print("=" * 80)
    rank_display = rank_df.copy()
    for col in rank_display.columns:
        rank_display[col] = rank_display[col].apply(lambda x: str(x) if pd.notna(x) else "-")
    print(rank_display.head(3).to_string())

    print("\n" + "=" * 80)
    print("输 出 文 件 列 表")
    print("=" * 80)
    print(f"所有文件已保存到: {os.path.abspath(output_dir)}")
    print("1. auc_scores.csv           - AUC分数表格（原始，含NaN）")
    print("2. auc_scores_with_dash.csv - AUC分数表格（用-占位NaN）")
    print("3. auc_statistics.csv       - 方法统计信息")
    print("4. auc_ranks.csv            - 每个数据集的方法排名")
    print("5. detailed_ranking.csv     - 详细排名（包含AUC值）")
    print("6. summary_report.txt       - 总结报告")

    print("\n分析完成!")

    return auc_df, stats_df, rank_df


if __name__ == "__main__":
    calculate_auc_simple()