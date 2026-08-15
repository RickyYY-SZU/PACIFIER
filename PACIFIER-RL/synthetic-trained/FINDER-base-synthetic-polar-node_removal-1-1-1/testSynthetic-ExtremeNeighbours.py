#!/usr/bin/env python2
# -*- coding: utf-8 -*-
import sys, os
import os

os.environ["CUDA_VISIBLE_DEVICES"] = "-1"  # 一定要在任何 TF 导入前
sys.path.append(os.path.dirname(__file__) + os.sep + './')
from FINDER import FINDER
from tqdm import tqdm


def main():
    dqn = FINDER()
    # cost_types = ['degree_cost', 'random_cost']
    cost_types = ['random_cost']
    for cost in cost_types:
        data_test_path = './data/synthetic/%s/' % cost
        #         data_test_name = ['30-50', '50-100', '100-200', '200-300', '300-400', '400-500']
        data_test_name = ['30-50', '50-100', '100-200', '200-300', '300-400', '400-500']
        # model_file 不需要了，因为我们不使用模型
        model_file = None

        # 修改结果文件路径前缀
        file_path = './results/ExtremeNeighbours_results/synthetic'  # ✅ 修改前缀

        if not os.path.exists('./results'):  # ✅ 修改目录名
            os.mkdir('./results')
        if not os.path.exists('./results/ExtremeNeighbours_results'):  # ✅ 修改目录名
            os.mkdir('./results/ExtremeNeighbours_results')
        if not os.path.exists('./results/ExtremeNeighbours_results/synthetic'):  # ✅ 修改目录名
            os.mkdir('./results/ExtremeNeighbours_results/synthetic')

        with open('%s/%s_score.txt' % (file_path, cost), 'w') as fout:
            for i in tqdm(range(len(data_test_name))):
                data_test = data_test_path + data_test_name[i]
                # ✅ 使用贪心策略评估
                score_mean, score_std, time_mean, time_std = dqn.Evaluate_ExtremeNeighbours(data_test)
                fout.write('%.2f±%.2f,' % (score_mean * 100, score_std * 100))
                fout.flush()
                print('data_test_%s has been tested with ExtremeNeighbours!' % data_test_name[i])


if __name__ == "__main__":
    main()