#!/usr/bin/env python2
# -*- coding: utf-8 -*-
import sys, os

os.environ["CUDA_VISIBLE_DEVICES"] = "-1"  # 一定要在任何 TF 导入前
sys.path.append(os.path.dirname(__file__) + os.sep + './')
from FINDER import FINDER
from tqdm import tqdm


def ensure_dir(path):
    if not os.path.exists(path):
        os.makedirs(path)


def main():
    dqn = FINDER()

    # cost_types = ['degree_cost', 'random_cost']
    cost_types = ['random_cost']

    # ✅ 统一用“方法名包裹”的输出目录
    method_dir = 'PACIFIER-Greedy_results'
    out_root = './results'
    out_dir = os.path.join(out_root, method_dir, 'synthetic')  # ./results/PACIFIER-RL_results/synthetic

    for cost in cost_types:
        data_test_path = './data/synthetic/%s/' % cost
        # data_test_name = ['30-50', '50-100', '100-200', '200-300', '300-400', '400-500']
        data_test_name = ['30-50', '50-100', '100-200', '200-300', '300-400', '400-500']
        model_file = None

        # ✅ 确保输出目录存在
        ensure_dir(out_dir)

        score_path = os.path.join(out_dir, '%s_score.txt' % cost)
        with open(score_path, 'w') as fout:
            for i in tqdm(range(len(data_test_name))):
                data_test = data_test_path + data_test_name[i]
                score_mean, score_std, time_mean, time_std = dqn.Evaluate(data_test, model_file)
                fout.write('%.2f±%.2f,' % (score_mean * 100, score_std * 100))
                fout.flush()
                print('data_test_%s has been tested!' % data_test_name[i])

        print('[DONE] wrote:', score_path)


if __name__ == "__main__":
    main()