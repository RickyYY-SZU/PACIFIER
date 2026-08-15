#!/usr/bin/env python2
# -*- coding: utf-8 -*-

from __future__ import print_function, division

import sys
import os
sys.path.append(os.path.dirname(__file__) + os.sep + '../')

from FINDER import FINDER
import numpy as np
import time
import pandas as pd


def mkdir_p(path):
    """
    Python2/3 兼容的 mkdir -p:
    - 目录不存在：创建（含中间层）
    - 目录已存在：不报错
    - path 不是目录但同名文件存在：抛异常
    """
    try:
        os.makedirs(path)
    except OSError:
        if not os.path.isdir(path):
            raise


def GetSolution():
    # =======================
    # 1) init model
    # =======================
    dqn = FINDER()

    # =======================
    # 2) test settings
    # =======================
    data_test_path = '../data/real/Cost/'
    #     data_test_name = ['follow_10674_wcw', 'follow_2111_germanwings', 'follow_2225_mothersday',
    #                       'follow_3899_ff', 'follow_4242_nepal', 'follow_4395_jurassicworld',
    #                       'follow_4638_nationalkissingday', 'follow_799_beefban',
    #                       'retweet_10674_wcw', 'retweet_15292_onedirection',
    #                       'retweet_155599_mothersday', 'retweet_2134_russia_march', 'retweet_25983_leadersdebate',
    #                       'retweet_26407_jurassicworld', 'retweet_29763_germanwings', 'retweet_40579_nepal',
    #                       'retweet_4638_nationalkissingday', 'retweet_5401_ff', 'retweet_7106_gunsense',
    #                       'retweet_9261_ultralive', 'retweet_9304_sxsw']

    # data_test_name = ['follow_2111_germanwings', 'follow_2225_mothersday', 'retweet_10674_wcw',
    #                   'retweet_2134_russia_march', 'retweet_4638_nationalkissingday',
    #                   'retweet_5401_ff', 'retweet_7106_gunsense', 'retweet_9261_ultralive', 'retweet_9304_sxsw']

    data_test_name = ['retweet_15292_onedirection']

    # =======================
    # 3) save dirs
    # =======================
    save_root = os.path.join('.', 'results', 'real', 'BOMP')
    save_dir = save_root


    mkdir_p(save_root)
    mkdir_p(save_dir)

    # =======================
    # 4) run
    # =======================

    df = pd.DataFrame(
        np.zeros((2, len(data_test_name))),
        index=['time', 'cost'],  # 两行：时间和成本
        columns=data_test_name
    )

    for name in data_test_name:
        print('Testing dataset %s' % name)

        data_test = os.path.join(data_test_path, '%s.gml' % (name))
        name_with_cost = f"{name}"  # 你要传入的新name


        t_used, cost = dqn.EvaluateRealData_BOMP(data_test, save_dir, name_with_cost)
        save_dir_local = save_dir


        # 保存时间和成本到DataFrame（用拼接后的列名）
        df.loc['time', name_with_cost] = t_used
        df.loc['cost', name_with_cost] = cost

        print('  Time used: %.4f s, Cost: %.6f' % (t_used, cost))

    mkdir_p(save_dir_local)
    out_csv = os.path.join(save_dir_local, f'{name}.csv')
    df.to_csv(out_csv, encoding='utf-8')
    # 注意：去掉了 index=False，因为我们需要保留time/cost作为索引

    print('Results saved to: %s' % out_csv)
    print('CSV columns: time, cost')


def main():
    GetSolution()


if __name__ == "__main__":
    main()
