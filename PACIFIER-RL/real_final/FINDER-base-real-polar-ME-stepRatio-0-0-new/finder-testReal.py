#!/usr/bin/env python2
# -*- coding: utf-8 -*-
import sys, os

sys.path.append(os.path.dirname(__file__) + os.sep + '../')
from FINDER import FINDER
import numpy as np
from tqdm import tqdm
import time
import networkx as nx
import pandas as pd
import pickle as cp
import random


def check_gml_files_exist(data_test_path, data_test_name):
    """
    检查所有GML文件是否存在
    """
    missing_files = []
    for name in data_test_name:
        gml_file = data_test_path + name + '.gml'
        if not os.path.exists(gml_file):
            missing_files.append(gml_file)

    if missing_files:
        print("以下GML文件不存在:")
        for missing_file in missing_files:
            print(f"  - {missing_file}")
        return False
    else:
        print("所有GML文件都存在，可以继续执行")
        return True


def create_traj_dirs(data_test_name):
    """
    为每个数据集创建轨迹保存目录
    """
    for name in data_test_name:
        traj_dir = f'./traj_result/{name}/PACIFIER'
        os.makedirs(traj_dir, exist_ok=True)
        print(f'创建目录: {traj_dir}')


def GetSolution(STEPRATIO):
    ######################################################################################################################
    ##................................................Get Solution (model).....................................................
    dqn = FINDER()
    ## data_test
    data_test_path = '../data/real/Cost/'
    # data_test_name = ['karate', 'books', 'germanwings', 'netanyahu']

    data_test_name = ['follow_2111_germanwings', 'follow_2225_mothersday', 'retweet_10674_wcw',
                      'retweet_15292_onedirection', 'retweet_155599_mothersday', 'retweet_2134_russia_march',
                      'retweet_25983_leadersdebate', 'retweet_26407_jurassicworld', 'retweet_29763_germanwings',
                      'retweet_40579_nepal', 'retweet_4638_nationalkissingday', 'retweet_5401_ff',
                      'retweet_7106_gunsense', 'retweet_9261_ultralive', 'retweet_9304_sxsw']


    # 检查GML文件是否存在
    print("正在检查GML文件是否存在...")
    if not check_gml_files_exist(data_test_path, data_test_name):
        print("错误：部分GML文件不存在，程序终止")
        return

    # 创建轨迹保存目录
    print("\n正在创建轨迹保存目录...")
    create_traj_dirs(data_test_name)

    model_file = dqn.findModel()
    ## save_dir
    save_dir = './results/real/PACIFIER'

    # 修复：使用 os.makedirs 创建多级目录
    if not os.path.exists(save_dir):
        os.makedirs(save_dir, exist_ok=True)  # 使用 makedirs 而不是 mkdir

    save_dir = save_dir + '/Data'

    # 修复：同样使用 makedirs 创建多级目录
    if not os.path.exists(save_dir):
        os.makedirs(save_dir, exist_ok=True)

    ## begin computing...
    print('\nThe best model is :%s' % (model_file))
    dqn.LoadModel(model_file)

    # 创建或使用当前文件来保存结果
    result_file = None
    result_filename = 'current_results.txt'
    try:
        # 尝试获取当前打开的文件
        result_file = open(result_filename, 'a')  # 追加模式
        print('使用当前文件: current_results.txt')
    except:
        # 如果当前没有打开的文件，创建新文件
        result_file = open(result_filename, 'w')
        print('创建新文件: current_results.txt')

    # 写入文件头
    result_file.write('=== 算法测试结果 ===\n')
    result_file.write(f'测试时间: {time.strftime("%Y-%m-%d %H:%M:%S")}\n')
    result_file.write(f'模型文件: {model_file}\n\n')

    df = pd.DataFrame(np.arange(1 * len(data_test_name)).reshape((1, len(data_test_name))), index=['time'],
                      columns=data_test_name)
    #################################### modify to choose which stepRatio to get the solution
    stepRatio = STEPRATIO

    # 在结果文件中记录当前测试类型
    result_file.write(f'--- 成本类型测试 (stepRatio={stepRatio}) ---\n')

    for j in range(len(data_test_name)):
        print('\n' + '=' * 60)
        print(f'Testing dataset {data_test_name[j]} ({j + 1}/{len(data_test_name)})')
        print('=' * 60)

        data_test = data_test_path + data_test_name[j] + '.gml'

        # 再次检查单个文件是否存在（冗余检查，确保万无一失）
        if not os.path.exists(data_test):
            print(f"警告：文件 {data_test} 不存在，跳过该数据集")
            continue

        traj_save_dir = f'./traj_result/{data_test_name[j]}/PACIFIER'

        dqn.EvaluateRealData(model_file, data_test, traj_save_dir, stepRatio)



def main():
    GetSolution(0.01)


if __name__ == "__main__":
    main()