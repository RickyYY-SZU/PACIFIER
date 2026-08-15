#!/usr/bin/env python2
# -*- coding: utf-8 -*-
"""
Created on Tue Dec 19 00:33:33 2017

@author: fanchangjun
"""

from __future__ import print_function, division
# This module is inherited from the FINDER framework and adapted for PACIFIER.
import tensorflow.compat.v1 as tf
tf.disable_v2_behavior()
import numpy as np
import networkx as nx
import random
import time
import pickle as cp
import sys
from tqdm import tqdm
import PrepareBatchGraph
import graph

import numpy as np
import networkx as nx
from scipy.sparse.linalg import eigs
from scipy.sparse import csr_matrix
import numpy as np
import networkx as nx
from scipy.linalg import eigh
from scipy.sparse import csr_matrix

import mvc_env
import utils
import heapq
import scipy.linalg as linalg
import os
import pandas as pd
# from gurobipy import *

# Hyper Parameters:
cdef double GAMMA = 1  # decay rate of past observations
cdef int UPDATE_TIME = 1000
cdef int EMBEDDING_SIZE = 64
cdef int MAX_ITERATION = 1000000
cdef double LEARNING_RATE = 0.0001   #dai
cdef int MEMORY_SIZE = 500000
cdef double Alpha = 0.001 ## weight of reconstruction loss
########################### hyperparameters for priority(start)#########################################
cdef double epsilon = 0.0000001  # small amount to avoid zero priority
cdef double alpha = 0.6  # [0~1] convert the importance of TD error to priority
cdef double beta = 0.4  # importance-sampling, from initial value increasing to 1
cdef double beta_increment_per_sampling = 0.001
cdef double TD_err_upper = 1.  # clipped abs error
########################## hyperparameters for priority(end)#########################################
cdef int N_STEP = 5
cdef int NUM_MIN = 30
cdef int NUM_MAX = 50
cdef int REG_HIDDEN = 32
cdef int M = 4  # how many edges selected each time for BA model
cdef int BATCH_SIZE = 64
cdef double initialization_stddev = 0.01  # 权重初始化的方差
cdef int n_valid = 200
cdef int aux_dim = 6
cdef int num_env = 1
cdef double inf = 2147483647/2
#########################  embedding method ##########################################################
cdef int max_bp_iter = 3
cdef int aggregatorID = 0 #0:sum; 1:mean; 2:GCN
cdef int embeddingMethod = 1   #0:structure2vec; 1:graphsage



class FINDER:

    def __init__(self):
        # init some parameters
        self.embedding_size = EMBEDDING_SIZE
        self.learning_rate = LEARNING_RATE
        self.g_type =  'barabasi_albert'#'barabasi_albert', 'small-world'
        self.training_type = 'random'
        self.TrainSet = graph.py_GSet()
        self.TestSet = graph.py_GSet()
        self.inputs = dict()
        self.reg_hidden = REG_HIDDEN
        self.utils = utils.py_Utils()

        ############----------------------------- variants of DQN(start) ------------------- ###################################
        self.IsHuberloss = False
        self.IsDoubleDQN = True
        self.IsPrioritizedSampling = False


        self.IsDuelingDQN = False
        self.IsMultiStepDQN = True     ##(if IsNStepDQN=False, N_STEP==1)
        self.IsDistributionalDQN = False
        self.IsNoisyNetDQN = False
        self.Rainbow = False
        ############----------------------------- variants of DQN(end) ------------------- ###################################

        #Simulator
        self.ngraph_train = 0
        self.ngraph_test = 0
        self.env_list=[]
        self.g_list=[]
        # self.covered=[]
        self.pred=[]


        for i in range(num_env):
            self.env_list.append(mvc_env.py_MvcEnv(NUM_MAX))
            self.g_list.append(graph.py_Graph())

        self.test_env = mvc_env.py_MvcEnv(NUM_MAX)

        # [batch_size, node_cnt]
        self.action_select = tf.sparse_placeholder(tf.float32, name="action_select")
        # [node_cnt, batch_size]
        self.rep_global = tf.sparse_placeholder(tf.float32, name="rep_global")
        # [node_cnt, node_cnt]
        self.n2nsum_param = tf.sparse_placeholder(tf.float32, name="n2nsum_param")
        # [node_cnt, node_cnt]
        self.laplacian_param = tf.sparse_placeholder(tf.float32, name="laplacian_param")
        # [batch_size, node_cnt]
        self.subgsum_param = tf.sparse_placeholder(tf.float32, name="subgsum_param")
        # [batch_size,1]
        self.target = tf.placeholder(tf.float32, [BATCH_SIZE,1], name="target")
        # [batch_size, aux_dim]
        self.aux_input = tf.placeholder(tf.float32, name="aux_input")
        # [node_cnt, 2]
        self.node_input = tf.placeholder(tf.float32, name="node_input")


        #[batch_size, 1]
        if self.IsPrioritizedSampling:
            self.ISWeights = tf.placeholder(tf.float32, [BATCH_SIZE, 1], name='IS_weights')


        # init Q network
        self.loss,self.trainStep,self.q_pred, self.q_on_all,self.Q_param_list = self.BuildNet() #[loss,trainStep,q_pred, q_on_all, ...]
        #init Target Q Network
        self.lossT,self.trainStepT,self.q_predT, self.q_on_allT,self.Q_param_listT = self.BuildNet()
        #takesnapsnot
        self.copyTargetQNetworkOperation = [a.assign(b) for a,b in zip(self.Q_param_listT,self.Q_param_list)]


        self.UpdateTargetQNetwork = tf.group(*self.copyTargetQNetworkOperation)
        # saving and loading networks
        self.saver = tf.train.Saver(max_to_keep=None)
        #self.session = tf.InteractiveSession()
        config = tf.ConfigProto(device_count={"CPU": 8},  # limit to num_cpu_core CPU usage
                                inter_op_parallelism_threads=100,
                                intra_op_parallelism_threads=100,
                                log_device_placement=False)
        config.gpu_options.allow_growth = True
        self.session = tf.Session(config = config)

        # self.session = tf_debug.LocalCLIDebugWrapperSession(self.session)
        self.session.run(tf.global_variables_initializer())

#################################################New code for FINDER#####################################
    def BuildNet(self):
        # [2, embed_dim]
        w_n2l = tf.Variable(tf.truncated_normal([2, self.embedding_size], stddev=initialization_stddev), tf.float32)
        # [embed_dim, embed_dim]
        p_node_conv = tf.Variable(tf.truncated_normal([self.embedding_size, self.embedding_size], stddev=initialization_stddev), tf.float32)
        if embeddingMethod == 1:    #'graphsage'
            # [embed_dim, embed_dim]
            p_node_conv2 = tf.Variable(tf.truncated_normal([self.embedding_size, self.embedding_size], stddev=initialization_stddev), tf.float32)
            # [2*embed_dim, embed_dim]
            p_node_conv3 = tf.Variable(tf.truncated_normal([2*self.embedding_size, self.embedding_size], stddev=initialization_stddev), tf.float32)


        #[2*embed_dim, reg_hidden]
        # h1_weight = tf.Variable(tf.truncated_normal([2 * self.embedding_size, self.reg_hidden], stddev=initialization_stddev), tf.float32)
        # [embed_dim, reg_hidden]
        h1_weight = tf.Variable(tf.truncated_normal([self.embedding_size, self.reg_hidden], stddev=initialization_stddev), tf.float32)

        #[reg_hidden1, reg_hidden2]
        # h2_weight = tf.Variable(tf.truncated_normal([self.reg_hidden1, self.reg_hidden2], stddev=initialization_stddev), tf.float32)
        #[reg_hidden+aux_dim, 1]
        h2_weight = tf.Variable(tf.truncated_normal([self.reg_hidden + aux_dim, 1], stddev=initialization_stddev), tf.float32)
        #[reg_hidden2 + aux_dim, 1]
        last_w = h2_weight


        ## [embed_dim, 1]
        cross_product = tf.Variable(tf.truncated_normal([self.embedding_size, 1], stddev=initialization_stddev), tf.float32)

        # #[node_cnt, 2]
        # nodes_size = tf.shape(self.n2nsum_param)[0]
        # node_input = tf.ones((nodes_size,2))

        y_nodes_size = tf.shape(self.subgsum_param)[0]
        # [batch_size, 2]
        y_node_input = tf.ones((y_nodes_size,2))

        #[node_cnt, 2] * [2, embed_dim] = [node_cnt, embed_dim]
        # no sparse
        input_message = tf.matmul(tf.cast(self.node_input,tf.float32), w_n2l)
        #[node_cnt, embed_dim]  # no sparse
        input_potential_layer = tf.nn.relu(input_message)

        # # no sparse
        # [batch_size, embed_dim]
        y_input_message = tf.matmul(tf.cast(y_node_input,tf.float32), w_n2l)
        #[batch_size, embed_dim]  # no sparse
        y_input_potential_layer = tf.nn.relu(y_input_message)

        #input_potential_layer = input_message
        cdef int lv = 0
        #[node_cnt, embed_dim], no sparse
        cur_message_layer = input_potential_layer
        cur_message_layer = tf.nn.l2_normalize(cur_message_layer, axis=1)

        #[batch_size, embed_dim], no sparse
        y_cur_message_layer = y_input_potential_layer
        # [batch_size, embed_dim]
        y_cur_message_layer = tf.nn.l2_normalize(y_cur_message_layer, axis=1)


        while lv < max_bp_iter:
            lv = lv + 1
            #[node_cnt, node_cnt] * [node_cnt, embed_dim] = [node_cnt, embed_dim], dense
            n2npool = tf.sparse_tensor_dense_matmul(tf.cast(self.n2nsum_param,tf.float32), cur_message_layer)
            #[node_cnt, embed_dim] * [embed_dim, embed_dim] = [node_cnt, embed_dim], dense
            node_linear = tf.matmul(n2npool, p_node_conv)

            # [batch_size, node_cnt] * [node_cnt, embed_dim] = [batch_size, embed_dim]
            y_n2npool = tf.sparse_tensor_dense_matmul(tf.cast(self.subgsum_param,tf.float32), cur_message_layer)
            #[batch_size, embed_dim] * [embed_dim, embed_dim] = [batch_size, embed_dim], dense
            y_node_linear = tf.matmul(y_n2npool, p_node_conv)

            if embeddingMethod == 0: # 'structure2vec'
                #[node_cnt, embed_dim] + [node_cnt, embed_dim] = [node_cnt, embed_dim], return tensed matrix
                merged_linear = tf.add(node_linear,input_message)
                #[node_cnt, embed_dim]
                cur_message_layer = tf.nn.relu(merged_linear)

                #[batch_size, embed_dim] + [batch_size, embed_dim] = [batch_size, embed_dim], return tensed matrix
                y_merged_linear = tf.add(y_node_linear, y_input_message)
                #[batch_size, embed_dim]
                y_cur_message_layer = tf.nn.relu(y_merged_linear)
            else:   # 'graphsage'
                #[node_cnt, embed_dim] * [embed_dim, embed_dim] = [node_cnt, embed_dim], dense
                cur_message_layer_linear = tf.matmul(tf.cast(cur_message_layer, tf.float32), p_node_conv2)
                #[[node_cnt, embed_dim] [node_cnt, embed_dim]] = [node_cnt, 2*embed_dim], return tensed matrix
                merged_linear = tf.concat([node_linear, cur_message_layer_linear], 1)
                #[node_cnt, 2*embed_dim]*[2*embed_dim, embed_dim] = [node_cnt, embed_dim]
                cur_message_layer = tf.nn.relu(tf.matmul(merged_linear, p_node_conv3))

                #[batch_size, embed_dim] * [embed_dim, embed_dim] = [batch_size, embed_dim], dense
                y_cur_message_layer_linear = tf.matmul(tf.cast(y_cur_message_layer, tf.float32), p_node_conv2)
                #[[batch_size, embed_dim] [batch_size, embed_dim]] = [batch_size, 2*embed_dim], return tensed matrix
                y_merged_linear = tf.concat([y_node_linear, y_cur_message_layer_linear], 1)
                #[batch_size, 2*embed_dim]*[2*embed_dim, embed_dim] = [batch_size, embed_dim]
                y_cur_message_layer = tf.nn.relu(tf.matmul(y_merged_linear, p_node_conv3))

            cur_message_layer = tf.nn.l2_normalize(cur_message_layer, axis=1)
            y_cur_message_layer = tf.nn.l2_normalize(y_cur_message_layer, axis=1)

        self.node_embedding = cur_message_layer
        #[batch_size, node_cnt] * [node_cnt, embed_dim] = [batch_size, embed_dim], dense
        # y_potential = tf.sparse_tensor_dense_matmul(tf.cast(self.subgsum_param,tf.float32), cur_message_layer)
        y_potential = y_cur_message_layer
        #[batch_size, node_cnt] * [node_cnt, embed_dim] = [batch_size, embed_dim]
        action_embed = tf.sparse_tensor_dense_matmul(tf.cast(self.action_select, tf.float32), cur_message_layer)
        #[[batch_size, embed_dim], [batch_size, embed_dim]] = [batch_size, 2*embed_dim], dense
        # embed_s_a = tf.concat([action_embed,y_potential],1)
        # # [batch_size, embed_dim, embed_dim]
        temp = tf.matmul(tf.expand_dims(action_embed, axis=2),tf.expand_dims(y_potential, axis=1))
        # [batch_size, embed_dim]
        Shape = tf.shape(action_embed)
        # [batch_size, embed_dim], first transform
        embed_s_a = tf.reshape(tf.matmul(temp, tf.reshape(tf.tile(cross_product,[Shape[0],1]),[Shape[0],Shape[1],1])),Shape)

        #[batch_size, 2 * embed_dim]
        last_output = embed_s_a

        if self.reg_hidden > 0:
            #[batch_size, 2*embed_dim] * [2*embed_dim, reg_hidden] = [batch_size, reg_hidden], dense
            hidden = tf.matmul(embed_s_a, h1_weight)

            last_output = tf.nn.relu(hidden)
            #[batch_size, reg_hidden1] * [reg_hidden1, reg_hidden2] = [batch_size, reg_hidden2]
            # last_output_hidden = tf.matmul(last_output1, h2_weight)
            # last_output = tf.nn.relu(last_output_hidden)

        # if reg_hidden == 0: ,[[batch_size, 2*embed_dim], [batch_size, aux_dim]] = [batch_size, 2*embed_dim+aux_dim]
        # if reg_hidden > 0: ,[[batch_size, reg_hidden], [batch_size, aux_dim]] = [batch_size, reg_hidden+aux_dim]
        last_output = tf.concat([last_output, self.aux_input], 1)
        #if reg_hidden == 0: ,[batch_size, 2*embed_dim+aux_dim] * [2*embed_dim+aux_dim, 1] = [batch_size, 1]
        #if reg_hidden > 0: ,[batch_size, reg_hidden+aux_dim] * [reg_hidden+aux_dim, 1] = [batch_size, 1]
        q_pred = tf.matmul(last_output, last_w)

        ## first order reconstruction loss
        loss_recons = 2 * tf.trace(tf.matmul(tf.transpose(cur_message_layer), tf.sparse_tensor_dense_matmul(tf.cast(self.laplacian_param,tf.float32), cur_message_layer)))
        edge_num = tf.sparse_reduce_sum(self.n2nsum_param)
        loss_recons = tf.divide(loss_recons, edge_num)

        if self.IsPrioritizedSampling:
            self.TD_errors = tf.reduce_sum(tf.abs(self.target - q_pred), axis=1)    # for updating Sumtree
            if self.IsHuberloss:
                loss_rl = tf.losses.huber_loss(self.ISWeights * self.target, self.ISWeights * q_pred)
            else:
                loss_rl = tf.reduce_mean(self.ISWeights * tf.squared_difference(self.target, q_pred))
        else:
            if self.IsHuberloss:
                loss_rl = tf.losses.huber_loss(self.target, q_pred)
            else:
                loss_rl = tf.losses.mean_squared_error(self.target, q_pred)

        loss = loss_rl + Alpha * loss_recons
        #
        # loss = loss_rl

        # self.lossRecons = loss_recons
        # self.lossRL = loss_rl

        trainStep = tf.train.AdamOptimizer(self.learning_rate).minimize(loss)

        #[node_cnt, batch_size] * [batch_size, embed_dim] = [node_cnt, embed_dim]
        rep_y = tf.sparse_tensor_dense_matmul(tf.cast(self.rep_global, tf.float32), y_potential)
        #[[node_cnt, embed_dim], [node_cnt, embed_dim]] = [node_cnt, 2*embed_dim]
        # embed_s_a_all = tf.concat([cur_message_layer,rep_y],1)
        # # [node_cnt, embed_dim, embed_dim]
        temp1 = tf.matmul(tf.expand_dims(cur_message_layer, axis=2),tf.expand_dims(rep_y, axis=1))
        # [node_cnt embed_dim]
        Shape1 = tf.shape(cur_message_layer)
        # [batch_size, embed_dim], first transform
        embed_s_a_all = tf.reshape(tf.matmul(temp1, tf.reshape(tf.tile(cross_product,[Shape1[0],1]),[Shape1[0],Shape1[1],1])),Shape1)

        #[node_cnt, 2 * embed_dim]
        last_output = embed_s_a_all
        if self.reg_hidden > 0:
            #[node_cnt, 2 * embed_dim] * [2 * embed_dim, reg_hidden] = [node_cnt, reg_hidden1]
            hidden = tf.matmul(embed_s_a_all, h1_weight)

            last_output = tf.nn.relu(hidden)
            #[node_cnt, reg_hidden1] * [reg_hidden1, reg_hidden2] = [node_cnt, reg_hidden2]
            # last_output_hidden = tf.matmul(last_output1, h2_weight)
            # last_output = tf.nn.relu(last_output_hidden)

        #[node_cnt, batch_size] * [batch_size, aux_dim] = [node_cnt, aux_dim]
        rep_aux = tf.sparse_tensor_dense_matmul(tf.cast(self.rep_global, tf.float32), self.aux_input)

        #if reg_hidden == 0: , [[node_cnt, 2 * embed_dim], [node_cnt, aux_dim]] = [node_cnt, 2*embed_dim + aux_dim]
        #if reg_hidden > 0: , [[node_cnt, reg_hidden], [node_cnt, aux_dim]] = [node_cnt, reg_hidden + aux_dim]
        last_output = tf.concat([last_output,rep_aux],1)

        #if reg_hidden == 0: , [node_cnt, 2 * embed_dim + aux_dim] * [2 * embed_dim + aux_dim, 1] = [node_cnt，1]
        #f reg_hidden > 0: , [node_cnt, reg_hidden + aux_dim] * [reg_hidden + aux_dim, 1] = [node_cnt，1]
        q_on_all = tf.matmul(last_output, last_w)  # [node_cnt, 1]


        return loss, trainStep, q_pred, q_on_all, tf.trainable_variables()

    def gen_graph(self, num_min: int, num_max: int, ba_m: int = 4) -> nx.Graph:

        n = np.random.randint(num_min, num_max + 1)
        n1, n2 = n // 2, n - n // 2

        ba_m1 = random.choice([2, 3, 4, 5, 6, 7, 8])
        ba_m2 = random.choice([2, 3, 4, 5, 6, 7, 8])

        g1 = nx.barabasi_albert_graph(n1, ba_m1)
        g2 = nx.barabasi_albert_graph(n2, ba_m2)

        mapping = {u: u + n1 for u in g2.nodes()}
        g2 = nx.relabel_nodes(g2, mapping)

        g = nx.Graph()
        g.add_edges_from(g1.edges())
        g.add_edges_from(g2.edges())

        m_total = g1.number_of_edges() + g2.number_of_edges()
        k = np.random.randint(int(0.05 * m_total), int(0.25 * m_total) + 1)

        nodes1, nodes2 = list(g1.nodes()), list(g2.nodes())

        # 改为完全随机选择节点（均匀分布）
        for _ in range(k):
            u = random.choice(nodes1)
            v = random.choice(nodes2)
            g.add_edge(u, v)

        # 为所有节点添加weight和weight2特征
        for u in g1.nodes():
            g.nodes[u]["weight"] = 1
            g.nodes[u]["weight2"] = np.random.random()  # 0到1随机值
            g.nodes[u]["weight3"] = np.random.random()  # 0到1随机值

        for u in g2.nodes():
            g.nodes[u]["weight"] = -1
            g.nodes[u]["weight2"] = np.random.random()  # 0到1随机值
            g.nodes[u]["weight3"] = np.random.random()  # 0到1随机值

        g.graph["density"] = 1.0

        return g

    def gen_new_graphs(self, num_min, num_max):
        print('\ngenerating new training graphs...')
        sys.stdout.flush()
        self.ClearTrainGraphs()
        cdef int i
        for i in tqdm(range(500)):
            g = self.gen_graph(num_min, num_max)
            self.InsertGraph(g, is_test=False)

    def ClearTrainGraphs(self):
        self.ngraph_train = 0
        self.TrainSet.Clear()

    def ClearTestGraphs(self):
        self.ngraph_test = 0
        self.TestSet.Clear()

    def InsertGraph(self,g,is_test):
        cdef int t
        # 🔥 从networkx图中提取密度信息
        density = g.graph.get('density', 1.0)  # 默认值为1.0
        density2 = g.graph.get('density2', 1.0)  # 默认值为1.0

        if is_test:
            t = self.ngraph_test
            self.ngraph_test += 1
            # 🔥 修改：传递密度值到GenNetwork
            graph_obj = self.GenNetwork(g, density, density2)
            self.TestSet.InsertGraph(t, graph_obj)
        else:
            t = self.ngraph_train
            self.ngraph_train += 1
            # 🔥 修改：传递密度值到GenNetwork
            graph_obj = self.GenNetwork(g, density, density2)
            self.TrainSet.InsertGraph(t, graph_obj)


    def InsertGraph1(self,g,is_test):
        cdef int t
        # 🔥 从networkx图中提取密度信息
        density = g.graph.get('density', 1.0)  # 默认值为1.0
        density2 = g.graph.get('density2', 1.0)  # 默认值为1.0

        if is_test:
            t = self.ngraph_test
            self.ngraph_test += 1
            # 🔥 修改：传递密度值到GenNetwork
            graph_obj = self.GenNetwork(g, density, density2)
            self.TestSet.InsertGraph(t, graph_obj)
        else:
            t = self.ngraph_train
            self.ngraph_train += 1
            # 🔥 修改：传递密度值到GenNetwork
            graph_obj = self.GenNetwork(g, density, density2)
            self.TrainSet.InsertGraph(t, graph_obj)



    #pass
    def PrepareValidData(self):
        print('\ngenerating validation graphs...')
        sys.stdout.flush()
        cdef double result_degree = 0.0
        cdef double result_betweeness = 0.0

        for i in tqdm(range(n_valid)):
            g = self.gen_graph(30, 50)
            g_degree = g.copy()
            # g_betweenness = g.copy()
            # result_degree += self.HXA(g_degree,'HDA')
            # result_betweeness += self.HXA(g_betweenness,'HBA')
            self.InsertGraph(g, is_test=True)
        print ('Validation of HDA: %.16f'%(result_degree / n_valid))
        print ('Validation of HBA: %.16f'%(result_betweeness / n_valid))



    def Run_simulator(self, int num_seq, double eps, TrainSet, int n_step):
        cdef int num_env = len(self.env_list)
        cdef int n = 0
        cdef int i
        while n < num_seq:
            for i in range(num_env):
                if self.env_list[i].graph.num_nodes == 0 or self.env_list[i].isTerminal():
                    if self.env_list[i].graph.num_nodes > 0 and self.env_list[i].isTerminal():
                        n = n + 1
                        self.env_list[i].addCurrentEpisode(n_step)
                    g_sample= TrainSet.Sample()
                    self.env_list[i].s0(g_sample, 'null')
                    # self.env_list[i].debug()
                    # sys.exit(0)
                    self.g_list[i] = self.env_list[i].graph
            if n >= num_seq:
                break

            Random = False
            if random.uniform(0,1) >= eps:
                pred = self.PredictWithCurrentQNet(self.g_list, [env.action_list for env in self.env_list])
            else:
                Random = True

            for i in range(num_env):
                if (Random):
                    a_t = self.env_list[i].randomAction()
                else:
                    a_t = self.argMax(pred[i])
                self.env_list[i].step(a_t)
    #pass
    def PlayGame(self,int n_traj, double eps):
        self.Run_simulator(n_traj, eps, self.TrainSet, N_STEP)


    def SetupTrain(self, idxes, g_list, covered, actions, target):
        self.m_y = target
        self.inputs['target'] = self.m_y
        prepareBatchGraph = PrepareBatchGraph.py_PrepareBatchGraph(aggregatorID)
        prepareBatchGraph.SetupTrain(idxes, g_list, covered, actions)
        self.inputs['action_select'] = prepareBatchGraph.act_select
        self.inputs['rep_global'] = prepareBatchGraph.rep_global
        self.inputs['n2nsum_param'] = prepareBatchGraph.n2nsum_param
        self.inputs['laplacian_param'] = prepareBatchGraph.laplacian_param
        self.inputs['subgsum_param'] = prepareBatchGraph.subgsum_param
        self.inputs['node_input'] = prepareBatchGraph.node_feat
        self.inputs['aux_input'] = prepareBatchGraph.aux_feat


    def SetupPredAll(self, idxes, g_list, covered):
        prepareBatchGraph = PrepareBatchGraph.py_PrepareBatchGraph(aggregatorID)
        prepareBatchGraph.SetupPredAll(idxes, g_list, covered)
        self.inputs['rep_global'] = prepareBatchGraph.rep_global
        self.inputs['n2nsum_param'] = prepareBatchGraph.n2nsum_param
        # self.inputs['laplacian_param'] = prepareBatchGraph.laplacian_param
        self.inputs['subgsum_param'] = prepareBatchGraph.subgsum_param
        self.inputs['node_input'] = prepareBatchGraph.node_feat
        self.inputs['aux_input'] = prepareBatchGraph.aux_feat


        return prepareBatchGraph.idx_map_list

    def Predict(self,g_list,covered,isSnapSnot):
        cdef int n_graphs = len(g_list)
        cdef int i, j, k, bsize
        for i in range(0, n_graphs, BATCH_SIZE):
            bsize = BATCH_SIZE
            if (i + BATCH_SIZE) > n_graphs:
                bsize = n_graphs - i
            batch_idxes = np.zeros(bsize)
            for j in range(i, i + bsize):
                batch_idxes[j - i] = j
            batch_idxes = np.int32(batch_idxes)

            idx_map_list = self.SetupPredAll(batch_idxes, g_list, covered)
            if isSnapSnot:
                result = self.session.run([self.q_on_allT], feed_dict={
                    self.rep_global: self.inputs['rep_global'],
                    self.n2nsum_param: self.inputs['n2nsum_param'],
                    self.subgsum_param: self.inputs['subgsum_param'],
                    self.node_input: self.inputs['node_input'],
                    self.aux_input: np.array(self.inputs['aux_input'])
                })
            else:
                result = self.session.run([self.q_on_all], feed_dict={
                    self.rep_global: self.inputs['rep_global'],
                    self.n2nsum_param: self.inputs['n2nsum_param'],
                    self.subgsum_param: self.inputs['subgsum_param'],
                    self.node_input: self.inputs['node_input'],
                    self.aux_input: np.array(self.inputs['aux_input'])
                })
            raw_output = result[0]
            pos = 0
            pred = []
            for j in range(i, i + bsize):
                idx_map = idx_map_list[j-i]
                cur_pred = np.zeros(len(idx_map))
                for k in range(len(idx_map)):
                    if idx_map[k] < 0:
                        cur_pred[k] = -inf
                    else:
                        cur_pred[k] = raw_output[pos]
                        pos += 1
                for k in covered[j]:
                    cur_pred[k] = -inf
                pred.append(cur_pred)
            assert (pos == len(raw_output))
        return pred

    def PredictWithCurrentQNet(self,g_list,covered):
        result = self.Predict(g_list,covered,False)
        return result

    def PredictWithSnapshot(self,g_list,covered):
        result = self.Predict(g_list,covered,True)
        return result
    #pass
    def TakeSnapShot(self):
       self.session.run(self.UpdateTargetQNetwork)





    def Fit(self):
        sample = self.env_list[0].sampling(BATCH_SIZE)
        ness = False
        cdef int i
        for i in range(BATCH_SIZE):
            if (not sample.list_term[i]):
                ness = True
                break
        if ness:
            if self.IsDoubleDQN:
                double_list_pred = self.PredictWithCurrentQNet(sample.list_s_prime_graphs, sample.list_s_primes)
                double_list_predT = self.PredictWithSnapshot(sample.list_s_prime_graphs, sample.list_s_primes)
                list_pred = [a[self.argMax(b)] for a, b in zip(double_list_predT, double_list_pred)]
            else:
                list_pred = self.PredictWithSnapshot(sample.list_s_prime_graphs, sample.list_s_primes)

        list_target = np.zeros([BATCH_SIZE, 1])

        for i in range(BATCH_SIZE):
            q_rhs = 0
            if (not sample.list_term[i]):
                if self.IsDoubleDQN:
                    q_rhs=GAMMA * list_pred[i]
                else:
                    q_rhs=GAMMA * self.Max(list_pred[i])
            q_rhs += sample.list_rt[i]
            list_target[i] = q_rhs
            # list_target.append(q_rhs)
        if self.IsPrioritizedSampling:
            return self.fit_with_prioritized(sample.b_idx,sample.ISWeights,sample.g_list, sample.list_st, sample.list_at,list_target)
        else:
            return self.fit(sample.g_list, sample.list_st, sample.list_at,list_target)

    def fit_with_prioritized(self,tree_idx,ISWeights,g_list,covered,actions,list_target):
        cdef double loss = 0.0
        cdef int n_graphs = len(g_list)
        cdef int i, j, bsize
        for i in range(0,n_graphs,BATCH_SIZE):
            bsize = BATCH_SIZE
            if (i + BATCH_SIZE) > n_graphs:
                bsize = n_graphs - i
            batch_idxes = np.zeros(bsize)
            # batch_idxes = []
            for j in range(i, i + bsize):
                batch_idxes[j-i] = j
                # batch_idxes.append(j)
            batch_idxes = np.int32(batch_idxes)

            self.SetupTrain(batch_idxes, g_list, covered, actions,list_target)
            result = self.session.run([self.trainStep,self.TD_errors,self.loss],feed_dict={
                                        self.action_select : self.inputs['action_select'],
                                        self.rep_global : self.inputs['rep_global'],
                                        self.n2nsum_param : self.inputs['n2nsum_param'],
                                        self.laplacian_param : self.inputs['laplacian_param'],
                                        self.subgsum_param : self.inputs['subgsum_param'],
                                        self.node_input: self.inputs['node_input'],
                                        self.aux_input : np.array(self.inputs['aux_input']),
                                        self.ISWeights : np.mat(ISWeights).T,
                                        self.target : self.inputs['target']})
            self.nStepReplayMem.batch_update(tree_idx, result[1])
            loss += result[2]*bsize
        return loss / len(g_list)


    def fit(self,g_list,covered,actions,list_target):
        cdef double loss = 0.0
        cdef int n_graphs = len(g_list)
        cdef int i, j, bsize
        for i in range(0,n_graphs,BATCH_SIZE):
            bsize = BATCH_SIZE
            if (i + BATCH_SIZE) > n_graphs:
                bsize = n_graphs - i
            batch_idxes = np.zeros(bsize)
            # batch_idxes = []
            for j in range(i, i + bsize):
                batch_idxes[j-i] = j
                # batch_idxes.append(j)
            batch_idxes = np.int32(batch_idxes)

            self.SetupTrain(batch_idxes, g_list, covered, actions,list_target)
            result = self.session.run([self.loss,self.trainStep],feed_dict={
                                        self.action_select : self.inputs['action_select'],
                                        self.rep_global : self.inputs['rep_global'],
                                        self.n2nsum_param : self.inputs['n2nsum_param'],
                                        self.laplacian_param : self.inputs['laplacian_param'],
                                        self.subgsum_param : self.inputs['subgsum_param'],
                                        self.node_input: self.inputs['node_input'],
                                        self.aux_input: np.array(self.inputs['aux_input']),
                                        self.target : self.inputs['target']})
            loss += result[0]*bsize
        return loss / len(g_list)
    #pass

    def Train(self):

        # # 创建 PrepareBatchGraph 实例 (aggregatorID=0)
        # self.env_list[0].debug()
        #
        #
        # sys.exit(0)

        print("\n===== 开始训练过程 =====")
        print("[阶段1] 准备验证数据...")
        self.PrepareValidData()
        print(f"[配置] 生成节点数{NUM_MIN}-{NUM_MAX}的新图集")
        self.gen_new_graphs(NUM_MIN, NUM_MAX)

        print("\n[阶段2] 初始热身阶段（10场预训练）")
        cdef int i, iter, idx
        for i in range(10):
            sys.stdout.write(f"  进行热身游戏 {i + 1}/10\r")
            sys.stdout.flush()  # 确保立即输出
            self.PlayGame(100, 1)
        print("\n完成热身训练")

        print("[系统] 创建初始快照...")
        self.TakeSnapShot()

        cdef double eps_start = 1.0
        cdef double eps_end = 0.05
        cdef double eps_step = 10000.0
        cdef int loss = 0
        cdef double frac, start, end

        save_dir = './models/Model_powerlaw'
        print(f"\n[存储] 模型保存目录: {save_dir}")
        if not os.path.exists(save_dir):
            print("  创建存储目录...")
            os.mkdir(save_dir)

        VCFile = '%s/ModelVC_%d_%d.csv' % (save_dir, NUM_MIN, NUM_MAX)
        print(f"[存储] 创建验证记录文件: {VCFile}")
        f_out = open(VCFile, 'w')

        print(f"\n[阶段3] 主训练循环开始（共{MAX_ITERATION}轮）")
        for iter in range(MAX_ITERATION):
            start = time.perf_counter()
            if iter % 100 == 0:
                print(f"\n—— 第 {iter}/{MAX_ITERATION} 轮 ——")

            # 动态调整探索率
            eps = eps_end + max(0., (eps_start - eps_end) * (eps_step - iter) / eps_step)
            if iter % 100 == 0:
                print(f"  当前探索率ε: {eps:.4f}")

            # 每5000轮重新生成图数据
            if iter and iter % 5000 == 0:
                print("\n[刷新] 重新生成训练图集...")
                self.gen_new_graphs(NUM_MIN, NUM_MAX)

            # 每10轮进行探索游戏
            if iter % 10 == 0:
                sys.stdout.write("  进行10场探索游戏...\r")
                sys.stdout.flush()  # 确保立即输出
                self.PlayGame(10, eps)

            # 每300轮验证评估
            if iter % 300 == 0:
                print("\n[评估] 开始周期性验证")
                if iter == 0:
                    N_start = start
                    print("  初始基准测试...")
                else:
                    N_start = N_end

                frac = 0.0
                test_start = time.time()
                print(f"  正在验证{n_valid}个测试图...")
                for idx in range(n_valid):
                    current_frac = self.Test(idx)
                    frac += current_frac

                    sys.stdout.write(f"    进度 {idx + 1}/{n_valid} | 当前VC: {current_frac:.4f}\r")
                    sys.stdout.flush()  # 确保立即输出

                test_end = time.time()
                avg_vc = frac / n_valid
                f_out.write('%.16f\n' % (avg_vc))
                f_out.flush()

                print(f"\n[结果] 第{iter}轮验证结果:")
                print(f"  平均VC大小: {avg_vc:.6f}")
                print(f"  验证耗时: {test_end - test_start:.2f}秒")

                N_end = time.perf_counter()
                print(f"  本阶段耗时: {N_end - N_start:.2f}秒")
                sys.stdout.flush()

                model_path = '%s/nrange_%d_%d_iter_%d.ckpt' % (save_dir, NUM_MIN, NUM_MAX, iter)
                print(f"[存储] 保存模型到: {model_path}")
                self.SaveModel(model_path)

            # 定期更新快照
            if iter % UPDATE_TIME == 0:
                print("[系统] 更新训练快照...")
                self.TakeSnapShot()

            # 模型训练
            if iter % 100 == 0:
                sys.stdout.write("  正在进行模型训练...\r")
                sys.stdout.flush()  # 确保立即输出

            loss = self.Fit()

            # 进度提示
            if iter % 100 == 0:
                print(f"  iter={iter}, loss={loss:.6f}")
                elapsed = time.perf_counter() - start
                remain = (MAX_ITERATION - iter) * (elapsed / 100)
                print(f"[进度] 已完成 {iter}/{MAX_ITERATION} | 预计剩余: {remain / 60:.1f}分钟")

        print("\n===== 训练完成 =====")
        print("[系统] 关闭验证记录文件")
        f_out.close()
        print("[存储] 最终模型已保存")


    def findModel(self):
        VCFile = './models/Model_powerlaw/ModelVC_%d_%d.csv'%(NUM_MIN, NUM_MAX)
        vc_list = []
        for line in open(VCFile):
            vc_list.append(float(line))
        start_loc = 33
        max_vc = start_loc + np.argmax(vc_list[start_loc:])
        best_model_iter = 300 * max_vc
        best_model = './models/Model_powerlaw/nrange_%d_%d_iter_%d.ckpt' % (NUM_MIN, NUM_MAX, best_model_iter)
        return best_model

    def Evaluate(self, data_test, model_file=None):
        if model_file == None:  #if user do not specify the model_file
            model_file = self.findModel()
        print ('The best model is :%s'%(model_file))
        sys.stdout.flush()
        self.LoadModel(model_file)
        cdef int n_test = 100
        cdef int i
        result_list_score = []
        result_list_time = []
        sys.stdout.flush()
        for i in tqdm(range(n_test)):
            g_path = '%s/'%data_test + 'g_%d'%i
            g = nx.read_gml(g_path)
            self.InsertGraph1(g, is_test=True)
            t1 = time.time()
            val, sol = self.GetSol(i)
            t2 = time.time()
            result_list_score.append(val)
            result_list_time.append(t2-t1)
        self.ClearTestGraphs()
        score_mean = np.mean(result_list_score)
        score_std = np.std(result_list_score)
        time_mean = np.mean(result_list_time)
        time_std = np.std(result_list_time)
        return  score_mean, score_std, time_mean, time_std


    def Evaluate_greedyint(self, data_test):
        """
        使用贪心策略（GreedyIntRun）评估测试数据集
        """
        print('[评估] 使用贪心策略（GreedyIntRun）进行评估')
        print(f'测试数据路径: {data_test}')

        sys.stdout.flush()

        cdef int n_test = 100
        cdef int i
        result_list_score = []
        result_list_time = []

        sys.stdout.flush()
        for i in tqdm(range(n_test)):
            g_path = '%s/' % data_test + 'g_%d' % i
            g = nx.read_gml(g_path)

            # 将图插入测试集
            self.InsertGraph1(g, is_test=True)
            # 获取测试图
            test_graph = self.TestSet.Get(0)
            # 创建环境并运行贪心策略
            greedy_env = mvc_env.py_MvcEnv(NUM_MAX)
            greedy_env.s0(test_graph, 'null')

            t1 = time.time()

            # ✅ 运行贪心策略
            val = greedy_env.GreedyIntRun()

            t2 = time.time()

            result_list_score.append(val)
            result_list_time.append(t2 - t1)

            # 清除当前测试图，准备下一个
            self.ClearTestGraphs()

        # 最终清除
        self.ClearTestGraphs()

        # 计算统计结果
        score_mean = np.mean(result_list_score)
        score_std = np.std(result_list_score)
        time_mean = np.mean(result_list_time)
        time_std = np.std(result_list_time)


        return score_mean, score_std, time_mean, time_std

    def Evaluate_random(self, data_test):
        """
        使用随机策略（RandomRun）评估测试数据集
        """
        print('[评估] 使用随机策略（RandomRun）进行评估')
        print(f'测试数据路径: {data_test}')

        sys.stdout.flush()

        cdef int n_test = 100
        cdef int i
        result_list_score = []
        result_list_time = []

        sys.stdout.flush()
        for i in tqdm(range(n_test)):
            g_path = '%s/' % data_test + 'g_%d' % i
            g = nx.read_gml(g_path)

            # 将图插入测试集
            self.InsertGraph1(g, is_test=True)
            # 获取测试图
            test_graph = self.TestSet.Get(0)
            # 创建环境并运行随机策略
            random_env = mvc_env.py_MvcEnv(NUM_MAX)
            random_env.s0(test_graph, 'null')

            t1 = time.time()

            # ✅ 运行随机策略
            val = random_env.RandomRun()

            t2 = time.time()

            result_list_score.append(val)
            result_list_time.append(t2 - t1)

            # 清除当前测试图，准备下一个
            self.ClearTestGraphs()

        # 最终清除
        self.ClearTestGraphs()

        # 计算统计结果
        score_mean = np.mean(result_list_score)
        score_std = np.std(result_list_score)
        time_mean = np.mean(result_list_time)
        time_std = np.std(result_list_time)

        return score_mean, score_std, time_mean, time_std

    def Evaluate_BOMP(self, data_test):
        """
        使用BOMP策略（BOMPRun）评估测试数据集
        """
        print('[评估] 使用BOMP策略（BOMPRun）进行评估')
        print(f'测试数据路径: {data_test}')

        sys.stdout.flush()

        cdef int n_test = 100
        cdef int i
        result_list_score = []
        result_list_time = []

        sys.stdout.flush()
        for i in tqdm(range(n_test)):
            g_path = '%s/' % data_test + 'g_%d' % i
            g = nx.read_gml(g_path)

            # 将图插入测试集
            self.InsertGraph1(g, is_test=True)
            # 获取测试图
            test_graph = self.TestSet.Get(0)
            # 创建环境并运行贪心策略
            greedy_env = mvc_env.py_MvcEnv(NUM_MAX)
            greedy_env.s0(test_graph, 'null')

            t1 = time.time()

            # ✅ 运行贪心策略
            val = greedy_env.BOMPRun()

            t2 = time.time()

            result_list_score.append(val)
            result_list_time.append(t2 - t1)

            # 清除当前测试图，准备下一个
            self.ClearTestGraphs()

        # 最终清除
        self.ClearTestGraphs()

        # 计算统计结果
        score_mean = np.mean(result_list_score)
        score_std = np.std(result_list_score)
        time_mean = np.mean(result_list_time)
        time_std = np.std(result_list_time)

        return score_mean, score_std, time_mean, time_std

    def Evaluate_ExtremeExpressed(self, data_test):
        """
        使用ExtremeExpressed策略（ExtremeExpressedRun）评估测试数据集
        """
        print('[评估] 使用ExtremeExpressed策略（ExtremeExpressedRun）进行评估')
        print(f'测试数据路径: {data_test}')

        sys.stdout.flush()

        cdef int n_test = 100
        cdef int i
        result_list_score = []
        result_list_time = []

        sys.stdout.flush()
        for i in tqdm(range(n_test)):
            g_path = '%s/' % data_test + 'g_%d' % i
            g = nx.read_gml(g_path)

            # 将图插入测试集
            self.InsertGraph1(g, is_test=True)
            # 获取测试图
            test_graph = self.TestSet.Get(0)
            # 创建环境并运行贪心策略
            greedy_env = mvc_env.py_MvcEnv(NUM_MAX)
            greedy_env.s0(test_graph, 'null')

            t1 = time.time()

            # ✅ 运行贪心策略
            val = greedy_env.ExtremeExpressedRun()

            t2 = time.time()

            result_list_score.append(val)
            result_list_time.append(t2 - t1)

            # 清除当前测试图，准备下一个
            self.ClearTestGraphs()

        # 最终清除
        self.ClearTestGraphs()

        # 计算统计结果
        score_mean = np.mean(result_list_score)
        score_std = np.std(result_list_score)
        time_mean = np.mean(result_list_time)
        time_std = np.std(result_list_time)

        return score_mean, score_std, time_mean, time_std

    def Evaluate_ExtremeExpressed2(self, data_test):
        """
        使用ExtremeExpressed策略（ExtremeExpressedRun）评估测试数据集
        """
        print('[评估] 使用ExtremeExpressed策略（ExtremeExpressedRun）进行评估')
        print(f'测试数据路径: {data_test}')

        sys.stdout.flush()

        cdef int n_test = 100
        cdef int i
        result_list_score = []
        result_list_time = []

        sys.stdout.flush()
        for i in tqdm(range(n_test)):
            g_path = '%s/' % data_test + 'g_%d' % i
            g = nx.read_gml(g_path)

            # 将图插入测试集
            self.InsertGraph1(g, is_test=True)
            # 获取测试图
            test_graph = self.TestSet.Get(0)
            # 创建环境并运行贪心策略
            greedy_env = mvc_env.py_MvcEnv(NUM_MAX)
            greedy_env.s0(test_graph, 'null')

            t1 = time.time()

            # ✅ 运行贪心策略
            val = greedy_env.ExtremeExpressedRun2()

            t2 = time.time()

            result_list_score.append(val)
            result_list_time.append(t2 - t1)

            # 清除当前测试图，准备下一个
            self.ClearTestGraphs()

        # 最终清除
        self.ClearTestGraphs()

        # 计算统计结果
        score_mean = np.mean(result_list_score)
        score_std = np.std(result_list_score)
        time_mean = np.mean(result_list_time)
        time_std = np.std(result_list_time)

        return score_mean, score_std, time_mean, time_std

    def Evaluate_ExtremeNeighbours(self, data_test):
        """
        使用ExtremeNeighbours策略（ExtremeNeighboursRun）评估测试数据集
        """
        print('[评估] 使用ExtremeNeighbours策略（ExtremeNeighboursRun）进行评估')
        print(f'测试数据路径: {data_test}')

        sys.stdout.flush()

        cdef int n_test = 100
        cdef int i
        result_list_score = []
        result_list_time = []

        sys.stdout.flush()
        for i in tqdm(range(n_test)):
            g_path = '%s/' % data_test + 'g_%d' % i
            g = nx.read_gml(g_path)

            # 将图插入测试集
            self.InsertGraph1(g, is_test=True)
            # 获取测试图
            test_graph = self.TestSet.Get(0)
            # 创建环境并运行贪心策略
            greedy_env = mvc_env.py_MvcEnv(NUM_MAX)
            greedy_env.s0(test_graph, 'null')

            t1 = time.time()

            # ✅ 运行贪心策略
            val = greedy_env.ExtremeNeighboursRun()

            t2 = time.time()

            result_list_score.append(val)
            result_list_time.append(t2 - t1)

            # 清除当前测试图，准备下一个
            self.ClearTestGraphs()

        # 最终清除
        self.ClearTestGraphs()

        # 计算统计结果
        score_mean = np.mean(result_list_score)
        score_std = np.std(result_list_score)
        time_mean = np.mean(result_list_time)
        time_std = np.std(result_list_time)

        return score_mean, score_std, time_mean, time_std

    def Evaluate_PageRank(self, data_test):
        """
        使用PageRank策略（PageRankRun）评估测试数据集
        """
        print('[评估] 使用PageRank策略（PageRankRun）进行评估')
        print(f'测试数据路径: {data_test}')

        sys.stdout.flush()

        cdef int n_test = 100
        cdef int i
        result_list_score = []
        result_list_time = []

        sys.stdout.flush()
        for i in tqdm(range(n_test)):
            g_path = '%s/' % data_test + 'g_%d' % i
            g = nx.read_gml(g_path)

            # 将图插入测试集
            self.InsertGraph1(g, is_test=True)
            # 获取测试图
            test_graph = self.TestSet.Get(0)
            # 创建环境并运行贪心策略
            greedy_env = mvc_env.py_MvcEnv(NUM_MAX)
            greedy_env.s0(test_graph, 'null')

            t1 = time.time()

            # ✅ 运行贪心策略
            val = greedy_env.PageRankRun()

            t2 = time.time()

            result_list_score.append(val)
            result_list_time.append(t2 - t1)

            # 清除当前测试图，准备下一个
            self.ClearTestGraphs()

        # 最终清除
        self.ClearTestGraphs()

        # 计算统计结果
        score_mean = np.mean(result_list_score)
        score_std = np.std(result_list_score)
        time_mean = np.mean(result_list_time)
        time_std = np.std(result_list_time)

        return score_mean, score_std, time_mean, time_std

    def EvaluateRealData(self, model_file, data_test, save_dir, stepRatio=0.0025):
        """
        做三件事：
        1) 获取 solution（优先读 ./solutions/{dataset_tag}/PACIFIER/sol.txt；不存在就调用 GetSolution 计算并保存）
        2) 记录 sol_time（只有计算 solution 时才写入 ./solution_time/PACIFIER.csv）
        3) 用 sol 直接跑 GetTraj(sol) 生成 traj，并写入 {save_dir}/traj.csv

        NOTE:
        - traj.csv 表头仍为: t,node_id,polar
        - 但 node_id 列实际存储 weight_cost（来自 weight_list）
        """

        method = "PACIFIER"
        dataset_tag = os.path.splitext(os.path.basename(data_test))[0]

        sol_dir = os.path.join("./solutions", dataset_tag, method)
        sol_path = os.path.join(sol_dir, "sol.txt")

        time_dir = "./solution_time"
        time_csv = os.path.join(time_dir, "{}.csv".format(method))

        # traj 输出
        if not os.path.exists(save_dir):
            os.makedirs(save_dir)
        result_file = os.path.join(save_dir, "traj.csv")

        # ===== 1) 先读 solution =====
        sol = []
        sol_time = 0.0
        used_cache = False

        # ===== 2) 读取失败/不存在 -> 计算 solution 并保存 + 记录时间 =====
        g = nx.read_gml(data_test)
        num_nodes = nx.number_of_nodes(g)

        if not used_cache:
            print("EvaluateRealData(PACIFIER): 未找到 solution，开始计算并保存到: {}".format(sol_path))

            self.InsertGraph1(g, is_test=True)
            sol, sol_time = self.GetSolution(0, 1)

            if not os.path.exists(sol_dir):
                os.makedirs(sol_dir)

            with open(sol_path, "w") as f:
                for a in sol:
                    f.write(str(int(a)) + "\n")

            print("EvaluateRealData(PACIFIER): solution 已保存, size={}, sol_time={:.6f}s".format(len(sol), sol_time))

            if not os.path.exists(time_dir):
                os.makedirs(time_dir)

            need_header = (not os.path.exists(time_csv))
            with open(time_csv, "a") as f:
                if need_header:
                    f.write("dataset_tag,num_nodes,sol_size,sol_time_sec\n")
                f.write("{},{},{},{:.10f}\n".format(dataset_tag, num_nodes, len(sol), sol_time))

            self.ClearTestGraphs()

        # ===== 3) 用 sol 跑 traj =====
        self.InsertGraph1(g, is_test=True)
        weight_list, polar_list, all_cost = self.GetTraj(0, sol, 1)

        # 写 traj.csv：三列 t,node_id,polar
        # 但 node_id 列实际写 weight_cost（weight_list[k]）
        with open(result_file, "w") as f_out:
            f_out.write("t,node_id,polar\n")

            # 第0项：初始状态
            # t=0, node_id(实际上是weight_cost)=weight_list[0], polar=polar_list[0]
            f_out.write("{},{},{}\n".format(
                0,
                float(weight_list[0]),
                float(polar_list[0])
            ))

            traj_steps = min(len(polar_list), len(weight_list)) - 1
            for k in range(1, traj_steps + 1):
                # 原来你写死 t=0，我这里改成 t=k（更合理）
                # 如果你就要全 0，把下面的 k 改成 0 即可
                f_out.write("{},{},{}\n".format(
                    k,
                    float(weight_list[k]),
                    float(polar_list[k])
                ))

            # 附加注释信息（可选）
            f_out.write("# Total traj steps: {}\n".format(traj_steps))
            f_out.write("# Total removed nodes in sol: {}\n".format(len(sol)))
            f_out.write("# Solution time (sec): {:.10f}\n".format(sol_time))
            f_out.write("# Total cost: {:.10f}\n".format(all_cost))

        self.ClearTestGraphs()
        return

    def GetSolution(self, int gid, int step=1):
        g_list = []
        self.test_env.s0(self.TestSet.Get(gid), 'null')
        g_list.append(self.test_env.graph)
        sol = []
        start = time.time()
        step = int(0.01 * g_list[0].num_nodes)  # step size
        cdef int iter = 0
        cdef int new_action
        cdef int action_index

        while (not self.test_env.isTerminal()):
            print('Iteration:%d' % iter)
            iter += 1
            list_pred = self.PredictWithCurrentQNet(g_list, [self.test_env.action_list])
            batchSol = np.argsort(-list_pred[0])[:step]

            # 获取 batchSol 的长度
            batch_size = len(batchSol)

            for action_index in range(batch_size):
                new_action = batchSol[action_index]

                # 检查是否是最后一个 action
                is_last_action = (action_index == batch_size - 1)

                if not self.test_env.isTerminal():
                    self.test_env.remove(new_action)
                    sol.append(new_action)
                else:
                    # 如果环境已经终止，跳出循环
                    break

        end = time.time()

        sol_time = end - start

        return sol, sol_time

    def GetTraj(self, int gid, sol, int step=1):
        """
        只根据给定 sol 来跑 traj（完全复刻你之前 GetTraj 的执行方式）：
          - 每个 batch 的最后一个 action 用 stepWithoutReward 记 polar/weight/cost
          - 其他 action 用 remove
        注意：不再调用 PredictWithCurrentQNet，不再重新生成 batchSol
        返回：
          weight_list, polar_list, all_cost
        其中 weight_list 的第0项是 0.0（和你原先一致）
        """
        g_list = []
        self.test_env.s0(self.TestSet.Get(gid), 'null')
        g_list.append(self.test_env.graph)

        weight_list = []
        polar_list = []
        all_cost = 0.0

        # 你原来的 step 定义：1%节点数
        step = int(0.01 * g_list[0].num_nodes)
        if step <= 0:
            step = 1

        cdef int action_index
        cdef int new_action
        cdef float weight_cost = 0.0

        # Step0
        weight_list.append(weight_cost)
        polar_list.append(self.test_env.getPolar())

        # 直接按 sol 顺序分 batch 执行
        cdef int i = 0
        cdef int sol_len = len(sol)

        while (i < sol_len) and (not self.test_env.isTerminal()):
            # 当前 batch 的末尾下标
            batch_end = i + step
            if batch_end > sol_len:
                batch_end = sol_len

            # 执行 batch
            for action_index in range(i, batch_end):
                new_action = int(sol[action_index])

                is_last_action = (action_index == batch_end - 1)

                if self.test_env.isTerminal():
                    break

                if is_last_action:
                    # 最后一个：stepWithoutReward + 记录 traj
                    cost = self.test_env.stepWithoutReward(new_action)
                    polar_list.append(-cost * g_list[0].num_nodes)
                    all_cost += cost
                    weight_cost += 0.01
                    weight_list.append(weight_cost)
                    print(f"  Last action {new_action}: cost={cost}, total_cost={all_cost}")
                else:
                    # 其他：remove
                    self.test_env.remove(new_action)

            i = batch_end

        # print(f"Traj done: steps={len(weight_list)-1}, total cost={all_cost}")
        return weight_list, polar_list, all_cost


    def EvaluateRealData_random(self, data_test, save_dir, data_test_name):  #测试真实数据
        cdef double solution_time = 0.0
        test_name = data_test.split('/')[-1].replace('.gml', '.txt')
        save_dir_local = save_dir
        if not os.path.exists(save_dir_local):  #make dir
            os.mkdir(save_dir_local)
        result_file = '%s/%s' % (save_dir_local, test_name)
        # g = nx.read_edgelist(data_test)
        g = nx.read_gml(data_test)
        # g = self.Real2networkx(g_temp)
        with open(result_file, 'w') as f_out:
            print ('testing')
            sys.stdout.flush()
            print ('number of nodes:%d' % (nx.number_of_nodes(g)))
            print ('number of edges:%d' % (nx.number_of_edges(g)))
            step = 1
            self.InsertGraph1(g, is_test=True)
            t1 = time.time()
            val = self.GetSolution_random(0, data_test_name)
            t2 = time.time()
            solution_time = (t2 - t1)
        self.ClearTestGraphs()

        return solution_time, val

    def GetSolution_random(self, int gid, data_test_name):
        g_list = []
        self.test_env.s0(self.TestSet.Get(gid), data_test_name)
        g_list.append(self.test_env.graph)

        val = self.test_env.RandomRun()

        return val

    def EvaluateRealData_ExtremeExpressed(self, data_test, save_dir, data_test_name):  #测试真实数据
        cdef double solution_time = 0.0
        test_name = data_test.split('/')[-1].replace('.gml', '.txt')
        save_dir_local = save_dir
        if not os.path.exists(save_dir_local):  #make dir
            os.mkdir(save_dir_local)
        result_file = '%s/%s' % (save_dir_local, test_name)
        # g = nx.read_edgelist(data_test)
        g = nx.read_gml(data_test)
        # g = self.Real2networkx(g_temp)

        with open(result_file, 'w') as f_out:
            print ('testing')
            sys.stdout.flush()
            print ('number of nodes:%d' % (nx.number_of_nodes(g)))
            print ('number of edges:%d' % (nx.number_of_edges(g)))
            step = 1
            self.InsertGraph1(g, is_test=True)
            t1 = time.time()
            val = self.GetSolution_ExtremeExpressed(0, data_test_name)
            t2 = time.time()
            solution_time = (t2 - t1)
        self.ClearTestGraphs()

        return solution_time, val

    def GetSolution_ExtremeExpressed(self, int gid, data_test_name):
        g_list = []
        self.test_env.s0(self.TestSet.Get(gid), data_test_name)
        g_list.append(self.test_env.graph)

        val = self.test_env.ExtremeExpressedRun()

        return val

    def EvaluateRealData_BOMP(self, data_test, save_dir, data_test_name):  #测试真实数据
        cdef double solution_time = 0.0
        test_name = data_test.split('/')[-1].replace('.gml', '.txt')
        save_dir_local = save_dir
        if not os.path.exists(save_dir_local):  #make dir
            os.mkdir(save_dir_local)
        result_file = '%s/%s' % (save_dir_local, test_name)
        # g = nx.read_edgelist(data_test)
        g = nx.read_gml(data_test)
        # g = self.Real2networkx(g_temp)

        with open(result_file, 'w') as f_out:
            print ('testing')
            sys.stdout.flush()
            print ('number of nodes:%d' % (nx.number_of_nodes(g)))
            print ('number of edges:%d' % (nx.number_of_edges(g)))
            step = 1
            self.InsertGraph1(g, is_test=True)
            t1 = time.time()
            val = self.GetSolution_BOMP(0, data_test_name)
            t2 = time.time()
            solution_time = (t2 - t1)
        self.ClearTestGraphs()

        return solution_time, val

    def GetSolution_BOMP(self, int gid, data_test_name):
        g_list = []
        self.test_env.s0(self.TestSet.Get(gid), data_test_name)
        g_list.append(self.test_env.graph)

        val = self.test_env.BOMPRun()

        return val

    def EvaluateRealData_ExtremeNeighbours(self, data_test, save_dir, data_test_name):  #测试真实数据
        cdef double solution_time = 0.0
        test_name = data_test.split('/')[-1].replace('.gml', '.txt')
        save_dir_local = save_dir
        if not os.path.exists(save_dir_local):  #make dir
            os.mkdir(save_dir_local)
        result_file = '%s/%s' % (save_dir_local, test_name)
        # g = nx.read_edgelist(data_test)
        g = nx.read_gml(data_test)
        # g = self.Real2networkx(g_temp)

        with open(result_file, 'w') as f_out:
            print ('testing')
            sys.stdout.flush()
            print ('number of nodes:%d' % (nx.number_of_nodes(g)))
            print ('number of edges:%d' % (nx.number_of_edges(g)))
            step = 1
            self.InsertGraph1(g, is_test=True)
            t1 = time.time()
            val = self.GetSolution_ExtremeNeighbours(0, data_test_name)
            t2 = time.time()
            solution_time = (t2 - t1)
        self.ClearTestGraphs()

        return solution_time, val

    def GetSolution_ExtremeNeighbours(self, int gid, data_test_name):
        g_list = []
        self.test_env.s0(self.TestSet.Get(gid), data_test_name)
        g_list.append(self.test_env.graph)

        val = self.test_env.ExtremeNeighboursRun()

        return val

    def EvaluateRealData_PageRank(self, data_test, save_dir, data_test_name):  #测试真实数据
        cdef double solution_time = 0.0
        test_name = data_test.split('/')[-1].replace('.gml', '.txt')
        save_dir_local = save_dir
        if not os.path.exists(save_dir_local):  #make dir
            os.mkdir(save_dir_local)
        result_file = '%s/%s' % (save_dir_local, test_name)
        # g = nx.read_edgelist(data_test)
        g = nx.read_gml(data_test)
        # g = self.Real2networkx(g_temp)

        with open(result_file, 'w') as f_out:
            print ('testing')
            sys.stdout.flush()
            print ('number of nodes:%d' % (nx.number_of_nodes(g)))
            print ('number of edges:%d' % (nx.number_of_edges(g)))
            step = 1
            self.InsertGraph1(g, is_test=True)
            t1 = time.time()
            val = self.GetSolution_PageRank(0, data_test_name)
            t2 = time.time()
            solution_time = (t2 - t1)
        self.ClearTestGraphs()

        return solution_time, val

    def GetSolution_PageRank(self, int gid, data_test_name):
        g_list = []
        self.test_env.s0(self.TestSet.Get(gid), data_test_name)
        g_list.append(self.test_env.graph)

        val = self.test_env.PageRankRun()

        return val

    def EvaluateRealData_GreedyInt(self, data_test, save_dir, data_test_name):  #测试真实数据
        cdef double solution_time = 0.0
        test_name = data_test.split('/')[-1].replace('.gml', '.txt')
        save_dir_local = save_dir
        if not os.path.exists(save_dir_local):  #make dir
            os.mkdir(save_dir_local)
        result_file = '%s/%s' % (save_dir_local, test_name)
        # g = nx.read_edgelist(data_test)
        g = nx.read_gml(data_test)
        # g = self.Real2networkx(g_temp)

        with open(result_file, 'w') as f_out:
            print ('testing')
            sys.stdout.flush()
            print ('number of nodes:%d' % (nx.number_of_nodes(g)))
            print ('number of edges:%d' % (nx.number_of_edges(g)))
            step = 1
            self.InsertGraph1(g, is_test=True)
            t1 = time.time()
            val = self.GetSolution_GreedyInt(0, data_test_name)
            t2 = time.time()
            solution_time = (t2 - t1)
        self.ClearTestGraphs()

        return solution_time, val

    def GetSolution_GreedyInt(self, int gid, data_test_name):
        g_list = []
        self.test_env.s0(self.TestSet.Get(gid), data_test_name)
        g_list.append(self.test_env.graph)

        val = self.test_env.GreedyIntRun()

        return val



    def EvaluateSol(self, data_test, sol_file, strategyID=0, reInsertStep=20):
        #evaluate the robust given the solution, strategyID:0,count;2:rank;3:multipy
        sys.stdout.flush()
        # g = nx.read_weighted_edgelist(data_test)
        g = nx.read_gml(data_test)
        g_inner = self.GenNetwork(g)
        # print ('number of nodes:%d'%nx.number_of_nodes(g))
        # print ('number of edges:%d'%nx.number_of_edges(g))
        nodes = list(range(nx.number_of_nodes(g)))
        sol = []
        for line in open(sol_file):
            sol.append(int(line))

        sol_left = list(set(nodes) ^ set(sol))
        if strategyID > 0:
            start = time.time()
            sol_reinsert = self.utils.reInsert(g_inner, sol, sol_left, strategyID, reInsertStep)
            end = time.time()
            print ('reInsert time:%.6f' % (end - start))
        else:
            sol_reinsert = sol
        solution = sol_reinsert + sol_left
        # print ('number of solution nodes:%d'%len(solution))
        Robustness = self.utils.getRobustness(g_inner, solution)
        MaxCCList = self.utils.MaxWccSzList
        return Robustness, MaxCCList, solution

    def Test(self,int gid):
        g_list = []
        self.test_env.s0(self.TestSet.Get(gid), 'null')
        g_list.append(self.test_env.graph)
        cdef double cost = 0.0
        cdef int i
        sol = []
        while (not self.test_env.isTerminal()):
            # cost += 1
            list_pred = self.PredictWithCurrentQNet(g_list, [self.test_env.action_list])
            new_action = self.argMax(list_pred[0])
            cost += self.test_env.stepWithoutReward(new_action)
            sol.append(new_action)
        nodes = list(range(g_list[0].num_nodes))
        solution = sol + list(set(nodes)^set(sol))

        return cost


    def GetSol(self, int gid, int step=1):
        g_list = []
        self.test_env.s0(self.TestSet.Get(gid), 'null')
        g_list.append(self.test_env.graph)
        cdef double cost = 0.0
        sol = []
        # start = time.time()
        cdef int new_action
        while (not self.test_env.isTerminal()):
            list_pred = self.PredictWithCurrentQNet(g_list, [self.test_env.action_list])
            batchSol = np.argsort(-list_pred[0])[:step]
            for new_action in batchSol:
                if not self.test_env.isTerminal():
                    cost += self.test_env.stepWithoutReward(new_action)
                    sol.append(new_action)
                else:
                    break
        # end = time.time()
        # print ('solution obtained time is:%.8f'%(end-start))
        nodes = list(range(g_list[0].num_nodes))
        solution = sol + list(set(nodes)^set(sol))
        # print ('Robustness is:%.8f'%(Robustness))
        return cost, sol


    def SaveModel(self,model_path):
        self.saver.save(self.session, model_path)
        print('model has been saved success!')

    def LoadModel(self,model_path):
        self.saver.restore(self.session, model_path)
        print('restore model from file successfully')


    def GenNetwork(self, g, density, density2):  # networkx2four
        nodes = list(g.nodes())
        edges = list(g.edges())

        # 把任意 node_id 映射到 0..n-1
        node_index = {node: idx for idx, node in enumerate(nodes)}

        # 节点权重（不存在就给默认值）
        weights = []
        for node_id in nodes:
            weights.append(g.nodes[node_id].get('weight', 0.5))

        # 🔥 节点权重2：生成0到1的随机数值
        weights2 = []
        for node_id in nodes:
            weights2.append(g.nodes[node_id].get('weight2', 0.5))

        # 🔥 节点权重2：生成0到1的随机数值
        weights3 = []
        for node_id in nodes:
            weights3.append(g.nodes[node_id].get('weight3', 0.5))



        if len(edges) > 0:
            a, b = zip(*edges)
            A = np.array([node_index[x] for x in a], dtype=np.int32)
            B = np.array([node_index[x] for x in b], dtype=np.int32)
            W = np.array(weights, dtype=np.float32)
            W2 = np.array(weights2, dtype=np.float32)
            W3 = np.array(weights3, dtype=np.float32)
        else:
            A = np.array([0], dtype=np.int32)
            B = np.array([0], dtype=np.int32)
            W = np.array([0.0], dtype=np.float32)
            W2 = np.array([0.0], dtype=np.float32)
            W3 = np.array([0.0], dtype=np.float32)

        return graph.py_Graph(len(nodes), len(edges), A, B, W, W2, W3, density, density2)

    def GenNetwork1(self, g, density, density2):  # networkx2four
        nodes = list(g.nodes())
        edges = list(g.edges())

        # 把任意 node_id 映射到 0..n-1
        node_index = {node: idx for idx, node in enumerate(nodes)}

        # 节点权重（不存在就给默认值）
        weights = []
        weights2 = []

        for node_id in nodes:
            w = g.nodes[node_id].get('weight', 0.5)
            weights2.append(w)
            w = 2.0 * w - 1.0  # 映射[0,1]到[-1,1]
            weights.append(w)

        # 🔥 生成反转权重W2：将weights列表完全逆序
        weights2 = weights2[::-1]  # 列表切片逆序

        if len(edges) > 0:
            a, b = zip(*edges)
            A = np.array([node_index[x] for x in a], dtype=np.int32)
            B = np.array([node_index[x] for x in b], dtype=np.int32)
            W = np.array(weights, dtype=np.float32)
            W2 = np.array(weights2, dtype=np.float32)  # 🔥 逆序权重
        else:
            A = np.array([0], dtype=np.int32)
            B = np.array([0], dtype=np.int32)
            W = np.array([0.0], dtype=np.float32)
            W2 = np.array([0.0], dtype=np.float32)

        return graph.py_Graph(len(nodes), len(edges), A, B, W, W2, density, density2)

    def HXA(self, g, method):
        # 'HDA', 'HBA', 'HPRA', 'HCA'
        sol = []
        G = g.copy()
        while (nx.number_of_edges(G)>0):
            if method == 'HDA':
                dc = nx.degree_centrality(G)
            elif method == 'HBA':
                dc = nx.betweenness_centrality(G)
            elif method == 'HCA':
                dc = nx.closeness_centrality(G)
            elif method == 'HPRA':
                dc = nx.pagerank(G)
            keys = list(dc.keys())
            values = list(dc.values())
            maxTag = np.argmax(values)
            node = keys[maxTag]
            sol.append(node)
            G.remove_node(node)
        solution = sol + list(set(g.nodes())^set(sol))
        solutions = [int(i) for i in solution]
        Robustness = self.utils.getRobustness(self.GenNetwork(g), solutions)
        return Robustness

    def argMax(self, scores):
        cdef int n = len(scores)
        cdef int pos = -1
        cdef double best = -10000000
        cdef int i
        for i in range(n):
            if pos == -1 or scores[i] > best:
                pos = i
                best = scores[i]
        return pos


    def Max(self, scores):
        cdef int n = len(scores)
        cdef int pos = -1
        cdef double best = -10000000
        cdef int i
        for i in range(n):
            if pos == -1 or scores[i] > best:
                pos = i
                best = scores[i]
        return best

