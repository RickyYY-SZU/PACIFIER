from libcpp.vector cimport vector
from libcpp.set cimport set
from libcpp.memory cimport shared_ptr
from libcpp cimport bool
from graph cimport Graph
from libcpp.string cimport string

# 首先需要声明ReplaySample类
cdef extern from "./src/lib/mvc_env.h":
    cdef cppclass ReplaySample:
        ReplaySample(int batch_size)
        vector[shared_ptr[Graph]] g_list
        vector[vector[int]] list_st
        vector[shared_ptr[Graph]] list_s_prime_graphs
        vector[int] list_at
        vector[vector[int]] list_s_primes
        vector[double] list_rt
        vector[bool] list_term


cdef extern from "./src/lib/mvc_env.h":
    cdef cppclass MvcEnv:
        MvcEnv(double _norm)
        void s0(shared_ptr[Graph] _g, const string dataset_tag) except+
        double step(int a)except+
        double stepWithoutReward(int a)except+
        int randomAction()except+
        int betweenAction()except+
        bool isTerminal()except+
        # double getReward(double oldCcNum)except+
        double getReward()except+
        double getMaxConnectedNodesNum()except+

        double getPolar()except+
        double norm
        double CcNum
        shared_ptr[Graph] graph
        vector[vector[int]]  state_seq
        vector[int] act_seq
        vector[int] action_list
        vector[double] reward_seq
        vector[double] sum_rewards
        int numCoveredEdges
        set[int] covered_set
        vector[int] avail_list

        void addCurrentEpisode(int n_step)except+

        # 添加sampling方法声明
        shared_ptr[ReplaySample] sampling(int batch_size) except+  # ✅ 新增

        # 新增的方法声明
        double GreedyIntRun() except+
        double RandomRun() except+
        double BOMPRun() except+
        double ExtremeExpressedRun() except+
        double ExtremeExpressedRun2() except+
        double ExtremeNeighboursRun() except+
        double PageRankRun() except+

        void remove(int a)except+

        void debug()except+

