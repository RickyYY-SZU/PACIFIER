from cython.operator import dereference as deref
from libcpp.memory cimport shared_ptr
import numpy as np
import graph
from graph cimport Graph
import gc
from libc.stdlib cimport free
from cython.operator cimport preincrement as inc  # 新增

# 先定义ReplaySample的Python包装类
cdef class py_ReplaySample:
    cdef shared_ptr[ReplaySample] inner_ReplaySample

    def __cinit__(self, int batch_size):
        self.inner_ReplaySample = shared_ptr[ReplaySample](new ReplaySample(batch_size))

    @property
    def g_list(self):
        """获取图列表"""
        cdef list result = []
        cdef int i
        for i in range(deref(self.inner_ReplaySample).g_list.size()):
            if deref(self.inner_ReplaySample).g_list[i].get() != NULL:
                result.append(self.G2P(deref(deref(self.inner_ReplaySample).g_list[i])))
        return result

    @property
    def list_st(self):
        """获取状态列表"""
        return deref(self.inner_ReplaySample).list_st

    @property
    def list_s_prime_graphs(self):
        """获取下一个状态图列表"""
        cdef list result = []
        cdef int i
        for i in range(deref(self.inner_ReplaySample).list_s_prime_graphs.size()):
            if deref(self.inner_ReplaySample).list_s_prime_graphs[i].get() != NULL:
                result.append(self.G2P(deref(deref(self.inner_ReplaySample).list_s_prime_graphs[i])))
        return result

    @property
    def list_s_primes(self):
        return deref(self.inner_ReplaySample).list_s_primes

    @property
    def list_at(self):
        """获取动作列表"""
        return deref(self.inner_ReplaySample).list_at

    @property
    def list_rt(self):
        """获取奖励列表"""
        return deref(self.inner_ReplaySample).list_rt

    @property
    def list_term(self):
        """获取终止状态列表"""
        return deref(self.inner_ReplaySample).list_term

    cdef G2P(self, Graph graph1):
        num_nodes = graph1.num_nodes  #得到Graph对象的节点个数
        num_edges = graph1.num_edges  #得到Graph对象的连边个数
        edge_list = graph1.edge_list
        nodes_weight = graph1.nodes_weight
        nodes_weight2 = graph1.nodes_weight2
        nodes_weight3 = graph1.nodes_weight3
        density = graph1.density
        density2 = graph1.density2

        cint_edges_from = np.zeros([num_edges], dtype=np.int)
        cint_edges_to = np.zeros([num_edges], dtype=np.int)
        cdouble_nodes_weight = np.zeros([num_nodes], dtype=np.double)
        cdouble_nodes_weight2 = np.zeros([num_nodes], dtype=np.double)
        cdouble_nodes_weight3 = np.zeros([num_nodes], dtype=np.double)
        cdef int i
        for i in range(num_nodes):
            cdouble_nodes_weight[i] = nodes_weight[i]
            cdouble_nodes_weight2[i] = nodes_weight2[i]
            cdouble_nodes_weight3[i] = nodes_weight3[i]

        for i in range(num_edges):
            cint_edges_from[i] = edge_list[i].first
            cint_edges_to[i] = edge_list[i].second
        return graph.py_Graph(num_nodes, num_edges, cint_edges_from, cint_edges_to, cdouble_nodes_weight, cdouble_nodes_weight2, cdouble_nodes_weight3, density, density2)

cdef class py_MvcEnv:
    cdef shared_ptr[MvcEnv] inner_MvcEnv
    cdef shared_ptr[Graph] inner_Graph
    def __cinit__(self,double _norm):
        self.inner_MvcEnv = shared_ptr[MvcEnv](new MvcEnv(_norm))
        self.inner_Graph =shared_ptr[Graph](new Graph())


    def s0(self,_g, dataset_tag):
        self.inner_Graph =shared_ptr[Graph](new Graph())
        deref(self.inner_Graph).num_nodes = _g.num_nodes
        deref(self.inner_Graph).num_edges = _g.num_edges
        deref(self.inner_Graph).edge_list = _g.edge_list
        deref(self.inner_Graph).adj_list = _g.adj_list
        deref(self.inner_Graph).nodes_weight = _g.nodes_weight
        deref(self.inner_Graph).nodes_weight2 = _g.nodes_weight2
        deref(self.inner_Graph).nodes_weight3 = _g.nodes_weight3
        deref(self.inner_Graph).total_nodes_weight =_g.total_nodes_weight
        deref(self.inner_Graph).density = _g.density
        deref(self.inner_Graph).density2 = _g.density2


        if isinstance(dataset_tag, str):
            dataset_tag_b = dataset_tag.encode("utf-8")
        else:
            dataset_tag_b = dataset_tag  # already bytes

        deref(self.inner_MvcEnv).s0(self.inner_Graph, dataset_tag_b)

    def step(self,int a):
        return deref(self.inner_MvcEnv).step(a)

    def stepWithoutReward(self,int a):
        return deref(self.inner_MvcEnv).stepWithoutReward(a)

    def randomAction(self):
        return deref(self.inner_MvcEnv).randomAction()

    def betweenAction(self):
        return deref(self.inner_MvcEnv).betweenAction()

    def isTerminal(self):
        return deref(self.inner_MvcEnv).isTerminal()

    def getReward(self):
        return deref(self.inner_MvcEnv).getReward()

    def getMaxConnectedNodesNum(self):
        return deref(self.inner_MvcEnv).getMaxConnectedNodesNum()

    def getPolar(self):
        return deref(self.inner_MvcEnv).getPolar()

    # ✅ 新增的两个方法
    def GreedyIntRun(self):
        """执行贪心策略并返回累计奖励"""
        return deref(self.inner_MvcEnv).GreedyIntRun()

    def RandomRun(self):
        """执行随机策略并返回累计奖励"""
        return deref(self.inner_MvcEnv).RandomRun()

    def BOMPRun(self):
        """执行BOMP策略并返回累计奖励"""
        return deref(self.inner_MvcEnv).BOMPRun()

    def ExtremeExpressedRun(self):
        return deref(self.inner_MvcEnv).ExtremeExpressedRun()

    def ExtremeExpressedRun2(self):
        return deref(self.inner_MvcEnv).ExtremeExpressedRun2()

    def ExtremeNeighboursRun(self):
        return deref(self.inner_MvcEnv).ExtremeNeighboursRun()

    def PageRankRun(self):
        return deref(self.inner_MvcEnv).PageRankRun()

    @property
    def norm(self):
        return deref(self.inner_MvcEnv).norm

    @property
    def graph(self):
        # temp_innerGraph=deref(self.inner_Graph)   #得到了Graph 对象
        return self.G2P(deref(self.inner_Graph))

    @property
    def state_seq(self):
        return deref(self.inner_MvcEnv).state_seq

    @property
    def act_seq(self):
        return deref(self.inner_MvcEnv).act_seq

    @property
    def action_list(self):
        return deref(self.inner_MvcEnv).action_list

    @property
    def reward_seq(self):
        return deref(self.inner_MvcEnv).reward_seq

    @property
    def sum_rewards(self):
        return deref(self.inner_MvcEnv).sum_rewards

    @property
    def numCoveredEdges(self):
        return deref(self.inner_MvcEnv).numCoveredEdges

    @property
    def covered_set(self):
        return deref(self.inner_MvcEnv).covered_set

    @property
    def avail_list(self):
        return deref(self.inner_MvcEnv).avail_list


    cdef G2P(self,Graph graph1):
        num_nodes = graph1.num_nodes     #得到Graph对象的节点个数
        num_edges = graph1.num_edges    #得到Graph对象的连边个数
        edge_list = graph1.edge_list
        nodes_weight = graph1.nodes_weight
        nodes_weight2 = graph1.nodes_weight2
        nodes_weight3 = graph1.nodes_weight3
        density = graph1.density
        density2 = graph1.density2

        cint_edges_from = np.zeros([num_edges],dtype=np.int)
        cint_edges_to = np.zeros([num_edges],dtype=np.int)
        cdouble_nodes_weight=np.zeros([num_nodes],dtype=np.double)
        cdouble_nodes_weight2 = np.zeros([num_nodes], dtype=np.double)
        cdouble_nodes_weight3 = np.zeros([num_nodes], dtype=np.double)
        cdef int i
        for i in range(num_nodes):
            cdouble_nodes_weight[i]=nodes_weight[i]
            cdouble_nodes_weight2[i] = nodes_weight2[i]
            cdouble_nodes_weight3[i] = nodes_weight3[i]

        for i in range(num_edges):
            cint_edges_from[i]=edge_list[i].first
            cint_edges_to[i] =edge_list[i].second
        return graph.py_Graph(num_nodes,num_edges,cint_edges_from,cint_edges_to,cdouble_nodes_weight,cdouble_nodes_weight2, cdouble_nodes_weight3, density, density2)


    def sampling(self, int batch_size):
        """从经验回放缓冲区采样批次数据"""
        cdef shared_ptr[ReplaySample] cpp_sample = deref(self.inner_MvcEnv).sampling(batch_size)

        if not cpp_sample:
            return None

        # 创建Python包装对象
        cdef py_ReplaySample result = py_ReplaySample(batch_size)
        result.inner_ReplaySample = cpp_sample
        return result

    def addCurrentEpisode(self, int n_step):
        deref(self.inner_MvcEnv).addCurrentEpisode(n_step)

    def remove(self, int a):
        deref(self.inner_MvcEnv).remove(a)

    def debug(self):
        return deref(self.inner_MvcEnv).debug()