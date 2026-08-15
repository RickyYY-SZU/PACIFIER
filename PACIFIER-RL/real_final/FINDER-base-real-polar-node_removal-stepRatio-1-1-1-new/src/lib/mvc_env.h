#ifndef MVC_ENV_H
#define MVC_ENV_H

#include <vector>
#include <random>
#include <set>
#include <memory>
#include "graph.h"
#include "disjoint_set.h"

#include <string>
#include <fstream>
#include <filesystem>   // C++17



#include <functional>
#include <sstream>

#include <chrono>
#include <ctime>
#include <iomanip>
#include <sstream>



// 1. 先声明前向引用
class MvcEnv;


// 2. 定义不依赖MvcEnv的类
class ReplaySample
{
public:
    ReplaySample(int batch_size);
    std::vector<std::shared_ptr<Graph>> g_list, list_s_prime_graphs;
    std::vector<std::vector<int>> list_st, list_s_primes;
    std::vector<int> list_at;
    std::vector<double> list_rt;
    std::vector<bool> list_term;
};

// 3. 定义NStepReplayMem（使用前向声明的MvcEnv）
class NStepReplayMem
{
public:
    NStepReplayMem(int memory_size);

    void Add(std::shared_ptr<Graph> g,
             std::vector<int> s_t,
             int a_t,
             double r_t,
             std::shared_ptr<Graph> s_prime_graph,
             std::vector<int> s_prime,
             bool terminal);

    void Add(std::shared_ptr<MvcEnv> env, int n_step);  // ✅ 使用前向声明

    std::shared_ptr<ReplaySample> Sampling(int batch_size);

    std::vector<std::shared_ptr<Graph>> graphs, s_prime_graphs;
    std::vector<int> actions;
    std::vector<double> rewards;
    std::vector<std::vector<int>> states, s_primes;

    std::vector<bool> terminals;
    int current, count, memory_size;
    std::default_random_engine generator;
    std::uniform_int_distribution<int>* distribution;
};


class MvcEnv : public std::enable_shared_from_this<MvcEnv>
{
public:
    MvcEnv(double _norm, int memory_size = 500000);

    ~MvcEnv();

    void s0(std::shared_ptr<Graph> _g, const std::string& _dataset_tag);

    void remove(int a);

    void GetTwoHop();

    std::string dataset_tag;

    // ===== logging =====
    bool log_enabled = false;
    std::string log_dir;
    std::ofstream log_csv;

    void logStep_(double a, double polar);

        // logging
    void startLogging(const std::string& method_name);
    void stopLogging();

    double step(int a);

    double stepWithoutReward(int a);

    std::vector<double> Betweenness(std::vector< std::vector <int> > adj_list);

    int randomAction();

    int betweenAction();

    bool isTerminal();

    double getReward();

    double getMaxConnectedNodesNum();

    double getNumofConnectedComponents();

    double getPolar();

    double CcNum;

    void printGraph();

    double norm;

    std::shared_ptr<Graph> graph;

    std::vector< std::vector<int> > state_seq;

    std::vector<int> act_seq, action_list;

    std::vector<double> reward_seq, sum_rewards;

    int numCoveredEdges;

    std::set<int> covered_set;

    std::vector<int> avail_list;

    double total_weight;

    double current_weight;

    void getTotalWeight();


    // 内存管理方法
    void addCurrentEpisode(int n_step);
    std::shared_ptr<ReplaySample> sampling(int batch_size);

    // ✅ 现在NStepReplayMem已完全定义，可以正常使用
    std::shared_ptr<NStepReplayMem> replay_memory;
    int memory_size;

    double action_count;

    double total_action;

    void saveGraphState();

    std::vector<std::shared_ptr<Graph>> graph_history;



    double seed_num;


    void debug();

    double density;

    double initial_polar;

    void nudge(int a);

    double computeFJModelAndPolarization(double& polar);

    double computeFJModelAndPolarizationAndDisagreement(double& polar, double& disagreement);

    double computeBiasAssimilationModelAndPolarization(double& polar);


    double computeLinearStubbornnessModelPolarization(double& polar);

    double GreedyIntRun();

    double RandomRun();

    double BOMPRun();

    double ExtremeExpressedRun();

    double ExtremeExpressedRun2();

    double ExtremeNeighboursRun();

    double PageRankRun();


private:
    // 为了使代码清晰，将复杂的矩阵运算封装为私有辅助函数
    std::vector<std::vector<double>> computeLaplacianMatrixForActiveNodes_(
        const std::vector<int>& active_nodes,
        const std::map<int, int>& old_to_new_id);
    std::vector<std::vector<double>> matrixInverse_(const std::vector<std::vector<double>>& matrix);
    std::vector<double> matrixVectorMultiply_(const std::vector<std::vector<double>>& matrix, const std::vector<double>& vector);


    // 生成 ./solutions/{dataset_tag}/{method_name}/sol.txt
    std::string solutionPath_(const std::string& method_name) const;

    // 读 sol.txt -> solution_out；成功返回 true，否则 false
    bool loadSolution_(const std::string& method_name, std::vector<int>& solution_out) const;

    // 写 solution -> sol.txt；成功返回 true，否则 false
    bool saveSolution_(const std::string& method_name, const std::vector<int>& solution) const;


    double runTrajFromSolution(const std::string& method_name,
                               const std::vector<int>& solution);

    void appendSolutionTime_(const std::string& method_name,
                             const std::string& dataset_tag,
                             int num_nodes,
                             int sol_size,
                             double seconds) const;

    static std::string nowString_();
};

#endif