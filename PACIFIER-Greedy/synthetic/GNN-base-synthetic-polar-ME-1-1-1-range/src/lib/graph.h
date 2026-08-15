#ifndef GRAPH_H
#define GRAPH_H

#include <map>
#include <vector>
#include <memory>
#include <algorithm>
#include <set>


class Graph
{
public:
    Graph();
    Graph(const Graph& other);  // 🔥 添加拷贝构造函数声明
    Graph(const int _num_nodes, const int _num_edges, const int* edges_from, const int* edges_to,const double* _nodes_weight, const double* _nodes_weight2, const double* _nodes_weight3, double _density = 2.0, double _density2 = 2.0);
    int num_nodes;
    int num_edges;
    std::vector< std::vector< int > > adj_list;
    std::vector< std::pair<int, int> > edge_list;
    std::vector<double> nodes_weight;
    std::vector<double> nodes_weight2;
    std::vector<double> nodes_weight3;
    double total_nodes_weight;

    double density;
    double density2;

    double getTwoRankNeighborsRatio(std::vector<int> covered);

};

class GSet
{
public:
    GSet();
    void InsertGraph(int gid, std::shared_ptr<Graph> graph);
    std::shared_ptr<Graph> Sample();
    std::shared_ptr<Graph> Get(int gid);
    void Clear();
    std::map<int, std::shared_ptr<Graph> > graph_pool;
};

extern GSet GSetTrain;
extern GSet GSetTest;

#endif