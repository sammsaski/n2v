# Graph neural networks

The chapters before this one treat a network that maps a vector or an image to a vector. A graph neural network maps the features of the nodes of a graph, and each layer combines the features of a node with those of its neighbors. This chapter defines the graph layers that n2v supports, the graph star that represents a set of node feature matrices, and the rule of each layer. The method is the one of Tumlin et al. (2026), who introduced the graph star and its reachability analysis in NNV.

## A network on a graph

A graph has $N$ nodes and $M$ edges. A graph neural network works on three arrays:

- the node feature matrix $X \in \mathbb{R}^{N \times F}$, whose row $v$ holds the $F$ features of node $v$,
- the adjacency matrix $A \in \{0, 1\}^{N \times N}$, with $A_{uv} = 1$ where an edge connects $u$ and $v$,
- for some layer types the edge feature matrix $E \in \mathbb{R}^{M \times F_e}$, whose rows hold the features of the edges.

A layer computes new features for every node from the features of the node and of its neighbors. After $K$ layers the network returns a matrix $Y \in \mathbb{R}^{N \times F_{\text{out}}}$ with one row of outputs per node. A network that classifies the whole graph adds a pooling over the nodes, which reduces $Y$ to one vector.

In the specifications of this chapter the graph is fixed. The node features vary over a set, and for one layer type the edge features can vary as well. The question is the one of [The problem](the-problem.md), whether any feature matrix of the set leads to an unsafe output.

## The graph layers

**The graph convolution** of Kipf and Welling (2017), the GCN layer, sums the features of a node and its neighbors with weights that depend on their degrees, and applies a weight matrix,

$$H' = \hat{A}\, H\, W + b, \qquad \hat{A} = \tilde{D}^{-1/2} (A + I)\, \tilde{D}^{-1/2},$$

where $H$ is the node feature matrix that enters the layer, $A + I$ adds a self-loop to every node, $\tilde{D}$ is the diagonal matrix of the degrees of $A + I$, and the bias $b$ is added to every row. The normalized adjacency $\hat{A}$ depends only on the graph.

**The GraphSAGE convolution** (Hamilton et al., 2017) keeps the features of the node apart from those of its neighbors, with a weight matrix for each,

$$H' = H\, W_{\text{self}} + (A_{\text{agg}}\, H)\, W_{\text{neigh}} + b,$$

where $A_{\text{agg}}$ is the adjacency matrix for a sum over the neighbors, and the adjacency matrix with every row divided by its degree for a mean.

**The GINE layer** (Hu et al., 2020) brings in the edge features. For every node $v$ it sums a message over the edges that end in $v$ and passes the sum through two linear maps with a ReLU between them,

$$z_v = \sum_{(u, v)} \big( h_u + e_{uv} W_e + b_e \big), \qquad h'_v = \operatorname{ReLU}(z_v W_1 + b_1)\, W_2 + b_2 ,$$

where $h_u$ is the row of $H$ for node $u$, $e_{uv}$ is the feature row of the edge from $u$ to $v$, and $W_e$ maps the edge features to the size of the node features. The edge list holds a self-loop for every node, so the features of $v$ itself enter the sum. The `GINEConv` layer of PyTorch Geometric is a variant with a ReLU on every message and the features of the node itself added with the factor $1 + \epsilon$,

$$z_v = (1 + \epsilon)\, h_v + \sum_{(u, v)} \operatorname{ReLU}\big( h_u + e_{uv} W_e + b_e \big).$$

In a network of GCN or GraphSAGE layers, a ReLU between two layers acts on every entry of $H'$.

**Pooling over the nodes** returns the sum or the mean of the rows of the node feature matrix, one vector of $F$ entries for the whole graph.

## The graph star

A star, as defined in [Set representations](set-representations.md), is a set of vectors. The graph star is the same set for matrices. Its center $C$ and its generators $V_1, \dots, V_m$ are matrices of the shape $N \times F$ of the node features,

$$\Theta = \{\, C + \alpha_1 V_1 + \dots + \alpha_m V_m \;:\; P \alpha \le q,\;\; l_\alpha \le \alpha \le u_\alpha \,\},$$

with predicate variables $\alpha \in \mathbb{R}^m$ under the linear constraints of a star. Every point of the set is a node feature matrix. Read row after row, a graph star is a star with $N F$ entries, so its bounds are those of a star, by two linear programs per entry or by the cheaper estimate from the box on the variables.

[`n2v.GraphStar.from_bounds`](#n2v.GraphStar.from_bounds) writes a box of node feature matrices as a graph star. As for a star, an entry whose two bounds differ gets one predicate variable, and an entry with equal bounds gets none. A specification that perturbs two of four features on 24 nodes therefore gives 48 variables.

Keeping the matrix shape is what makes the graph layers simple to map. A layer multiplies the node feature matrix from two sides, and each product is a linear map that acts on the center and on every generator while the constraints stay as they are:

- The map $X \mapsto X W + b$ changes the features of every node in the same way. The image has the center $C W + b$ and the generators $V_i W$ (`GraphStar.affine_map_right`).
- The map $X \mapsto A X$ mixes the rows, each new row being a weighted sum of the rows of the neighbors. The image has the center $A C$ and the generators $A V_i$ (`GraphStar.affine_map_left`).

Both maps are exact.

## The rules of the graph layers

A rule is a function of the library that maps a set through one layer, as in [Reachability, layer by layer](reachability.md). The rules of the graph layers take graph stars.

**GCN.** The layer is the product with $\hat{A}$ from the left followed by the product with $W$ from the right. Both are exact maps of a graph star, so the rule `gcn_star_exact` is exact.

**GraphSAGE.** The two terms of the layer are linear maps of the same matrix $H$. Their sum is the graph star with the center $C W_{\text{self}} + A_{\text{agg}} C W_{\text{neigh}} + b$ and the generators $V_i W_{\text{self}} + A_{\text{agg}} V_i W_{\text{neigh}}$ over the same predicate variables. Adding the terms generator by generator keeps the fact that both come from the same $H$. The rule `sage_star_exact` is exact.

**ReLU between the layers.** A ReLU acts on every entry of the node feature matrix on its own, so a graph star is treated like the star of its entries. The exact rule `relu_star_exact` splits a set at every unstable neuron, a neuron whose input can be negative and positive over the set. The approximate rule `relu_star_approx` replaces each unstable neuron by its triangle relaxation with one new predicate variable. Both are the rules of [Reachability, layer by layer](reachability.md), and the result comes back as a graph star on the same graph.

**GINE.** The sum of the messages is linear, and it is mapped exactly. With the matrix $S \in \{0, 1\}^{M \times N}$ that picks the source node of every edge and the matrix $R \in \{0, 1\}^{M \times N}$ that picks its target node, the sums of all nodes are $Z = R^\top (S H + E W_e + b_e)$. The ReLU between the two linear maps is mapped with the approximate rule of ReLU, and so is the ReLU on every message of the PyTorch Geometric variant. The rule `gine_star_approx` therefore returns a set that holds the image, and a network of GINE layers runs with the approximate method.

The rule takes the edge features as a constant matrix or as a second graph star with predicate variables $\beta$ of its own. In the second case $S H$ and $E W_e$ vary independently, and their sum is the set of all sums of a point of each. This Minkowski sum is again a graph star, over the variables $\alpha$ and $\beta$ together, with the constraints of both sets.

**Pooling.** The sum and the mean over the nodes are linear, so `global_add_pool_star_exact` and `global_mean_pool_star_exact` are exact. The result is a graph star of one row over the same predicate variables.

A network of GCN or GraphSAGE layers has an exact method, which computes the image of the input set as a union of graph stars. The number of sets can double at every unstable neuron, and a network with $K$ layers of $d$ features on $N$ nodes has $K N d$ ReLU neurons. The approximate method keeps one set. [`GraphNeuralNetwork.reach`](#n2v.nn.GraphNeuralNetwork.reach) runs either method and writes the record of the run, with one row per layer and per ReLU.

## The reach set of one node

A graph layer moves information along one edge. After $K$ layers, the output of node $v$ depends only on the nodes within $K$ hops of $v$, its $K$-hop neighborhood $\mathcal{V}_v^K$. With the graph, the node features and the edge features restricted to this neighborhood,

$$f(X, A, E)_v = f\big(X_v^K, A_v^K, E_v^K\big)_v .$$

The reach set of node $v$ can therefore be computed on the subgraph of its neighborhood, with fewer nodes, fewer ReLU neurons and fewer predicate variables (Ladner et al., 2025, and Tumlin et al., 2026). For a GCN the rows of $\hat{A}$ are taken from the whole graph, so that the degrees of the nodes at the border of the neighborhood stay those of the whole graph. [`GraphNeuralNetwork.reach_subgraph`](#n2v.nn.GraphNeuralNetwork.reach_subgraph) computes the reach set of each target node in this way.

## Specifications and verdicts

A specification on a graph network is an input set of node feature matrices together with a property of the outputs.

The input set is a box, given by a lower and an upper node feature matrix. An $L_\infty$ perturbation of radius $\epsilon$ around a matrix $X$ sets the bounds of the perturbed features to $X \pm \epsilon$ and leaves the bounds of the other features equal.

The property is a box on the outputs of selected nodes. In the power-flow study of Tumlin et al. (2026), the voltage magnitude that the network predicts for a bus must stay within the limits $[V_{\min}, V_{\max}]$ of the grid. The unsafe region is the complement of the box, the outputs in which at least one bounded entry is below its lower or above its upper bound. Each such condition is a half-space, as in [Specifications](specifications.md).

[`GraphNeuralNetwork.verify`](#n2v.nn.GraphNeuralNetwork.verify) answers with the three verdicts of [From sets to a verdict](from-sets-to-a-verdict.md). It computes the reach set of the box and intersects it with every half-space of the unsafe region by a linear program. If every intersection is empty, the verdict is `UNSAT`. Otherwise it searches the box for a node feature matrix with an unsafe output and runs the network on each candidate. A candidate that the network confirms is a counterexample, and the verdict is `SAT`. When neither succeeds, the verdict is `UNKNOWN`. The chapter [What a result means](what-a-result-means.md) states what each verdict promises.

A property of a graph-level output, such as the robustness of a classification after a pooling layer, is written as half-spaces over the pooled output and checked on the reach set in the same way.

## Where to go next

- The extended tutorial [A graph neural network](../getting-started/extended-tutorials/graph-neural-network.md) runs these steps on a power-flow model, with the output.
- [Set representations](set-representations.md) defines the star, and [Reachability, layer by layer](reachability.md) the rules of ReLU.
- [Layer support](../reference/layer-support.md) lists the rule of every graph layer.
- [Glossary](../reference/glossary.md#graph-star): graph star and the other terms of this chapter.

## References

- Tumlin, A.M., Wooding, B., Shao, Z., Manzanas Lopez, D., Derr, T., Johnson, T.T. "Reachability-Based Formal Verification of Graph Neural Networks with Node and Edge Features." *SAIV 2026*. [arXiv:2609.30079](https://arxiv.org/abs/2609.30079).
- Kipf, T.N., Welling, M. "Semi-Supervised Classification with Graph Convolutional Networks." *ICLR 2017*. [arXiv:1609.02907](https://arxiv.org/abs/1609.02907).
- Hamilton, W.L., Ying, R., Leskovec, J. "Inductive Representation Learning on Large Graphs." *NeurIPS 2017*. [arXiv:1706.02216](https://arxiv.org/abs/1706.02216).
- Hu, W., Liu, B., Gomes, J., Zitnik, M., Liang, P., Pande, V., Leskovec, J. "Strategies for Pre-training Graph Neural Networks." *ICLR 2020*. [arXiv:1905.12265](https://arxiv.org/abs/1905.12265).
- Ladner, T., Eichelbeck, M., Althoff, M. "Formal Verification of Graph Convolutional Networks with Uncertain Node Features and Uncertain Graph Structure." *Transactions on Machine Learning Research*, 2025.
- Tran, H.D., et al. "Star-based reachability analysis of deep neural networks." *FM 2019*.
