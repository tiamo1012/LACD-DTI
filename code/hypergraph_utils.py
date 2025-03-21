import numpy as np
import torch

device = "cuda:0" if torch.cuda.is_available() else "cpu"
if device == "cuda:0":
    torch.set_default_device('cuda')
    torch.cuda.set_device(device)


def Eu_dis(x):
    x = torch.tensor(x, device=device)
    dis_mat = torch.cdist(x, x, p=2)
    return dis_mat.cpu().numpy()


def feature_concat(normal_col=False, *F_list):
    """
    Concatenate multiple modality feature. If the dimension of a feature matrix is more than two,
    the function will reduce it into two dimension(using the last dimension as the feature dimension,
    the other dimension will be fused as the object dimension)
    :param F_list: Feature matrix list
    :param normal_col: normalize each column of the feature
    :return: Fused feature matrix
    """
    features = None
    for f in F_list:
        if f is not None and f != []:
            # deal with the dimension that more than two
            if len(f.shape) > 2:
                f = f.reshape(-1, f.shape[-1])
            # normal each column
            if normal_col:
                f_max = np.max(np.abs(f), axis=0)
                f = f / f_max
            # facing the first feature matrix appended to fused feature matrix
            if features is None:
                features = f
            else:
                features = np.hstack((features, f))
    if normal_col:
        features_max = np.max(np.abs(features), axis=0)
        features = features / features_max
    return features


def hyperedge_concat(*H_list):
    """
    Concatenate hyperedge group in H_list
    :param H_list: Hyperedge groups which contain two or more hypergraph incidence matrix
    :return: Fused hypergraph incidence matrix
    """
    H = None
    for h in H_list:
        if h is not None and h != []:
            # for the first H appended to fused hypergraph incidence matrix
            if H is None:
                H = h
            else:
                if type(h) != list:
                    H = np.hstack((H, h))
                else:
                    tmp = []
                    for a, b in zip(H, h):
                        tmp.append(np.hstack((a, b)))
                    H = tmp
    return H


def generate_G_from_H(H, W=None, variable_weight=False):
    """
    :param H: 超图关联矩阵 [n_vertex, n_hyperedge]
    :param W: 超边权重张量 [n_hyperedge] (新增参数)
    :param variable_weight: 是否保留分块计算能力
    """
    if type(H) != list:
        return _generate_G_from_H(H, W, variable_weight)
    else:
        G = []
        for sub_H, sub_W in zip(H, W):  # 支持多组权重
            G.append(_generate_G_from_H(sub_H, sub_W, variable_weight))
        return G

def _generate_G_from_H(H, W=None, variable_weight=False):

    # 维度检查
    if W is not None:
        assert H.shape[1] == W.shape[0], \
            f"Hyperedge dimension mismatch: H has {H.shape[1]} edges, W has {len(W)} weights"

    H = H.float()
    n_edge = H.shape[1]

    # 新增权重处理逻辑
    if W is None:  # 默认等权
        W = torch.ones(n_edge, device=H.device)
    elif isinstance(W, (int, float)):  # 标量扩展
        W = torch.full((n_edge,), W, device=H.device)
    W = W.to(H.device).float()

    # 节点度计算（加权版本）
    DV = torch.sum(H * W.unsqueeze(0), dim=1)  # 加权度计算
    DE = torch.sum(H, dim=0)  # 超边度保持原始

    # 安全除法（保持原始逻辑）
    invDE = torch.diag(torch.where(DE == 0, torch.zeros_like(DE), DE  ** -1))
    DV2 = torch.diag(torch.where(DV == 0, torch.zeros_like(DV), DV  ** -0.5))

    # 加权拉普拉斯计算
    W_mat = torch.diag(W)
    HT = H.t().float()

    if variable_weight:
        DV2_H = DV2 @ H
        invDE_HT_DV2 = invDE @ HT @ DV2
        return DV2_H, W_mat, invDE_HT_DV2
    else:
        G = DV2 @ H @ W_mat @ invDE @ HT @ DV2  # 核心公式加入权重
    return G

def construct_H_with_KNN_from_distance(dis_mat, k_neig, is_probH=True, m_prob=1):
    """
    construct hypregraph incidence matrix from hypergraph node distance matrix
    :param dis_mat: node distance matrix
    :param k_neig: K nearest neighbor
    :param is_probH: prob Vertex-Edge matrix or binary
    :param m_prob: prob
    :return: N_object X N_hyperedge
    """
    n_obj = dis_mat.shape[0]
    # construct hyperedge from the central feature space of each node
    n_edge = n_obj
    H = np.zeros((n_obj, n_edge))
    for center_idx in range(n_obj):
        dis_mat[center_idx, center_idx] = 0
        dis_vec = dis_mat[center_idx]
        nearest_idx = np.array(np.argsort(dis_vec)).squeeze()
        avg_dis = np.average(dis_vec)
        if not np.any(nearest_idx[:k_neig] == center_idx):
            nearest_idx[k_neig - 1] = center_idx

        for node_idx in nearest_idx[:k_neig]:
            if is_probH:
                H[node_idx, center_idx] = np.exp(-dis_vec[0, node_idx] ** 2 / (m_prob * avg_dis) ** 2)
            else:
                H[node_idx, center_idx] = 1.0
    return H


def construct_H_with_KNN(X, K_neigs=[10], split_diff_scale=False, is_probH=True, m_prob=1):
    """
    init multi-scale hypergraph Vertex-Edge matrix from original node feature matrix
    :param X: N_object x feature_number
    :param K_neigs: the number of neighbor expansion
    :param split_diff_scale: whether split hyperedge group at different neighbor scale
    :param is_probH: prob Vertex-Edge matrix or binary
    :param m_prob: prob
    :return: N_object x N_hyperedge
    """
    if len(X.shape) != 2:
        X = X.reshape(-1, X.shape[-1])

    if type(K_neigs) == int:
        K_neigs = [K_neigs]

    dis_mat = Eu_dis(X)
    H = []
    for k_neig in K_neigs:
        H_tmp = construct_H_with_KNN_from_distance(dis_mat, k_neig, is_probH, m_prob)
        if not split_diff_scale:
            H = hyperedge_concat(H, H_tmp)
        else:
            H.append(H_tmp)
    return H