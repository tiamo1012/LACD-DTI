import datetime
import errno
import numpy as np
import os
import time
import pickle
import random
import torch
import tqdm
from pprint import pprint
from scipy import sparse
from scipy import io as sio
import scipy.spatial.distance as dist
from sklearn.metrics import auc as auc3
from sklearn.metrics.pairwise import cosine_similarity as cos
from sklearn.model_selection import train_test_split, StratifiedKFold
from sklearn.metrics import roc_auc_score, f1_score, precision_recall_curve

device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
if device == "cuda:0":
    torch.set_default_device('cuda')
    torch.cuda.set_device(device)

def set_random_seed(seed=0):
    """Set random seed.
    Parameters
    ----------
    seed : int
        Random seed to use
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)


default_configure = {
    'batch_size': 128  # 20
}


def setup(args, seed):
    args.update(default_configure)
    set_random_seed(seed)
    return args


# 在项目中未使用
def comp_jaccard(M):
    matV = np.mat(M)
    x = dist.pdist(matV, 'jaccard')

    k = np.eye(matV.shape[0])
    count = 0
    for i in range(k.shape[0]):
        for j in range(i + 1, k.shape[1]):
            k[i][j] = x[count]
            k[j][i] = x[count]
            count += 1
    return k


# 在项目中未使用
def get_binary_mask(total_size, indices):
    mask = torch.zeros(total_size)
    mask[indices] = 1
    return mask.byte()


# 已完成numpy->torch
def load_luo(network_path):
    """
    Loading data
    """
    drug_drug = np.loadtxt(network_path + 'mat_drug_drug.txt')
    drug_protein = np.loadtxt(network_path + 'mat_drug_protein.txt')
    protein_protein = np.loadtxt(network_path + 'mat_protein_protein.txt')
    # np->torch
    drug_drug = torch.from_numpy(drug_drug)
    drug_protein = torch.from_numpy(drug_protein)
    protein_protein = torch.from_numpy(protein_protein)
    #

    num_drug = drug_drug.shape[0]
    num_protein = protein_protein.shape[0]
    node_num = [num_drug, num_protein]

    drug_protein = torch.Tensor(drug_protein)
    protein__drug = drug_protein.t()

    dti_o = np.loadtxt(network_path + 'mat_drug_protein.txt')
    # np->torch
    dti_o = torch.from_numpy(dti_o)
    #
    train_positive_index = []
    whole_negative_index = []

    for i in range(np.shape(dti_o)[0]):
        for j in range(np.shape(dti_o)[1]):
            if int(dti_o[i, j]) == 1:
                train_positive_index.append([i, j])

            else:
                whole_negative_index.append([i, j])

    negative_sample_index = np.random.choice(np.arange(len(whole_negative_index)),
                                             size=10 * len(train_positive_index),
                                             replace=False)

    # data_set = np.zeros((len(negative_sample_index) + len(train_positive_index), 3), dtype=int)
    data_set = torch.zeros((len(negative_sample_index) + len(train_positive_index), 3), dtype=torch.long, device=device)
    # np->torch
    negative_sample_index = torch.tensor(negative_sample_index).to(device)
    # data_set = torch.tensor(data_set).to(device)
    #
    count = 0

    for i in train_positive_index:
        data_set[count][0] = i[0]
        data_set[count][1] = i[1]
        data_set[count][2] = 1
        count += 1

    for i in range(len(negative_sample_index)):
        data_set[count][0] = whole_negative_index[negative_sample_index[i]][0]
        data_set[count][1] = whole_negative_index[negative_sample_index[i]][1]
        data_set[count][2] = 0
        count += 1
    f = open(f"dti_index.txt", "w", encoding="utf-8")
    for i in tqdm.tqdm(data_set, desc="Writing dti_index.txt"):
        f.write(f"{i[0]}\t{i[1]}\t{i[2]}\n")

    # dateset = data_set
    # f = open("dtiedge.txt", "w", encoding="utf-8")
    # print("write dtiedge.txt")
    # # for i in range(dateset.shape[0]):
    # for i in tqdm.tqdm(range(dateset.shape[0])):
    #     for j in range(i, dateset.shape[0]):
    #     # for j in tqdm.tqdm(range(i, dateset.shape[0])):
    #         if (dateset[i][0].item() == dateset[j][0].item() or dateset[i][1].item() == dateset[j][1].item()):
    #             # if (dateset[i][0] == dateset[j][0] or dateset[i][1] == dateset[j][1]):
    #             f.write(f"{i}\t{j}\n")
    # f.close()
    dateset = data_set
    with open("dtiedge.txt", "w", encoding="utf-8") as f:
        from collections import defaultdict
        col0_index = defaultdict(list)
        col1_index = defaultdict(list)

        # 严格按原始顺序预构建索引（网页3）
        for idx in range(dateset.shape[0]):
            col0_index[dateset[idx][0].item()].append(idx)
            col1_index[dateset[idx][1].item()].append(idx)

        # 精确模拟原代码的双重循环逻辑（网页4）
        for i in tqdm.tqdm(range(dateset.shape[0]), desc="Writing dtiedge.txt"):
            # 动态生成当前i的候选j范围（网页4）
            candidates = set()
            # 第一列匹配（网页4）
            candidates.update(j for j in col0_index.get(dateset[i][0].item(), []) if j >= i)
            # 第二列匹配（网页4）
            candidates.update(j for j in col1_index.get(dateset[i][1].item(), []) if j >= i)

            # 按原代码的j递增顺序写入（网页3）
            for j in sorted(candidates):
                f.write(f"{i}\t{j}\n")

    # list->torch
    node_num = torch.tensor(node_num, device=device).to(device)
    # np->torch
    drug_protein = torch.tensor(drug_protein, device=device).to(device)
    #
    protein__drug = protein__drug.to(device)
    dateset = dateset.to(device)
    return node_num, drug_protein, protein__drug, dateset


def load_Yamanishi(network_path):
    drug_protein = np.loadtxt(network_path + 'd_p_i.txt')

    dti_o = np.loadtxt(network_path + 'd_p_i.txt')
    # np->torch
    drug_protein = torch.from_numpy(drug_protein)
    dti_o = torch.from_numpy(dti_o)
    #
    num_drug = drug_protein.shape[0]
    num_protein = drug_protein.shape[1]
    whole_positive_index = []
    whole_negative_index = []

    # for i in range(np.shape(dti_o)[0]):
    #     for j in range(np.shape(dti_o)[1]):
    #         if int(dti_o[i][j].item()) == 1:
    #             whole_positive_index.append([i, j])
    #         elif int(dti_o[i][j].item()) == 0:
    #             whole_negative_index.append([i, j])

    ## 优化上面的双重循环
    # 使用 torch.where 直接获取满足条件的索引（向量化操作）
    positive_indices = torch.where(dti_o == 1)
    negative_indices = torch.where(dti_o == 0)
    # 将索引堆叠为 [N, 2] 的形状（替代循环中的 append）
    whole_positive_index = torch.stack(positive_indices, dim=1).tolist()
    whole_negative_index = torch.stack(negative_indices, dim=1).tolist()
    ##

    positive_shuffle_index = np.random.choice(np.arange(len(whole_positive_index)),
                                              size=1 * len(whole_positive_index), replace=False)
    whole_positive_index = np.array(whole_positive_index)
    # np->torch
    positive_shuffle_index = torch.from_numpy(positive_shuffle_index)
    # list->torch
    whole_positive_index = torch.tensor(whole_positive_index, dtype=torch.int)
    whole_negative_index = torch.tensor(whole_negative_index, dtype=torch.int)
    #

    whole_positive_index = whole_positive_index[positive_shuffle_index]

    negative_sample_index = np.random.choice(np.arange(len(whole_negative_index)),
                                             size=1 * len(whole_positive_index), replace=False)

    data_set = np.zeros((len(negative_sample_index) + len(whole_positive_index), 3), dtype=int)
    # np->torch
    negative_sample_index = torch.from_numpy(negative_sample_index)
    data_set = torch.from_numpy(data_set)
    #
    count = 0
    for ind, i in enumerate(whole_positive_index):
        data_set[count, 0] = i[0]
        data_set[count, 1] = i[1]
        data_set[count, 2] = 1
        count += 1

    for ind, i in enumerate(negative_sample_index):
        data_set[count, 0] = whole_negative_index[i, 0]
        data_set[count, 1] = whole_negative_index[i, 1]
        data_set[count, 2] = 0
        count += 1

    # f = open(f"dti_index.txt", "w", encoding="utf-8")
    # print("Write dtiedge.txt...")
    # for i in tqdm.tqdm(data_set):
    #     f.write(f"{i[0]}\t{i[1]}\t{i[2]}\n")
    # f.close()
    # 优化上面的文档写入
    with open("dti_index.txt", "w", encoding="utf-8") as f:
        lines = [
            f"{row[0]}\t{row[1]}\t{row[2]}\n"
            for row in tqdm.tqdm(data_set, desc="Writing dti_index.txt")
        ]
        f.writelines(lines)

    dateset = data_set

    # f = open("dtiedge.txt", "w", encoding="utf-8")
    # print("Write dtiedge.txt...")
    # for i in tqdm.tqdm(range(dateset.shape[0])):
    #     for j in range(i, dateset.shape[0]):
    #         if dateset[i, 0].item() == dateset[j, 0].item() or dateset[i, 1].item() == dateset[j, 1].item():
    #             f.write(f"{i}\t{j}\n")
    # f.close()
    # 优化上面的文档写入
    node0, node1 = dateset[:, 0], dateset[:, 1]
    with open("dtiedge.txt", "w", encoding="utf-8") as f:
        # 预计算所有可能的匹配对（利用广播机制）
        for i in tqdm.tqdm(range(len(dateset)), desc="Writing dtiedge.txt"):
            # 向量化比较：一次性找到所有 j >=i 满足条件的索引
            mask = (node0[i] == node0[i:]) | (node1[i] == node1[i:])
            matched_js = torch.where(mask)[0] + i  # 补偿 i: 的偏移
            # 批量写入匹配对
            for j in matched_js:
                f.write(f"{i}\t{j.item()}\n")


    node_num = [num_drug, num_protein]

    drug_protein = torch.Tensor(drug_protein)
    protein_drug = drug_protein.t()

    return node_num, drug_protein, protein_drug, dateset


def load_graph(feature_edges, n):
    fedges = np.array(list(feature_edges), dtype=np.int32).reshape(feature_edges.shape)
    fadj = sparse.coo_matrix((np.ones(fedges.shape[0]), (fedges[:, 0], fedges[:, 1])), shape=(n, n),
                             dtype=np.float32)
    fadj = fadj + fadj.T.multiply(fadj.T > fadj) - fadj.multiply(fadj.T > fadj)
    nfadj = fadj + sparse.eye(fadj.shape[0])
    nfadj = sparse_mx_to_torch_sparse_tensor(nfadj)

    return nfadj


def load_zheng(network_path):
    drug_protein = np.loadtxt(network_path + 'mat_drug_target_1.txt')
    num_drug = drug_protein.shape[0]
    num_protein = drug_protein.shape[1]

    dti_o = np.loadtxt(network_path + 'mat_drug_target_train.txt')
    dti_test = np.loadtxt(network_path + 'mat_drug_target_test.txt')
    train_positive_index = []
    test_positive_index = []
    whole_negative_index = []

    for i in range(np.shape(dti_o)[0]):
        for j in range(np.shape(dti_o)[1]):
            if int(dti_o[i][j]) == 1:
                train_positive_index.append([i, j])

            elif int(dti_test[i][j]) == 1:
                test_positive_index.append([i, j])
            else:
                whole_negative_index.append([i, j])

    negative_sample_index = np.random.choice(np.arange(len(whole_negative_index)),
                                             size=len(test_positive_index) + len(train_positive_index),
                                             replace=False)
    data_set = np.zeros((len(negative_sample_index) + len(test_positive_index) + len(train_positive_index), 3),
                        dtype=int)
    count = 0
    train_index = []
    test_index = []
    for i in train_positive_index:
        data_set[count][0] = i[0]
        data_set[count][1] = i[1]
        data_set[count][2] = 1
        train_index.append(count)
        count += 1
    for i in test_positive_index:
        data_set[count][0] = i[0]
        data_set[count][1] = i[1]
        data_set[count][2] = 1
        test_index.append(count)
        count += 1

    for i in range(len(negative_sample_index)):
        data_set[count][0] = whole_negative_index[negative_sample_index[i]][0]
        data_set[count][1] = whole_negative_index[negative_sample_index[i]][1]
        data_set[count][2] = 0
        if i < 4000:
            train_index.append(count)
        else:
            test_index.append(count)
        count += 1
    f = open(f"dti_index.txt", "w", encoding="utf-8")
    for i in data_set:
        f.write(f"{i[0]}\t{i[1]}\t{i[2]}\n")

    dateset = data_set
    f = open("dtiedge.txt", "w", encoding="utf-8")
    for i in range(dateset.shape[0]):
        for j in range(i, dateset.shape[0]):
            if dateset[i][0] == dateset[j][0] or dateset[i][1] == dateset[j][1]:
                f.write(f"{i}\t{j}\n")

    f.close()
    node_num = [num_drug, num_protein]

    drug_protein = torch.Tensor(drug_protein)  # 药物靶标的关联矩阵，训练数据9/10
    protein_drug = drug_protein.t()

    return node_num, drug_protein, protein_drug, dateset


def normalize(mx):
    """Row-normalize sparse matrix"""
    rowsum = np.array(mx.sum(1))
    r_inv = np.power(rowsum, -1).flatten()
    r_inv[np.isinf(r_inv)] = 0.
    r_mat_inv = sparse.diags(r_inv)
    mx = r_mat_inv.dot(mx)
    return mx


def sparse_mx_to_torch_sparse_tensor(sparse_mx):
    """Convert a scipy sparse matrix to a torch sparse tensor."""
    sparse_mx = sparse_mx.tocoo().astype(np.float32)
    indices = torch.from_numpy(np.vstack((sparse_mx.row, sparse_mx.col)).astype(np.int64))
    values = torch.from_numpy(sparse_mx.data)
    shape = torch.Size(sparse_mx.shape)
    return torch.sparse.FloatTensor(indices, values, shape)


def construct_fgraph(features, topk):
    # Cosine similarity
    dist = cos(features)
    inds = []
    for i in range(dist.shape[0]):
        ind = np.argpartition(dist[i, :], -(topk + 1))[-(topk + 1):]
        inds.append(ind)
    edge = []
    for i, v in enumerate(inds):
        for vv in v:
            if vv == i:
                pass
            else:
                edge.append([i, vv])
    return edge


def generate_knn(data):
    topk = 3

    edge = construct_fgraph(data, topk)
    res = []

    for line in edge:
        start, end = line[0], line[1]
        if int(start) < int(end):
            res.append([start, end])
    return res


def constructure_knngraph(dateset, h1, h2, aug=False):
    feature = torch.cat((h1[dateset[:, :1]], h2[dateset[:, 1:2]]), dim=2)

    feature = feature.squeeze(1)
    fedge = np.array(generate_knn(feature.cpu().detach().numpy()))
    fedge = load_graph(np.array(fedge), dateset.shape[0])

    edg = torch.Tensor.to_dense(fedge)
    # edge = edg.numpy()

    return fedge, feature


def get_set(data, split=5):
    """
    :param data: dataset and label
    :return:
    testset index and trainset index
    """
    set1 = []
    set2 = []
    skf = StratifiedKFold(n_splits=split, shuffle=True)
    for train_index, test_index in skf.split(data[:, :2], data[:, 2:3]):
        set1.append(train_index)
        set2.append(test_index)
    return set1[0].reshape(-1), set2[0].reshape(-1)


def get_cross(data, split=5):
    features = data[:, :2].cpu().detach().numpy()  # 显式移动到CPU
    labels = data[:, 2].cpu().detach().numpy().ravel()  # 使用ravel替代flatten

    # 使用预分配内存+生成器表达式
    skf = StratifiedKFold(n_splits=split, shuffle=True)
    splits = skf.split(features, labels)
    set1, set2 = map(list, zip(*splits))  # 单次遍历完成数据分配

    return set1, set2

    # data_np = data.detach()
    # features = data_np[:, :2]
    # labels = data_np[:, 2].flatten()
    #
    # set1, set2 = [], []
    # skf = StratifiedKFold(n_splits=split, shuffle=True)
    #
    # for train_idx, test_idx in skf.split(features, labels):
    #     set1.append(train_idx)
    #     set2.append(test_idx)
    #
    # return set1, set2

    # 下面是原代码
    # """
    # :param data: dataset and label
    # :return:
    # testset index and trainset index
    # """
    # data = data.detach().cpu().numpy()
    # set1 = []
    # set2 = []
    # skf = StratifiedKFold(n_splits=split, shuffle=True)
    # for train_index, test_index in skf.split(data[:, :2], data[:, 2:3]):
    #     set1.append(train_index)
    #     set2.append(test_index)
    # return set1, set2


def get_roc(out, label):
    scores = out[:, 1]
    labels = label.float()

    # 排序与统计
    sorted_scores, indices = torch.sort(scores, descending=True)
    sorted_labels = labels[indices]
    pos_num = torch.sum(sorted_labels == 1)
    neg_num = torch.sum(sorted_labels == 0)

    if pos_num == 0 or neg_num == 0:
        return torch.tensor(float('nan'), device=out.device)

    cum_pos = torch.cumsum(sorted_labels, dim=0).flatten()  # 添加.flatten()
    cum_neg = torch.cumsum(1 - sorted_labels, dim=0).flatten()

    # 计算TPR/FPR
    tpr = cum_pos / pos_num
    fpr = cum_neg / neg_num

    fpr = torch.cat([
        torch.tensor([0.0], device=fpr.device).view(-1),  # 强制为1D
        fpr,
        torch.tensor([1.0], device=fpr.device).view(-1)
    ])

    tpr = torch.cat([
        torch.tensor([0.0], device=tpr.device).view(-1),
        tpr,
        torch.tensor([1.0], device=tpr.device).view(-1)
    ])

    return torch.trapz(tpr, fpr)


    # 原代码仅有下面一行
    # return np.nan_to_num(roc_auc_score(label.cpu(), out[:, 1:].cpu().detach().numpy()))


def get_pr(out, label):
    # 确保输入为二维张量 [batch_size, 2]
    scores = out[:, 1]  # 形状 [N]
    labels = label.float()

    # 按预测值降序排列（网页3）
    sorted_scores, indices = torch.sort(scores, descending=True)
    sorted_labels = labels[indices]  # 形状 [N]

    # 统计正样本总数
    pos_num = torch.sum(sorted_labels == 1)
    if pos_num == 0:  # 处理全负样本
        return torch.tensor(float('nan'), device=out.device)

    # 维度修复关键点（网页4）
    cum_tp = torch.cumsum(sorted_labels, dim=0).flatten()  # 强制转1D [N]
    cum_fp = torch.cumsum(1 - sorted_labels, dim=0).flatten()

    # 计算精确率与召回率（网页3）
    precision = cum_tp / (cum_tp + cum_fp + 1e-8)  # 形状 [N]
    recall = cum_tp / pos_num

    # 维度对齐（网页7）
    start_point = torch.ones(1, device=precision.device).view(-1)  # 转1D
    precision = torch.cat([start_point, precision])  # 形状 [N+1]

    start_recall = torch.zeros(1, device=recall.device).view(-1)
    recall = torch.cat([start_recall, recall])

    # 积分计算（网页3）
    return torch.trapz(precision, recall)

    # 原代码为下面的两行
    # precision, recall, thresholds = precision_recall_curve(label.cpu(), out[:, 1:].cpu().detach().numpy())
    # return auc3(recall, precision)


def get_f1score(out, label):
    # 确保输入维度一致（关键修复点）[3,4](@ref)
    preds = out.argmax(dim=1)  # 直接取预测类别 [N]
    labels = label.flatten()  # 防止输入为二维张量

    # 统计混淆矩阵元素（完全GPU计算）[3,8](@ref)
    tp = ((preds == 1) & (labels == 1)).sum().float()
    fp = ((preds == 1) & (labels == 0)).sum().float()
    fn = ((preds == 0) & (labels == 1)).sum().float()

    # 计算精确率和召回率（加入epsilon防除零）[7](@ref)
    precision = tp / (tp + fp + 1e-12)
    recall = tp / (tp + fn + 1e-12)

    # 计算F1分数（调和平均）[6,8](@ref)
    f1 = 2 * (precision * recall) / (precision + recall + 1e-12)

    # 处理全正确/全错误的情况
    return torch.nan_to_num(f1, nan=0.0, posinf=0.0, neginf=0.0)

    # 原代码为下面一行
    # return f1_score(label.cpu(), out.argmax(dim=1).cpu().detach().numpy())


def get_L2reg(parameters):
    reg = 0
    for param in parameters:
        reg += 0.5 * (param ** 2).sum()
    return reg


# 主函数调用“加载数据函数”的中转站
def load_dataset(dateName):
    if dateName == "Luo":
        return load_luo("../data/Luo/")
    elif dateName == "Zheng":
        return load_zheng("../data/Zheng/")
    else:
        return load_Yamanishi(f"../data/Yamanishi/{dateName}/")
