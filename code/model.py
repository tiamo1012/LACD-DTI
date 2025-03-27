# -*- coding: utf-8 -*-

from GCN import *
from loaddata_utils import *
import torch.nn as nn
import torch.nn.functional as F

device = "cuda:0" if torch.cuda.is_available() else "cpu"
if device == "cuda:0":
    torch.set_default_device('cuda')
    torch.cuda.set_device(device)


class GCN(nn.Module):
    def __init__(self, nfeat, dropout):
        super(GCN, self).__init__()
        self.gc1 = GraphConvolution(nfeat, 128)
        self.gc2 = GraphConvolution(128, 128)
        self.gc3 = GraphConvolution(128, 128)
        self.dropout = dropout

    def forward(self, x, adj):
        x = x.to(device)
        adj = adj.to(device)
        x11 = F.relu(self.gc1(x, adj), inplace=True)  # 试下tanh
        x1 = F.dropout(x11, self.dropout)
        x22 = self.gc2(x1, adj)
        x2 = F.dropout(x22, self.dropout)
        x3 = self.gc3(x2, adj)

        return x11, x22, x3


class DPP_GCN(nn.Module):
    def __init__(self, nfeat, dropout, alpha=0.8):
        super(DPP_GCN, self).__init__()
        self.gcn1 = GCN(nfeat, dropout)
        self.gcn2 = GCN(nfeat, dropout)
        self.tau = 0.5
        self.alpha = alpha
        # 新增对比学习投影头
        self.proj_head = nn.Sequential(
            nn.Linear(128, 128),
            nn.ReLU(),
            nn.Linear(128, 64))

    def forward(self, x1, adj1, x2, adj2):
        z1, z2, z3 = self.gcn1(x1, adj1)
        z4, z5, z6 = self.gcn2(x2, adj2)

        # 对比学习计算
        contrastive_loss = 0
        if self.training:
            # 使用最后一层特征进行对比
            h1 = self.proj_head(z3)
            h2 = self.proj_head(z6)

            # 计算NT-Xent损失
            contrastive_loss = self.contrastive_loss(h1, h2)
        return z1, z2, z3, z4, z5, z6, contrastive_loss

    def contrastive_loss(self, h1, h2):
        # 归一化特征
        h1 = F.normalize(h1, dim=1)
        h2 = F.normalize(h2, dim=1)

        # 计算相似度矩阵
        sim_matrix = torch.exp(torch.mm(h1, h2.t()) / self.tau)

        # 正样本对在矩阵对角线
        pos_sim = torch.diag(sim_matrix)

        # 负样本对是其他所有对
        neg_sim = torch.sum(sim_matrix, dim=1) - pos_sim

        # 计算对比损失
        loss = -torch.log(pos_sim / (pos_sim + neg_sim)).mean()
        return loss


class CrossAttention(nn.Module):
    """交叉注意力模块"""

    def __init__(self, feature_dim):
        super().__init__()
        self.query = nn.Linear(feature_dim, feature_dim)
        self.key = nn.Linear(feature_dim, feature_dim)
        self.value = nn.Linear(feature_dim, feature_dim)
        self.scale = torch.sqrt(torch.FloatTensor([feature_dim])).to(device)

    def forward(self, drug_feat, protein_feat):
        # 投影到查询、键、值空间
        Q = self.query(drug_feat)  # [batch, dim]
        K = self.key(protein_feat)  # [batch, dim]
        V = self.value(protein_feat)  # [batch, dim]

        # 计算注意力分数
        attn_scores = torch.bmm(Q.unsqueeze(1), K.unsqueeze(2)) / self.scale  # [batch, 1, 1]
        attn_weights = F.softmax(attn_scores, dim=-1)

        # 应用注意力
        attended = torch.bmm(attn_weights, V.unsqueeze(1))  # [batch, 1, dim]
        return attended.squeeze(1)


class DynamicGate(nn.Module):
    """动态门控模块"""

    def __init__(self, input_dim):
        super().__init__()
        self.gate = nn.Sequential(
            nn.Linear(input_dim * 2, input_dim),
            nn.Sigmoid())

    def forward(self, feat1, feat2):
        concat_feat = torch.cat([feat1, feat2], dim=1)
        gate_val = self.gate(concat_feat)
        return gate_val * feat1 + (1 - gate_val) * feat2


class MLP(nn.Module):
    def __init__(self, nfeat):
        super(MLP, self).__init__()
        self.MLP = nn.Sequential(
            nn.Linear(nfeat, 128, bias=False).apply(init),
            nn.ELU(),
            nn.Linear(128, 64, bias=False).apply(init),
            nn.ELU(),
            nn.Linear(64, 2, bias=False),
            nn.LogSoftmax(dim=1))

    def forward(self, x):
        output = self.MLP(x)
        return output


class CHLDTI(nn.Module):
    def __init__(self, num_protein, num_drug, num_hidden1, num_hidden2, num_out, dropout=0.5):  # 1512, 708, 512, 128
        super(CHLDTI, self).__init__()
        self.DPP_GCN = DPP_GCN(256, dropout)
        self.MLP = MLP(128)
        self.alpha = 0.8
        self.contrastive_weight = 0.1  # 对比学习损失权重

        # 新增模块
        self.cross_attn = CrossAttention(128)
        self.dynamic_gate = DynamicGate(128)  # 动态门控

        self.linear_d1 = nn.Linear(num_drug, num_hidden1)
        self.linear_d2 = nn.Linear(num_hidden1, num_hidden2)
        self.linear_d3 = nn.Linear(num_hidden2, num_out)

        self.linear_p1 = nn.Linear(num_protein, num_hidden1)
        self.linear_p2 = nn.Linear(num_hidden1, num_hidden2)
        self.linear_p3 = nn.Linear(num_hidden2, num_out)

        self.c = nn.Parameter(torch.Tensor(3, 1, 1))
        self.d = nn.Parameter(torch.Tensor(3, 1, 1))

        nn.init.constant_(self.c, 1)
        nn.init.constant_(self.d, 1)

    def SGC(self, feature, adj):

        adj = adj + (torch.eye(adj.shape[0]).to(device)) * 2
        deg = torch.sum(adj, dim=1)
        deg[deg <= 1e-10] = 1
        deg_inv = deg.pow(-0.5)

        deg_inv = deg_inv * torch.eye(adj.shape[0]).type(torch.FloatTensor).to(device)
        adj = torch.mm(deg_inv, adj)
        adj = torch.mm(adj, deg_inv).type(torch.FloatTensor)

        output = torch.mm(adj.to(device), feature.to(device))

        return output

    def forward(self, node_num, drug_vec, protein_vec, protein_drug, drug_protein, HyGraph_Drug, HyGraph_protein, dateset_index, data, HyGraph_Structure_DPP, iftrain=True, d=None, p=None):

        node_num_0 = int(node_num[0])
        node_num_1 = int(node_num[1])

        drug1 = F.relu(self.linear_d1(drug_vec))
        drug2 = F.relu(self.linear_d2(drug1))
        drug3 = F.relu(self.linear_d3(drug2))

        protein1 = F.relu(self.linear_p1(protein_vec))
        protein2 = F.relu(self.linear_p2(protein1))
        protein3 = F.relu(self.linear_p3(protein2))
        feature = torch.cat((drug3, protein3), dim=0)

        # HyGraph_ToGraph = torch.zeros((node_num_0 + node_num_1, node_num_0 + node_num_1)).cuda()
        HyGraph_ToGraph = torch.zeros((node_num_0 + node_num_1, node_num_0 + node_num_1)).to(device)
        HyGraph_ToGraph[:node_num_0, node_num_0:] = drug_protein
        HyGraph_ToGraph[node_num_0:, :node_num_0] = protein_drug
        HyGraph_ToGraph[:node_num_0, :node_num_0] = HyGraph_Drug
        HyGraph_ToGraph[node_num_0:, node_num_0:] = HyGraph_protein

        adj = HyGraph_ToGraph
        X_conv1 = self.SGC(feature, adj)
        X_conv2 = self.SGC(X_conv1, adj)
        X_conv3 = self.SGC(X_conv2, adj)
        X_conv4 = self.SGC(X_conv3, adj)
        X_conv5 = self.SGC(X_conv4, adj)
        conv_sum = self.SGC(X_conv5, adj)
        conv_sumx = self.SGC(conv_sum, adj)
        drug_feature_ht = conv_sumx[:drug_vec.shape[0]]
        protein_feature_ht = conv_sumx[drug_vec.shape[0]:]

        if iftrain:
            d, p = drug_feature_ht, protein_feature_ht

        # 修改1: 使用交叉注意力替代简单拼接
        drug_feat = d[data[:, :1]].squeeze(1)  # [batch, dim]
        protein_feat = p[data[:, 1:2]].squeeze(1)  # [batch, dim]

        # 交叉注意力特征融合
        attended_drug = self.cross_attn(drug_feat, protein_feat)
        attended_protein = self.cross_attn(protein_feat, drug_feat)

        # 原始特征和注意力特征的组合
        feature_dp = torch.cat([attended_drug, attended_protein], dim=1)

        f_edge, f_feature = constructure_knngraph(data, d, p)

        # 修改2: 获取对比学习损失
        z1, z2, z3, z4, z5, z6, contrast_loss = self.DPP_GCN(
            feature_dp,
            HyGraph_Structure_DPP,
            f_feature,
            f_edge
        )

        att3 = F.softmax(self.c, dim=0)
        feature_hg = torch.stack((z1, z2, z3), dim=0)
        feature_hg = torch.sum((att3 * feature_hg), dim=0)

        att4 = F.softmax(self.d, dim=0)
        feature_knn = torch.stack((z4, z5, z6), dim=0)
        feature_knn = torch.sum((att4 * feature_knn), dim=0)

        # 修改3: 动态门控特征融合
        feature_stack = self.dynamic_gate(feature_hg, feature_knn)  # [batch, 128]
        pred = self.MLP(feature_stack[dateset_index])  # 输入128维，匹配MLP

        if iftrain:
            # 将对比学习损失加入总损失
            return pred, d, p, contrast_loss * self.contrastive_weight
        return pred



def init(i):
    if isinstance(i, nn.Linear):
        torch.nn.init.xavier_uniform_(i.weight)
