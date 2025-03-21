from collections import defaultdict
import torch
import tqdm

from hypergraph_utils import generate_G_from_H

device = "cuda:0" if torch.cuda.is_available() else "cpu"
if device == "cuda:0":
    torch.set_default_device('cuda')
    torch.cuda.set_device(device)

def HyGraph_Matrix_DPP_Structure(dateset, num_drug, num_protein):

    drug_indices = defaultdict(list)
    for i in range(dateset.shape[0]):
        drug_id = dateset[i][0].item()
        drug_indices[drug_id].append(i)

    with open("HyGraph_Structure_DPP_drug.txt", "w", encoding="utf-8") as f:
        Graph_1 = torch.zeros((dateset.shape[0], num_drug), dtype=torch.float32, device=device)
        buffer = []

        for k in tqdm.tqdm(range(num_drug), desc="Writing HyGraph_Structure_DPP_drug.txt"):
            indices = drug_indices.get(k, [])

            if len(indices) >= 2:
                line_content = f"{indices[0]}\t{indices[1]}\t"
                Graph_1[indices[0], k] = 1
                Graph_1[indices[1], k] = 1

                for idx in indices[2:]:
                    line_content += f"{idx}\t"
                    Graph_1[idx, k] = 1

                buffer.append(line_content + "\n")
            else:
                buffer.append("\n")

        f.writelines(buffer)

    protein_indices = defaultdict(list)
    for i in range(dateset.shape[0]):
        protein_id = dateset[i][1].item()
        protein_indices[protein_id].append(i)

    with open("HyGraph_Structure_DPP_protein.txt", "w", encoding="utf-8") as f:
        Graph_2 = torch.zeros((dateset.shape[0], num_protein), dtype=torch.float32)
        buffer = []

        for k in tqdm.tqdm(range(num_protein), desc="Writing HyGraph_Structure_DPP_protein.txt"):
            indices = protein_indices.get(k, [])
            if len(indices) >= 2:
                line_parts = [str(indices[0]), str(indices[1])]
                Graph_2[indices[0], k] = 1
                Graph_2[indices[1], k] = 1

                for idx in indices[2:]:
                    line_parts.append(str(idx))
                    Graph_2[idx, k] = 1

                buffer.append("\t".join(line_parts) + "\t\n")
            else:
                buffer.append("\n")

        f.writelines(buffer)

        HyGraph_Structure_DPP = torch.cat([Graph_1, Graph_2], dim=1)
        valid_mask = HyGraph_Structure_DPP.sum(dim=0) != 0
        HyGraph_Structure_DPP = HyGraph_Structure_DPP[:, valid_mask]

        # 动态生成有效权重 (关键修改)
        def _get_valid_weights(original_dict, total_edges, valid_indices):
            """ valid_indices: 过滤后的有效超边索引 """
            return [
                1 / (1 + torch.exp(torch.tensor(-len(original_dict.get(k, [])), device=device)))
                for k in range(total_edges)
                if valid_indices[k]  # 仅保留有效超边
            ]

        # 生成有效权重掩码
        total_edges = num_drug + num_protein
        valid_indices = valid_mask.cpu().numpy()

        # 分别计算药物和蛋白的有效权重
        W_drug = _get_valid_weights(drug_indices, num_drug, valid_indices[:num_drug])
        W_protein = _get_valid_weights(protein_indices, num_protein, valid_indices[num_drug:])

        # 合并权重并转为张量
        W_combined = torch.tensor(W_drug + W_protein, device=device).float()

        # 验证维度一致性
        assert HyGraph_Structure_DPP.shape[1] == W_combined.shape[0], \
            f"Dimension mismatch: Hypergraph {HyGraph_Structure_DPP.shape}, Weights {W_combined.shape}"

        # 生成最终超图
        HyGraph_Structure_DPP = generate_G_from_H(
            HyGraph_Structure_DPP,
            W=W_combined,
            variable_weight=False
        )
        return HyGraph_Structure_DPP

