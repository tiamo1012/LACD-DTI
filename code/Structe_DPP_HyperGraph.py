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
    HyGraph_Structure_DPP = HyGraph_Structure_DPP[:, HyGraph_Structure_DPP.sum(dim=0) != 0]

    # 下面语句需要时间长
    HyGraph_Structure_DPP = generate_G_from_H(HyGraph_Structure_DPP)

    return HyGraph_Structure_DPP