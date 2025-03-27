import warnings
from tqdm import tqdm
from Structe_DPP_HyperGraph import HyGraph_Matrix_DPP_Structure
from hypergraph_utils import generate_G_from_H
from model import *
import matplotlib
import matplotlib.pyplot as plt


matplotlib.use('Agg')  # 非GUI环境下需添加

warnings.filterwarnings("ignore")
seed = 47
args = setup(default_configure, seed)

# 均写在model.py中
in_size = 512
hidden_size = 256
out_size = 128

dropout = 0.5  # 写在model代码内部的
lr = 0.0003  # 初始化优化器时使用
weight_decay = 1e-10  # 初始化优化器时使用
epochs = 800  # 限制总训练次数
reg_loss_co = 0.0002  # 计算loss时使用
fold = 5  # 写在get_cross代码中的

test_time = 1

dir = "../modelSave"

args['device'] = "cuda:0" if torch.cuda.is_available() else "cpu"
device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
print(device)
if device == "cuda:0":
    print(torch.cuda.get_device_name(0))
    torch.set_default_device('cuda')
    torch.cuda.set_device(device)

for name in ["Es"]:
    # for name in ["Luo","Es","GPCRs","ICs","NRs", "Zheng"]:
    # dataName: Luo Es GPCRs ICs NRs Zheng
    print("run on {}".format(name))
    node_num, drug_protein, protein_drug, dtidata = load_dataset(name)
    dti_label = torch.tensor(dtidata[:, 2:3], device=device)

    node_num_0 = int(node_num[0])
    node_num_1 = int(node_num[1])

    hd = torch.randn((node_num_0, node_num_0)).to(device)
    hp = torch.randn((node_num_1, node_num_1)).to(device)

    drug_protein_eye = torch.cat((drug_protein, torch.eye(node_num_0, device=device)), dim=1)
    protein_drug_eye = torch.cat((protein_drug, torch.eye(node_num_1, device=device)), dim=1)

    HyGraph_Drug = generate_G_from_H(drug_protein_eye).to(device)
    HyGraph_protein = generate_G_from_H(protein_drug_eye).to(device)

    drug_protein = drug_protein.to(device)
    protein_drug = protein_drug.to(device)

    features_d = hd.to(device)
    features_p = hp.to(device)

    data = dtidata.to(device)
    label = dti_label.to(device)

    # 下面语句需要时间长
    HyGraph_Structure_DPP = HyGraph_Matrix_DPP_Structure(data, node_num_0, node_num_1).to(device)


    def main(tr, te, seed):
        all_acc = []
        all_roc = []
        all_pr = []
        all_f1 = []
        all_mse = []  # 新增MSE存储
        # 新增绘图数据存储结构
        fold_metrics = {
            'te_acc': [],
            'te_roc': [],
            'te_pr': [],
            'te_f1': [],
            'te_mse': []  # 新增MSE记录
        }

        # 新增绘图函数
        def plot_metrics(metrics, fold):
            plt.figure(figsize=(15, 10))

            epochs = range(len(metrics['te_acc']))
            plt.subplot(2, 3, 1)
            plt.plot(epochs, metrics['te_acc'], 'b-')
            plt.ylim(0.5, 1.0)
            plt.title(f'Fold {fold} - Accuracy')

            plt.subplot(2, 3, 2)
            plt.plot(epochs, metrics['te_roc'], 'r-')
            plt.ylim(0.5, 1.0)
            plt.title('ROC AUC')

            plt.subplot(2, 3, 3)  # 新增MSE子图位置
            plt.plot(epochs, metrics['te_mse'], 'c-')
            plt.ylim(0, 0.5)  # 根据实际情况调整范围
            plt.title('MSE')

            plt.subplot(2, 3, 4)
            plt.plot(epochs, metrics['te_pr'], 'g-')
            plt.ylim(0.5, 1.0)
            plt.title('PR AUC')

            plt.subplot(2, 3, 5)
            plt.plot(epochs, metrics['te_f1'], 'm-')
            plt.ylim(0.5, 1.0)
            plt.title('F1 Score')

            plt.tight_layout()
            plt.savefig(f'fold_{fold}_metrics.png')
            plt.close()

        for i in range(len(tr)):

            fold_metrics = {k: [] for k in fold_metrics}

            f = open(f"{i}foldtrain.txt", "w", encoding="utf-8")
            train_index = tr[i]
            for train_index_one in tqdm.tqdm(train_index, desc="Writing " + f"{i}foldtrain", dynamic_ncols=True):
                f.write(f"{train_index_one}\n")
            test_index = te[i]
            f = open(f"{i}foldtest.txt", "w", encoding="utf-8")
            for train_index_one in tqdm.tqdm(test_index, desc="Writing " + f"{i}foldtest", dynamic_ncols=True):
                f.write(f"{train_index_one}\n")
            #
            # if not os.path.isdir(f"{dir}"):
            #     os.makedirs(f"{dir}")

            model = CHLDTI(
                num_protein=node_num_1,
                num_drug=node_num_0,
                num_hidden1=512,
                num_hidden2=256,
                num_out=128,
            ).to(device)
            # model.load_state_dict(torch.load(f"{dir}/net{i}.pth"))
            optim = torch.optim.Adam(lr=lr, weight_decay=weight_decay, params=model.parameters())
            best_acc = 0
            best_pr = 0
            best_roc = 0
            best_f1 = 0
            for epoch in tqdm.tqdm(range(epochs), desc="------Traing"):
                loss, train_acc, task1_roc, acc, task1_roc1, task1_pr, task1_f1 = train(
                    model, optim, tr[i], te[i], epoch, i, fold_metrics)
                if acc > best_acc:
                    best_acc = acc
                if task1_pr > best_pr:
                    best_pr = task1_pr
                if task1_roc1 > best_roc:
                    best_roc = task1_roc1
                if task1_f1 > best_f1:
                    best_f1 = task1_f1
            if test_time == 1:
                plot_metrics(fold_metrics, i)
            all_acc.append(best_acc)
            all_roc.append(best_roc)
            all_pr.append(best_pr)
            all_f1.append(best_f1)

        print(f"{name},aver Acc is:{sum(all_acc) / len(all_acc):.4f},  Aver roc is:{sum(all_roc) / len(all_roc):.4f}, "
              f"Aver Pr is:{sum(all_pr) / len(all_pr):.4f} ,Aver f1 is:{sum(all_f1) / len(all_f1):.4f}")


    def train(model, optim, train_index, test_index, epoch, fold, fold_metrics):
        model.train()
        out, d, p, contrast_loss = model(node_num, features_d, features_p, protein_drug, drug_protein, HyGraph_Drug, HyGraph_protein, train_index, data, HyGraph_Structure_DPP)

        # train_acc = (out.argmax(dim=1) == label[train_index].reshape(-1).long()).sum(dtype=float) / torch.tensor(len(train_index), dtype=float)
        train_acc = (out.argmax(dim=1) == label[train_index].reshape(-1).long()).sum() / torch.tensor(len(train_index))
        task1_roc = get_roc(out, label[train_index])
        reg = get_L2reg(model.parameters())

        # 将对比学习损失加入总损失
        loss = F.nll_loss(out, label[train_index].reshape(-1).long()) + reg_loss_co * reg + contrast_loss

        optim.zero_grad()
        loss.backward()
        optim.step()

        # print(f"{epoch} epoch loss  {loss:.4f} train is acc  {train_acc:.4f}, task1 roc is {task1_roc:.4f},")

        # 调整：每训练多少次测试一次
        if epoch % test_time == 0:
            te_acc, te_task1_roc1, te_task1_pr, te_task1_f1, te_mse = main_test(model, d, p, test_index, epoch, fold)
            if test_time == 1:
                fold_metrics['te_acc'].append(te_acc.item())
                fold_metrics['te_roc'].append(te_task1_roc1.item())
                fold_metrics['te_pr'].append(te_task1_pr.item())
                fold_metrics['te_f1'].append(te_task1_f1.item())
                fold_metrics['te_mse'].append(te_mse.item())
        else:
            te_acc, te_task1_roc1, te_task1_pr, te_task1_f1, te_mse = 0,0,0,0,100

        return loss.item(), train_acc.item(), task1_roc.item(), te_acc.item(), te_task1_roc1.item(), te_task1_pr.item(), te_task1_f1.item()


    def main_test(model, d, p, test_index, epoch, fold):
        with torch.no_grad():  # 这里禁用梯度计算理论上提高效率
            model.eval()
            out = model(node_num, features_d, features_p, protein_drug, drug_protein, HyGraph_Drug, HyGraph_protein, test_index, data, HyGraph_Structure_DPP, iftrain=False, d=d, p=p)

            # acc1 = (out.argmax(dim=1) == label[test_index].reshape(-1).long()).sum(dtype=float) / torch.tensor(len(test_index), dtype=float)
            acc1 = (out.argmax(dim=1) == label[test_index].reshape(-1).long()).sum() / torch.tensor(len(test_index))
            task_roc = get_roc(out, label[test_index])
            task_pr = get_pr(out, label[test_index])
            task_f1 = get_f1score(out, label[test_index])
            probs = torch.exp(out)  # 将log-softmax转换为概率
            mse = F.mse_loss(probs[:, 1], label[test_index].float().squeeze())

            # 原代码下面部分注释起来了的
            if epoch == epochs-1:
                f = open(f"{fold}out.txt","w",encoding="utf-8")
                for o in (out.argmax(dim=1) == label[test_index].reshape(-1)):
                    f.write(f"{o}\n")
                f.close()
        return acc1, task_roc, task_pr, task_f1, mse


    train_indeces, test_indeces = get_cross(dtidata)  # train_indeces=set1 test_indeces=set2
    main(train_indeces, test_indeces, seed)