import sys,os
import argparse
sys.path.append(os.getcwd())
from Process.process import *
import torch as th
from torch_scatter import scatter_mean
import torch.nn.functional as F
import numpy as np
import pandas as pd
from tools.earlystopping2class import EarlyStopping
from torch_geometric.data import DataLoader
from tqdm import tqdm
from Process.rand5fold import *
from tools.evaluate import *
from torch_geometric.nn import GCNConv
import copy


def load_weibo_labels():
    label_path = os.path.join(cwd, "data", "Weibo", "weibo_id_label.txt")
    label_map = {}
    with open(label_path, "r", encoding="utf-8") as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) >= 2:
                label_map[str(parts[0])] = int(parts[1])
    return label_map


def sample_ids_by_label(eids, label_map, subset_ratio=1.0, subset_size=0, seed=42):
    eids = [str(eid) for eid in eids]
    if subset_ratio >= 1.0 and subset_size <= 0:
        return eids

    rng = np.random.default_rng(seed)
    by_label = {}
    for eid in eids:
        label = label_map.get(eid)
        if label is None:
            continue
        by_label.setdefault(label, []).append(eid)

    selected = []
    total_size = len(eids)
    for label, group in by_label.items():
        group = list(group)
        rng.shuffle(group)
        if subset_size > 0:
            target = max(1, int(round(len(group) / total_size * subset_size)))
        else:
            target = max(1, int(round(len(group) * subset_ratio)))
        target = min(target, len(group))
        selected.extend(group[:target])

    rng.shuffle(selected)
    return selected

class TDrumorGCN(th.nn.Module):
    def __init__(self,in_feats,hid_feats,out_feats):
        super(TDrumorGCN, self).__init__()
        self.conv1 = GCNConv(in_feats, hid_feats)
        self.conv2 = GCNConv(hid_feats+in_feats, out_feats)

    def forward(self, data):
        x, edge_index = data.x, data.edge_index
        x1=copy.copy(x.float())
        x = self.conv1(x, edge_index)
        x2=copy.copy(x)
        rootindex = data.rootindex
        root_extend = th.zeros(len(data.batch), x1.size(1)).to(device)
        batch_size = max(data.batch) + 1
        for num_batch in range(batch_size):
            index = (th.eq(data.batch, num_batch))
            root_extend[index] = x1[rootindex[num_batch]]
        x = th.cat((x,root_extend), 1)
        x = F.relu(x)
        x = F.dropout(x, training=self.training)
        x = self.conv2(x, edge_index)
        x=F.relu(x)
        root_extend = th.zeros(len(data.batch), x2.size(1)).to(device)
        for num_batch in range(batch_size):
            index = (th.eq(data.batch, num_batch))
            root_extend[index] = x2[rootindex[num_batch]]
        x = th.cat((x,root_extend), 1)
        x= scatter_mean(x, data.batch, dim=0)
        return x

class BUrumorGCN(th.nn.Module):
    def __init__(self,in_feats,hid_feats,out_feats):
        super(BUrumorGCN, self).__init__()
        self.conv1 = GCNConv(in_feats, hid_feats)
        self.conv2 = GCNConv(hid_feats+in_feats, out_feats)

    def forward(self, data):
        x, edge_index = data.x, data.BU_edge_index
        x1 = copy.copy(x.float())
        x = self.conv1(x, edge_index)
        x2 = copy.copy(x)
        rootindex = data.rootindex
        root_extend = th.zeros(len(data.batch), x1.size(1)).to(device)
        batch_size = max(data.batch) + 1
        for num_batch in range(batch_size):
            index = (th.eq(data.batch, num_batch))
            root_extend[index] = x1[rootindex[num_batch]]
        x = th.cat((x,root_extend), 1)
        x = F.relu(x)
        x = F.dropout(x, training=self.training)
        x = self.conv2(x, edge_index)
        x = F.relu(x)
        root_extend = th.zeros(len(data.batch), x2.size(1)).to(device)
        for num_batch in range(batch_size):
            index = (th.eq(data.batch, num_batch))
            root_extend[index] = x2[rootindex[num_batch]]
        x = th.cat((x,root_extend), 1)
        x= scatter_mean(x, data.batch, dim=0)
        return x

class Net(th.nn.Module):
    def __init__(self,in_feats,hid_feats,out_feats):
        super(Net, self).__init__()
        self.TDrumorGCN = TDrumorGCN(in_feats, hid_feats, out_feats)
        self.BUrumorGCN = BUrumorGCN(in_feats, hid_feats, out_feats)
        self.fc=th.nn.Linear((out_feats+hid_feats)*2,2)

    def forward(self, data, return_logits=False):
        TD_x = self.TDrumorGCN(data)
        BU_x = self.BUrumorGCN(data)
        x = th.cat((BU_x,TD_x), 1)
        logits = self.fc(x)
        if return_logits:
            return logits
        x = F.log_softmax(logits, dim=1)
        return x


def export_test_logits(model, data_loader, eid_list, output_path):
    model.eval()
    all_logits, all_labels, all_preds = [], [], []
    with th.no_grad():
        for batch_data in data_loader:
            batch_data.to(device)
            logits = model(batch_data, return_logits=True)
            preds = logits.argmax(dim=1)
            all_logits.append(logits.cpu())
            all_labels.append(batch_data.y.cpu())
            all_preds.append(preds.cpu())

    logits_tensor = th.cat(all_logits, dim=0)
    labels_tensor = th.cat(all_labels, dim=0)
    preds_tensor = th.cat(all_preds, dim=0)

    if len(eid_list) != logits_tensor.size(0):
        raise ValueError("Mismatch between eid count and exported logits count.")

    export_df = pd.DataFrame({
        "eid": eid_list,
        "label": labels_tensor.numpy(),
        "pred": preds_tensor.numpy(),
    })
    for i in range(logits_tensor.size(1)):
        export_df[f"logit_{i}"] = logits_tensor[:, i].numpy()

    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    export_df.to_csv(output_path, index=False, encoding="utf-8-sig")
    print(f"[INFO] saved test logits to: {output_path}")

def train_GCN(treeDic, x_test, x_train,TDdroprate,BUdroprate,lr, weight_decay,patience,n_epochs,batchsize,dataname,iter, fold_name, train_subset_ratio=1.0, train_subset_size=0, eval_subset_ratio=1.0, eval_subset_size=0, label_map=None, seed=42):
    if label_map is not None:
        sampled_train_ids = sample_ids_by_label(
            x_train,
            label_map,
            subset_ratio=train_subset_ratio,
            subset_size=train_subset_size,
            seed=seed + iter + int(fold_name),
        )
        sampled_test_ids = sample_ids_by_label(
            x_test,
            label_map,
            subset_ratio=eval_subset_ratio,
            subset_size=eval_subset_size,
            seed=seed + 1000 + iter + int(fold_name),
        )
    else:
        sampled_train_ids = list(x_train)
        sampled_test_ids = list(x_test)

    print(f"[INFO] fold={fold_name} train ids: original={len(x_train)} sampled={len(sampled_train_ids)}")
    print(f"[INFO] fold={fold_name} eval ids: original={len(x_test)} sampled={len(sampled_test_ids)}")
    model = Net(5000,64,64).to(device)
    BU_params=list(map(id,model.BUrumorGCN.conv1.parameters()))
    BU_params += list(map(id, model.BUrumorGCN.conv2.parameters()))
    base_params=filter(lambda p:id(p) not in BU_params,model.parameters())
    optimizer = th.optim.Adam([
        {'params':base_params},
        {'params':model.BUrumorGCN.conv1.parameters(),'lr':lr/5},
        {'params': model.BUrumorGCN.conv2.parameters(), 'lr': lr/5}
    ], lr=lr, weight_decay=weight_decay)
    model.train()
    train_losses,val_losses,train_accs,val_accs = [],[],[],[]
    early_stopping = EarlyStopping(patience=patience, verbose=True)
    testdata_list = None
    test_loader = None
    for epoch in range(n_epochs):
        traindata_list, testdata_list = loadBiData(dataname, treeDic, sampled_train_ids, sampled_test_ids, TDdroprate,BUdroprate)
        train_loader = DataLoader(traindata_list, batch_size=batchsize,
                                  shuffle=False, num_workers=0)
        test_loader = DataLoader(testdata_list, batch_size=batchsize,
                                 shuffle=False, num_workers=0)
        avg_loss,avg_acc = [],[]
        batch_idx = 0
        tqdm_train_loader = tqdm(train_loader)
        for Batch_data in tqdm_train_loader:
            Batch_data.to(device)
            out_labels = model(Batch_data)
            loss = F.nll_loss(out_labels, Batch_data.y)
            optimizer.zero_grad()
            loss.backward()
            avg_loss.append(loss.item())
            optimizer.step()
            _, pred = out_labels.max(dim=-1)
            correct = pred.eq(Batch_data.y).sum().item()
            train_acc = correct / len(Batch_data.y)
            avg_acc.append(train_acc)
            postfix = "Iter {:03d} | Epoch {:05d} | Batch{:02d} | Train_Loss {:.4f}| Train_Accuracy {:.4f}".format(iter,
                                                                                                                   epoch,
                                                                                                                   batch_idx,
                                                                                                                   loss.item(),
                                                                                                                   train_acc)
            tqdm_train_loader.set_postfix_str(postfix)
            batch_idx = batch_idx + 1
        train_losses.append(np.mean(avg_loss))
        train_accs.append(np.mean(avg_acc))

        temp_val_losses,temp_val_accs,temp_val_Acc_all, temp_val_Acc1, temp_val_Prec1, temp_val_Recll1, temp_val_F1, \
        temp_val_Acc2, temp_val_Prec2, temp_val_Recll2, temp_val_F2 = [],[],[], [], [], [], [], [], [], [], []
        model.eval()
        tqdm_test_loader = tqdm(test_loader)
        for Batch_data in tqdm_test_loader:
            Batch_data.to(device)
            val_out = model(Batch_data)
            val_loss = F.nll_loss(val_out, Batch_data.y)
            temp_val_losses.append(val_loss.item())
            _, val_pred = val_out.max(dim=1)
            correct = val_pred.eq(Batch_data.y).sum().item()
            val_acc = correct / len(Batch_data.y)
            Acc_all, Acc1, Prec1, Recll1, F1, Acc2, Prec2, Recll2, F2 = evaluationclass(
                val_pred, Batch_data.y)
            temp_val_Acc_all.append(Acc_all), temp_val_Acc1.append(Acc1), temp_val_Prec1.append(
                Prec1), temp_val_Recll1.append(Recll1), temp_val_F1.append(F1), \
            temp_val_Acc2.append(Acc2), temp_val_Prec2.append(Prec2), temp_val_Recll2.append(
                Recll2), temp_val_F2.append(F2)
            temp_val_accs.append(val_acc)
        val_losses.append(np.mean(temp_val_losses))
        val_accs.append(np.mean(temp_val_accs))
        print("Epoch {:05d} | Val_Loss {:.4f}| Val_Accuracy {:.4f}".format(epoch, np.mean(temp_val_losses),
                                                                           np.mean(temp_val_accs)))

        res = ['acc:{:.4f}'.format(np.mean(temp_val_Acc_all)),
               'C1:{:.4f},{:.4f},{:.4f},{:.4f}'.format(np.mean(temp_val_Acc1), np.mean(temp_val_Prec1),
                                                       np.mean(temp_val_Recll1), np.mean(temp_val_F1)),
               'C2:{:.4f},{:.4f},{:.4f},{:.4f}'.format(np.mean(temp_val_Acc2), np.mean(temp_val_Prec2),
                                                       np.mean(temp_val_Recll2), np.mean(temp_val_F2))]
        print('results:', res)
        early_stopping(np.mean(temp_val_losses), np.mean(temp_val_Acc_all), np.mean(temp_val_Acc1),
                       np.mean(temp_val_Acc2), np.mean(temp_val_Prec1),
                       np.mean(temp_val_Prec2), np.mean(temp_val_Recll1), np.mean(temp_val_Recll2),
                       np.mean(temp_val_F1),
                       np.mean(temp_val_F2), model, 'BiGCN', "weibo")
        accs = np.mean(temp_val_Acc_all)
        acc1 = np.mean(temp_val_Acc1)
        acc2 = np.mean(temp_val_Acc2)
        pre1 = np.mean(temp_val_Prec1)
        pre2 = np.mean(temp_val_Prec2)
        rec1 = np.mean(temp_val_Recll1)
        rec2 = np.mean(temp_val_Recll2)
        F1 = np.mean(temp_val_F1)
        F2 = np.mean(temp_val_F2)
        if early_stopping.early_stop:
            print("Early stopping")
            accs = early_stopping.accs
            acc1 = early_stopping.acc1
            acc2 = early_stopping.acc2
            pre1 = early_stopping.pre1
            pre2 = early_stopping.pre2
            rec1 = early_stopping.rec1
            rec2 = early_stopping.rec2
            F1 = early_stopping.F1
            F2 = early_stopping.F2
            break

    checkpoint_path = 'BiGCNweibo.m'
    if os.path.exists(checkpoint_path):
        model.load_state_dict(th.load(checkpoint_path, map_location=device))
    export_path = os.path.join(cwd, "router_outputs", "weibo_bigcn", f"iter_{iter}_fold_{fold_name}_test_logits.csv")
    export_test_logits(model, test_loader, list(testdata_list.fold_x), export_path)
    return train_losses, val_losses, train_accs, val_accs, accs, acc1, pre1, rec1, F1, acc2, pre2, rec2, F2


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("iterations", type=int, nargs="?", default=1)
    parser.add_argument("--train_subset_ratio", type=float, default=1.0,
                        help="fraction of each fold's training ids to use, e.g. 0.1")
    parser.add_argument("--train_subset_size", type=int, default=0,
                        help="approximate total number of training ids per fold to use")
    parser.add_argument("--eval_subset_ratio", type=float, default=1.0,
                        help="fraction of each fold's eval ids to use during per-epoch validation/export")
    parser.add_argument("--eval_subset_size", type=int, default=0,
                        help="approximate total number of eval ids per fold to use during per-epoch validation/export")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    lr=0.0005
    weight_decay=1e-4
    patience=10
    n_epochs=200
    batchsize=16
    tddroprate=0
    budroprate=0
    datasetname="Weibo"
    iterations=args.iterations
    label_map = load_weibo_labels()

    test_accs,ACC1,ACC2,PRE1,PRE2,REC1,REC2,F1,F2 = [],[],[],[],[],[],[],[],[]
    for iter in range(iterations):
        fold0_x_test, fold0_x_train,\
        fold1_x_test, fold1_x_train, \
        fold2_x_test, fold2_x_train,  \
        fold3_x_test, fold3_x_train,  \
        fold4_x_test, fold4_x_train = load5foldData(datasetname)
        treeDic=loadTree(datasetname)
        train_losses, val_losses, train_accs, val_accs, accs_0, acc1_0, pre1_0, rec1_0, F1_0, acc2_0, pre2_0, rec2_0, F2_0 = train_GCN(treeDic,
                                                                                                   fold0_x_test,
                                                                                                   fold0_x_train,
                                                                                                   tddroprate,budroprate,
                                                                                                   lr, weight_decay,
                                                                                                   patience,
                                                                                                   n_epochs,
                                                                                                   batchsize,
                                                                                                   datasetname,
                                                                                                   iter,
                                                                                                   "0",
                                                                                                   args.train_subset_ratio,
                                                                                                   args.train_subset_size,
                                                                                                   args.eval_subset_ratio,
                                                                                                   args.eval_subset_size,
                                                                                                   label_map,
                                                                                                   args.seed)
        train_losses, val_losses, train_accs, val_accs,accs_1, acc1_1, pre1_1, rec1_1, F1_1, acc2_1, pre2_1, rec2_1, F2_1 = train_GCN(treeDic,
                                                                                                   fold1_x_test,
                                                                                                   fold1_x_train,
                                                                                                   tddroprate,budroprate, lr,
                                                                                                   weight_decay,
                                                                                                   patience,
                                                                                                   n_epochs,
                                                                                                   batchsize,
                                                                                                   datasetname,
                                                                                                   iter,
                                                                                                   "1",
                                                                                                   args.train_subset_ratio,
                                                                                                   args.train_subset_size,
                                                                                                   args.eval_subset_ratio,
                                                                                                   args.eval_subset_size,
                                                                                                   label_map,
                                                                                                   args.seed)
        train_losses, val_losses, train_accs, val_accs, accs_2, acc1_2, pre1_2, rec1_2, F1_2, acc2_2, pre2_2, rec2_2, F2_2 = train_GCN(treeDic,
                                                                                                   fold2_x_test,
                                                                                                   fold2_x_train,
                                                                                                   tddroprate,budroprate, lr,
                                                                                                   weight_decay,
                                                                                                   patience,
                                                                                                   n_epochs,
                                                                                                   batchsize,
                                                                                                   datasetname,
                                                                                                   iter,
                                                                                                   "2",
                                                                                                   args.train_subset_ratio,
                                                                                                   args.train_subset_size,
                                                                                                   args.eval_subset_ratio,
                                                                                                   args.eval_subset_size,
                                                                                                   label_map,
                                                                                                   args.seed)
        train_losses, val_losses, train_accs, val_accs, accs_3, acc1_3, pre1_3, rec1_3, F1_3, acc2_3, pre2_3, rec2_3, F2_3 = train_GCN(treeDic,
                                                                                                   fold3_x_test,
                                                                                                   fold3_x_train,
                                                                                                   tddroprate,budroprate, lr,
                                                                                                   weight_decay,
                                                                                                   patience,
                                                                                                   n_epochs,
                                                                                                   batchsize,
                                                                                                   datasetname,
                                                                                                   iter,
                                                                                                   "3",
                                                                                                   args.train_subset_ratio,
                                                                                                   args.train_subset_size,
                                                                                                   args.eval_subset_ratio,
                                                                                                   args.eval_subset_size,
                                                                                                   label_map,
                                                                                                   args.seed)
        train_losses, val_losses, train_accs, val_accs, accs_4, acc1_4, pre1_4, rec1_4, F1_4, acc2_4, pre2_4, rec2_4, F2_4 = train_GCN(treeDic,
                                                                                                   fold4_x_test,
                                                                                                   fold4_x_train,
                                                                                                   tddroprate,budroprate, lr,
                                                                                                   weight_decay,
                                                                                                   patience,
                                                                                                   n_epochs,
                                                                                                   batchsize,
                                                                                                   datasetname,
                                                                                                   iter,
                                                                                                   "4",
                                                                                                   args.train_subset_ratio,
                                                                                                   args.train_subset_size,
                                                                                                   args.eval_subset_ratio,
                                                                                                   args.eval_subset_size,
                                                                                                   label_map,
                                                                                                   args.seed)
        test_accs.append((accs_0+accs_1+accs_2+accs_3+accs_4)/5)
        ACC1.append((acc1_0 + acc1_1 + acc1_2 + acc1_3 + acc1_4) / 5)
        ACC2.append((acc2_0 + acc2_1 +acc2_2 + acc2_3 +acc2_4) / 5)
        PRE1.append((pre1_0 + pre1_1 + pre1_2 + pre1_3 + pre1_4) / 5)
        PRE2.append((pre2_0 + pre2_1 + pre2_2 + pre2_3 + pre2_4) / 5)
        REC1.append((rec1_0 + rec1_1 + rec1_2 + rec1_3 + rec1_4) / 5)
        REC2.append((rec2_0 + rec2_1 + rec2_2 + rec2_3 + rec2_4) / 5)
        F1.append((F1_0+F1_1+F1_2+F1_3+F1_4)/5)
        F2.append((F2_0 + F2_1 + F2_2 + F2_3 + F2_4) / 5)
    print("weibo:|Total_Test_ Accuracy: {:.4f}|acc1: {:.4f}|acc2: {:.4f}|pre1: {:.4f}|pre2: {:.4f}"
                      "|rec1: {:.4f}|rec2: {:.4f}|F1: {:.4f}|F2: {:.4f}".format(sum(test_accs) / iterations, sum(ACC1) / iterations,
                                                                                sum(ACC2) / iterations, sum(PRE1) / iterations, sum(PRE2) /iterations,
                                                                                sum(REC1) / iterations, sum(REC2) / iterations, sum(F1) / iterations, sum(F2) / iterations))


model="BiGCN"
device = th.device('cuda' if th.cuda.is_available() else 'cpu')


if __name__ == "__main__":
    main()

