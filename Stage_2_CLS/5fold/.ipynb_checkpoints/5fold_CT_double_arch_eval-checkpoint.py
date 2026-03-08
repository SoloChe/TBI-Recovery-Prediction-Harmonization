import logging
import os
import sys
from pathlib import Path
import pandas as pd
import monai
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader as _TorchDataLoader
from torch.utils.data import Dataset
from torch.utils.tensorboard import SummaryWriter

from monai.data import decollate_batch, CSVSaver, DataLoader
from monai.data.utils import list_data_collate, set_rnd, worker_init_fn
from monai.metrics import ROCAUCMetric
from monai.transforms import ScaleIntensityRanged, NormalizeIntensityd, Activations, AsDiscrete, Compose, LoadImaged, RandRotated, Resized, ScaleIntensityd, RandFlipd
from monai.networks.nets import resnet10, resnet18, resnet34, resnet50

from sklearn.model_selection import StratifiedKFold
from statistics import mean 
from sklearn.metrics import accuracy_score

class CustomDataset(monai.data.Dataset):
    def __init__(self, d1, d2):
        self.d1 = d1
        self.d2 = d2

    def __getitem__(self, idx):
        dict1 = self.d1.__getitem__(idx)
        image1, label1 = dict1["img"], dict1["label"]
        dict2 = self.d2.__getitem__(idx)
        image2, label2 = dict2["img"], dict2["label"]
        assert label1==label2
        dict_1 = dict()
        dict_1["img"] = image1
        dict_1["label"] = label1
        dict_2 = dict()
        dict_2["img"] = image2
        dict_2["label"] = label2
        return dict_1, dict_2
    
    def __len__(self):
        return len(self.d1)

class MyEnsemble(nn.Module):
        def __init__(self, modelA, modelB):
            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")  
            super(MyEnsemble, self).__init__()
            self.modelA = modelA
            self.modelB = modelB
            # Remove last linear layer
            self.modelA.fc = nn.Identity()
            self.modelB.fc = nn.Identity()

            # Create new classifier
            self.mlp1 = nn.Linear(1024,256).to(device)
            self.mlp2 = nn.Linear(256,32).to(device)
            self.classifier = nn.Linear(32,3).to(device)

        def forward(self, i1, i2):
            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")  
            x1 = self.modelA(i1)  # clone to make sure x is not changed by inplace methods
            x1 = x1.view(x1.size(0), -1).to(device)
            x2 = self.modelB(i2)
            x2 = x2.view(x2.size(0), -1).to(device)
            x = torch.cat((x1, x2), dim=1).to(device)
            x = nn.functional.relu(self.mlp1(x)).to(device)
            x = nn.functional.relu(self.mlp2(x)).to(device)
            x = self.classifier(x).to(device)
            return x

def load_data(train_images, val_images, train_labels, val_labels, test_images, test_labels):
    
    train_labels_array = np.array(train_labels, dtype=np.int64)
    val_labels_array = np.array(val_labels, dtype=np.int64)
    test_labels_array = np.array(test_labels, dtype=np.int64)
    
    #loading the CT images
    #ct_path = Path('Data/Reg_CT')
    #ct_path = Path('/data/amciilab/ajoshi83/generated_ct2')
    ct_path = Path('Data/Reg_CT')
    ct_train_images_path = [os.path.join(ct_path, f) for f in train_images]
    ct_val_images_path = [os.path.join(ct_path, f) for f in val_images]
    ct_test_images_path = [os.path.join(ct_path, f) for f in test_images]

    ct_train_files = [{"img": img, "label": label} for img, label in zip(ct_train_images_path, train_labels_array)]
    ct_val_files = [{"img": img, "label": label} for img, label in zip(ct_val_images_path, val_labels_array)]
    ct_test_files = [{"img": img, "label": label} for img, label in zip(ct_test_images_path, test_labels_array)]
    
    #loading the MR images
    mr_path = Path('Data/Reg_CT')
    #mr_path = Path('/data/amciilab/ajoshi83/generated_mr2')
    mr_train_images_path = [os.path.join(mr_path, f) for f in train_images]
    mr_val_images_path = [os.path.join(mr_path, f) for f in val_images]
    mr_test_images_path = [os.path.join(mr_path, f) for f in test_images]

    mr_train_files = [{"img": img, "label": label} for img, label in zip(mr_train_images_path, train_labels_array)]
    mr_val_files = [{"img": img, "label": label} for img, label in zip(mr_val_images_path, val_labels_array)]
    mr_test_files = [{"img": img, "label": label} for img, label in zip(mr_test_images_path, test_labels_array)]

    return ct_train_files, ct_val_files, mr_train_files, mr_val_files, ct_test_files, mr_test_files

def main():
    monai.config.print_config()
    old_stdout = sys.stdout
    log_file = open("mri_classification/logs/5fold_CT_double_arch_eval.log","w")
    sys.stdout = log_file
    print("this will be written to message.log")
    
    # file_handler = logging.FileHandler(filename='logs/tmp.log')
    # #stdout_handler = logging.StreamHandler(stream=sys.stdout)
    # handlers = [file_handler]
    
    # logging.basicConfig(
    #     level=logging.DEBUG, 
    #     format='[%(asctime)s] {%(filename)s:%(lineno)d} %(levelname)s - %(message)s',
    #     handlers=handlers
    # )
    
    # logger = logging.getLogger('LOGGER_NAME')
    # edit the path accordingly
    gose = pd.read_csv('mri_classification/Pilot_169_train_val_test_split.csv')
    X = []
    Y = []
    test_subjects = []
    test_labels = []
    torch.cuda.empty_cache()
    
    for i in range(gose.shape[0]):
        subj = gose['Main.GUID'][i]
        subj_id = str(subj)[4:]
        name = str(subj_id) + '.nii'
        if gose['Set'][i]=='Train':
            X.append(name)
            Y.append(gose['Class'][i])
        elif gose['Set'][i]=='Val':
            X.append(name)
            Y.append(gose['Class'][i])
        elif gose['Set'][i]=='Test':
            test_subjects.append(name)
            test_labels.append(gose['Class'][i])
        else:
            print("Unknown Set: ", gose['Set'][i])

    print("Total Subjects for 5-Fold (Train+Val):", len(X))
    print("Test Subjects (kept separate):", len(test_subjects))
    print("5-Fold Subjects Information:\n")
    print("Subjects of Class 0: ", Y.count(0))
    print("Subjects of Class 1: ", Y.count(1))
    print("Subjects of Class 2: ", Y.count(2))

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=1)
    fold_number = 1
    X = np.array(X)
    Y = np.array(Y)
    train_acc, train_auc = [], []
    val_acc, val_auc = [], []
    test_acc, test_auc = [], []
    y_pred_test = []
    for train_index, test_index in skf.split(X, Y):
        print("Starting Fold {}..!".format(fold_number))
        x_train_fold, x_test_fold = X[train_index], X[test_index]
        y_train_fold, y_test_fold = Y[train_index], Y[test_index]
        
        y_train_fold = list(y_train_fold)
        y_test_fold = list(y_test_fold)
        x_train_fold = list(x_train_fold)
        x_test_fold = list(x_test_fold)
        
        print("\n")
        print("Fold {} statistics:\n".format(fold_number))
        print("Train Subjects: {}".format(len(y_train_fold)))
        print("Subjects of Class 0: ", y_train_fold.count(0))
        print("Subjects of Class 1: ", y_train_fold.count(1))
        print("Subjects of Class 2: {}\n".format(y_train_fold.count(2)))
        
        print("Val Subjects: {}".format(len(y_test_fold)))
        print("Subjects of Class 0: ", y_test_fold.count(0))
        print("Subjects of Class 1: ", y_test_fold.count(1))
        print("Subjects of Class 2: ", y_test_fold.count(2))
        
        ct_train_files, ct_val_files, mr_train_files, mr_val_files, ct_test_files, mr_test_files = load_data(x_train_fold, x_test_fold, y_train_fold, y_test_fold, test_subjects, test_labels)
    
        # Define transforms for CT and MR respectively
        ct_transforms = Compose(
            [
                LoadImaged(keys=["img"], ensure_channel_first=True),
               ScaleIntensityRanged(keys=["img"],a_min=0, a_max=85, b_min=0, b_max=1),
                NormalizeIntensityd(keys=["img"])
            ]
        )
        mr_transforms = Compose(
            [
                LoadImaged(keys=["img"], ensure_channel_first=True),
                ScaleIntensityRanged(keys=["img"],a_min=0, a_max=85, b_min=0, b_max=1),
                NormalizeIntensityd(keys=["img"]),
                RandFlipd(keys=["img"], prob=1, spatial_axis=2),
                RandRotated(keys=["img"], prob=1, range_x=[0.4,0.4])

            ]
        )
        post_pred = Compose([Activations(softmax=True)])
        post_label = Compose([AsDiscrete(to_onehot=3)])
    
    
        # create a training data loader
        ct_train_ds = monai.data.Dataset(data=ct_train_files, transform=ct_transforms)
        mr_train_ds = monai.data.Dataset(data=mr_train_files, transform=mr_transforms)
        combined_train_ds = CustomDataset(d1 = mr_train_ds, d2 = ct_train_ds)
        train_loader = DataLoader(combined_train_ds, batch_size=1, shuffle=False, num_workers=4, pin_memory=torch.cuda.is_available())
        check_data1, check_data2 = monai.utils.misc.first(train_loader)
        print(check_data1["img"].shape, check_data1["label"], check_data2["img"].shape, check_data2["label"])
    
    
         # create a validation data loader
        ct_val_ds = monai.data.Dataset(data=ct_val_files, transform=ct_transforms)
        mr_val_ds = monai.data.Dataset(data=mr_val_files, transform=mr_transforms)
        combined_val_ds = CustomDataset(d1 = mr_val_ds, d2 = ct_val_ds)
        val_loader = DataLoader(combined_val_ds, batch_size=1, shuffle=False, num_workers=4, pin_memory=torch.cuda)
                                
        # create a test data loader
        ct_test_ds = monai.data.Dataset(data=ct_test_files, transform=ct_transforms)
        mr_test_ds = monai.data.Dataset(data=mr_test_files, transform=mr_transforms)
        combined_test_ds = CustomDataset(d1 = mr_test_ds, d2 = ct_test_ds)
        test_loader = DataLoader(combined_test_ds, batch_size=1, shuffle=False, num_workers=4, pin_memory=torch.cuda)
    
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")       
        print(device)
        
        model_ct = resnet18(pretrained=False, spatial_dims=3, n_input_channels=1, num_classes=3).to(device)
        #model_ct.load_state_dict(torch.load("models/best_val_resnet18.pth"))
        
        model_mr = resnet18(pretrained=False, spatial_dims=3, n_input_channels=1, num_classes=3).to(device)
        #model_mr.load_state_dict(torch.load("models/best_mr_val_resnet18.pth"))

         # Freeze these models
        for param in model_mr.parameters():
            param.requires_grad_(True)
    
        for param in model_ct.parameters():
            param.requires_grad_(True)
    
        # Create ensemble model
        model = MyEnsemble(model_ct, model_mr)
        #model.load_state_dict(torch.load("mri_classification/models/5-Fold/Final_Fold{}_val_resnet18.pth".format(int(fold_number))))
        #model.load_state_dict(torch.load("mri_classification/models_gen/5-Fold/Fake_CT_Fold{}_ensemble.pth".format(int(fold_number))))
        model.load_state_dict(torch.load("/data/amciilab/ajoshi83/models/CT_Fold{}.pth".format(fold_number)))
        
        #print("Ensemble Model arch check:")
        #print(model)
        
        loss_function = torch.nn.CrossEntropyLoss()
        optimizer = torch.optim.Adam(model.parameters(),lr= 1e-5, weight_decay=1e-3)
        auc_metric = ROCAUCMetric(average="weighted")
    
        # starting evaluation
        val_interval = 1
        best_metric = -1
        best_metric_epoch = -1
        best_val_loss = 2
        writer = SummaryWriter()
        with torch.no_grad():
            num_correct = 0.0
            metric_count = 0
            y_pred = torch.tensor([], dtype=torch.float32, device=device)
            y = torch.tensor([], dtype=torch.long, device=device)
            saver = CSVSaver(output_dir="mri_classification/train_output")
            for batch_data in train_loader:
                #step += 1
                #print(batch_data["img"])
                ct_batch, mr_batch = batch_data[0], batch_data[1]
                #print(ct_batch)
                #print(mr_batch)
                ct_inputs, ct_labels = ct_batch["img"].to(device), ct_batch["label"].to(device)
                mr_inputs, mr_labels = mr_batch["img"].to(device), mr_batch["label"].to(device)
                train_outputs = model(ct_inputs, mr_inputs).argmax(dim=1)
                y_pred = torch.cat([y_pred, model(ct_inputs, mr_inputs)], dim=0)
                y = torch.cat([y, mr_labels], dim=0)
                value = torch.eq(train_outputs, mr_labels)
                metric_count += len(value)
                num_correct += value.sum().item()
                #saver.save_batch(train_outputs, train_data["img"].meta)
            metric = num_correct / metric_count
           # print("val evaluation metric:", metric)
            y_onehot = [post_label(i) for i in decollate_batch(y, detach=True)]
            y_pred_act = [post_pred(i) for i in decollate_batch(y_pred, detach = True)]
            y_onehot = torch.stack(y_onehot, dim=0)
            y_pred_act = torch.stack(y_pred_act, dim=0) 
            y_onehot = y_onehot.to(device="cpu")
            y_pred_act = y_pred_act.to(device="cpu") 
            auc_metric(y_pred_act, y_onehot)
            auc_result = auc_metric.aggregate()
            auc_metric.reset()
            saver.finalize()
            train_acc.append(round(metric,3))
            train_auc.append(round(auc_result,3))
            print("Train Set: Accuracy: {:.4f}, AUC: {:.4f}".format(metric, auc_result))
                              
        with torch.no_grad():
            num_correct = 0.0
            metric_count = 0
            y_pred = torch.tensor([], dtype=torch.float32, device=device)
            y = torch.tensor([], dtype=torch.long, device=device)
            saver = CSVSaver(output_dir="mri_classification/val_output")
    
            for val_data in val_loader:
                ct_val_data, mr_val_data = val_data[0], val_data[1]
                ct_val_images, ct_val_labels = ct_val_data["img"].to(device), ct_val_data["label"].to(device)
                mr_val_images, mr_val_labels = mr_val_data["img"].to(device), mr_val_data["label"].to(device)
                y_pred = torch.cat([y_pred, model(ct_val_images, mr_val_images)], dim=0)      
                #print(y_pred)
                y = torch.cat([y, mr_val_labels], dim=0)                       
                                                                                    
            acc_value = torch.eq(y_pred.argmax(dim=1), y)                   
            acc_metric = acc_value.sum().item() / len(acc_value)            
            y_onehot = [post_label(i) for i in decollate_batch(y, detach=True)]
            y_pred_act = [post_pred(i) for i in decollate_batch(y_pred,detach=True)]    
            y_onehot = torch.stack(y_onehot, dim=0)                                 
            y_pred_act = torch.stack(y_pred_act, dim=0)
            y_onehot = y_onehot.to(device="cpu")                                    
            y_pred_act = y_pred_act.to(device="cpu") 
            auc_metric(y_pred_act, y_onehot)                                
            auc_result = auc_metric.aggregate()                             
            auc_metric.reset() 
            saver.finalize()
            val_acc.append(round(acc_metric,3))
            val_auc.append(round(auc_result,3))
            print("Val Set: Accuracy: {:.4f}, AUC: {:.4f}".format(acc_metric, auc_result))
    
            
        with torch.no_grad():
            num_correct = 0.0
            metric_count = 0
            y_pred = torch.tensor([], dtype=torch.float32, device=device)
            y = torch.tensor([], dtype=torch.long, device=device)
            saver = CSVSaver(output_dir="mri_classification/test_output")
            y_pred_mid = []
            for test_data in test_loader:
                ct_test_data, mr_test_data = test_data[0], test_data[1]
                ct_test_images, ct_test_labels = ct_test_data["img"].to(device), ct_test_data["label"].to(device)
                mr_test_images, mr_test_labels = mr_test_data["img"].to(device), mr_test_data["label"].to(device)
                test_outputs = model(ct_test_images, mr_test_images).argmax(dim=1)
                y_pred_mid.append(torch.nn.functional.softmax(model(ct_test_images, mr_test_images)).cpu().numpy()[0])
                y_pred = torch.cat([y_pred, model(ct_test_images, mr_test_images)], dim=0)
                y = torch.cat([y, mr_test_labels], dim=0)
                value = torch.eq(test_outputs, mr_test_labels)
                metric_count += len(value)
                num_correct += value.sum().item()
                #saver.save_batch(test_outputs, test_data["img"].meta)
            y_pred_test.append(y_pred_mid)
            # print(num_correct)
            # print(metric_count)
            metric = num_correct / metric_count
           # print("test evaluation metric:", metric)
            y_onehot = [post_label(i) for i in decollate_batch(y, detach=True)]
            y_pred_act = [post_pred(i) for i in decollate_batch(y_pred, detach=True)]
            y_onehot = torch.stack(y_onehot, dim=0)                                 
            y_pred_act = torch.stack(y_pred_act, dim=0)
            y_onehot = y_onehot.to(device="cpu")                                    
            y_pred_act = y_pred_act.to(device="cpu")
            auc_metric(y_pred_act, y_onehot)
            auc_result = auc_metric.aggregate()
            auc_metric.reset()
            saver.finalize()
            test_acc.append(round(metric,3))
            test_auc.append(round(auc_result,3))
            print("Test Set: Accuracy: {:.4f}, AUC: {:.4f}".format(metric, auc_result))
        print("Fold {} completed...Next Fold starting...".format(fold_number))
        fold_number += 1
        writer.close()

    print("Train Acc: {:.4f} +/- {:.4f}, Train AUC: {:.4f} +/- {:.4f}".format(mean(train_acc), np.std(train_acc), mean(train_auc), np.std(train_auc)))
    print("Val Acc: {:.4f} +/- {:.4f}, Val AUC: {:.4f} +/- {:.4f}".format(mean(val_acc), np.std(val_acc), mean(val_auc), np.std(val_auc)))
    # print("Val Accuracies of 5 Folds:", val_acc)
    # print("Val AUCs of 5 Folds:", val_auc)
    print("Test Acc: {:.4f} +/- {:.4f}, Test AUC: {:.4f} +/- {:.4f}".format(mean(test_acc), np.std(test_acc), mean(test_auc), np.std(test_auc)))
    # print("Test Accuracies of 5 Folds:", test_acc)
    # print("Test AUCs of 5 Folds:", test_auc)
    sum = np.sum(y_pred_test, axis=0)
    sum = sum/5
    ypred = np.argmax(sum, axis=1)
    print("Test acc sklearn:", accuracy_score(y.cpu().numpy(), ypred))

    sys.stdout = old_stdout
    
    log_file.close()
if __name__ == "__main__":
    main()
