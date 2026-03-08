import logging
import os
import sys
from pathlib import Path
import pandas as pd

import numpy as np
import torch
from torch.utils.tensorboard import SummaryWriter

import monai
from monai.data import decollate_batch, DataLoader
from monai.metrics import ROCAUCMetric
from monai.transforms import ScaleIntensityRanged, NormalizeIntensityd, Activations, AsDiscrete, Compose, LoadImaged, RandRotated, RandFlipd, Resized, ScaleIntensityd
from monai.networks.nets import resnet10, resnet18, resnet34, resnet50

import torch
import torch.nn as nn
from torch.utils.data import DataLoader as _TorchDataLoader
from torch.utils.data import Dataset

from monai.data.utils import list_data_collate, set_rnd, worker_init_fn
from sklearn.model_selection import StratifiedKFold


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

def load_data(train_images, val_images, train_labels, val_labels):
    
    train_labels_array = np.array(train_labels, dtype=np.int64)
    val_labels_array = np.array(val_labels, dtype=np.int64)
    #test_labels_array = np.array(test_labels, dtype=np.int64)  # commenting out test data loader because we dont need it in training stage
    
    #loading the CT images
    ct_path = Path('Data/Reg_CT')    # Passing MR images in both the input streams
    ct_train_images_path = [os.path.join(ct_path, f) for f in train_images]
    ct_val_images_path = [os.path.join(ct_path, f) for f in val_images]
    #ct_test_images_path = [os.path.join(ct_path, f) for f in test_images]

    ct_train_files = [{"img": img, "label": label} for img, label in zip(ct_train_images_path, train_labels_array)]
    ct_val_files = [{"img": img, "label": label} for img, label in zip(ct_val_images_path, val_labels_array)]
    #ct_test_files = [{"img": img, "label": label} for img, label in zip(ct_test_images_path, test_labels_array)]
    
    #loading the MR images
    mr_path = Path('Data/Reg_CT')
    mr_train_images_path = [os.path.join(mr_path, f) for f in train_images]
    mr_val_images_path = [os.path.join(mr_path, f) for f in val_images]
    #mr_test_images_path = [os.path.join(mr_path, f) for f in test_images]

    mr_train_files = [{"img": img, "label": label} for img, label in zip(mr_train_images_path, train_labels_array)]
    mr_val_files = [{"img": img, "label": label} for img, label in zip(mr_val_images_path, val_labels_array)]
    #mr_test_files = [{"img": img, "label": label} for img, label in zip(mr_test_images_path, test_labels_array)]

    return ct_train_files, ct_val_files, mr_train_files, mr_val_files

def main():
    monai.config.print_config()
    old_stdout = sys.stdout
    log_file = open("mri_classification/logs/5fold_ct_only_double_arch.log","w")
    sys.stdout = log_file
    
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
    for train_index, test_index in skf.split(X, Y):
        print("Starting Fold {}..!".format(fold_number))
        if fold_number <3:
            fold_number += 1
            continue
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

        x_train_final, y_train_final = [], []
        for subject in zip(x_train_fold, y_train_fold):
            #print(subject)
            if subject[1]==0:
                for i in range(4):      #class 0 samples are oversampled 4 times
                    x_train_final.append(subject[0])
                    y_train_final.append(subject[1])
            elif subject[1]==1:
                for i in range(2):      # class 1 samples are oversampled 2 times
                    x_train_final.append(subject[0])
                    y_train_final.append(subject[1])
            elif subject[1]==2:         # class 2 samples kept as it is
                x_train_final.append(subject[0])
                y_train_final.append(subject[1])
            else:
                print("Unknown class")
                break

        print("\n")
        print("Oversampled Train Subjects: {}".format(len(y_train_final)))
        print("Subjects of Class 0: ", y_train_final.count(0))
        print("Subjects of Class 1: ", y_train_final.count(1))
        print("Subjects of Class 2: {}\n".format(y_train_final.count(2)))
        
        print("Test Subjects: {}".format(len(y_test_fold)))
        print("Subjects of Class 0: ", y_test_fold.count(0))
        print("Subjects of Class 1: ", y_test_fold.count(1))
        print("Subjects of Class 2: ", y_test_fold.count(2))
        
        ct_train_files, ct_val_files, mr_train_files, mr_val_files = load_data(x_train_final, x_test_fold, y_train_final, y_test_fold)
    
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
        # ct_train_loader = DataLoader(ct_train_ds, batch_size=2, shuffle=True, num_workers=4, pin_memory=torch.cuda.is_available())
        # mr_train_loader = DataLoader(mr_train_ds, batch_size=2, shuffle=True, num_workers=4, pin_memory=torch.cuda.is_available())
        combined_train_ds = CustomDataset(d1 = mr_train_ds, d2 = ct_train_ds)
        train_loader = DataLoader(combined_train_ds, batch_size=2, shuffle=True, num_workers=4, pin_memory=torch.cuda.is_available())
        check_data1, check_data2 = monai.utils.misc.first(train_loader)
        print(check_data1["img"].shape, check_data1["label"], check_data2["img"].shape, check_data2["label"])
        
        # check_data = monai.utils.misc.first(ct_train_loader)
        # print("ct_data check:", check_data["img"].shape, check_data["label"])
        # check_data = monai.utils.misc.first(mr_train_loader)
        # print("mr_data check:", check_data["img"].shape, check_data["label"])
    
    
        # create a validation data loader
        ct_val_ds = monai.data.Dataset(data=ct_val_files, transform=ct_transforms)
        mr_val_ds = monai.data.Dataset(data=mr_val_files, transform=mr_transforms)
        # ct_val_loader = DataLoader(ct_val_ds, batch_size=1, shuffle=False, num_workers=4, pin_memory=torch.cuda.is_available())
        # mr_val_loader = DataLoader(mr_val_ds, batch_size=1, shuffle=False, num_workers=4, pin_memory=torch.cuda.is_available())
        combined_val_ds = CustomDataset(d1 = mr_val_ds, d2 = ct_val_ds)
        val_loader = DataLoader(combined_val_ds, batch_size=2, shuffle=False, num_workers=4, pin_memory=torch.cuda.is_available())
        
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")       
        print(device)
        
        model_ct = resnet18(pretrained=False, spatial_dims=3, n_input_channels=1, num_classes=3).to(device)
        #model_ct.load_state_dict(torch.load("mri_classification/models_new/ct_aug_val_loss.pth"))
        
        model_mr = resnet18(pretrained=False, spatial_dims=3, n_input_channels=1, num_classes=3).to(device)
        #model_mr.load_state_dict(torch.load("mri_classification/models_new/mr_val_loss.pth"))

         # Freeze these models
        for param in model_mr.parameters():
            param.requires_grad_(True)     # can be set to False if we want to keep the weights frozen
    
        for param in model_ct.parameters():
            param.requires_grad_(True)
    
        # Create ensemble model
        model = MyEnsemble(model_ct, model_mr)
        
        loss_function = torch.nn.CrossEntropyLoss()
        optimizer = torch.optim.Adam(model.parameters(),lr= 1e-5, weight_decay=1e-3)
        auc_metric = ROCAUCMetric(average="weighted")
    
        # start a typical PyTorch training
        val_interval = 1
        best_metric_epoch = 0
        best_val_loss = 2
        writer = SummaryWriter()
        for epoch in range(60):
            print("-" * 10)
            print("Epoch {}/60".format(epoch+1))
            model.train()
            epoch_loss = 0
            step = 0
            
            for batch_data in train_loader:    #enumerate(zip(ct_train_loader, mr_train_loader)):
                step += 1
                #print(batch_data["img"]
                ct_batch, mr_batch = batch_data[0], batch_data[1]
                #print(ct_batch)
                #print(mr_batch)
                ct_inputs, ct_labels = ct_batch["img"].to(device), ct_batch["label"].to(device)
                mr_inputs, mr_labels = mr_batch["img"].to(device), mr_batch["label"].to(device)
                #print("ct_labels:", ct_labels)
                #print("mr_labels:", mr_labels)
                optimizer.zero_grad()
                outputs = model(ct_inputs, mr_inputs)
                loss = loss_function(outputs, mr_labels)
                loss.backward()
                optimizer.step()
                epoch_loss += loss.item()
                epoch_len = len(ct_train_ds) // train_loader.batch_size
                writer.add_scalar("train_loss", loss.item(), epoch_len * epoch + step)
            epoch_loss /= step
            print("Epoch {} average loss:{:.4f}".format(epoch + 1, epoch_loss))

            if (epoch + 1) % val_interval == 0:
                model.eval()
                with torch.no_grad():
                    y_pred = torch.tensor([], dtype=torch.float32, device=device)
                    y = torch.tensor([], dtype=torch.long, device=device)
                    for val_data in val_loader:
                        ct_val_data, mr_val_data = val_data[0], val_data[1]
                        ct_val_images, ct_val_labels = ct_val_data["img"].to(device), ct_val_data["label"].to(device)
                        mr_val_images, mr_val_labels = mr_val_data["img"].to(device), mr_val_data["label"].to(device)
                        #print("ct_val_labels:", ct_val_labels)
                        #print("mr_val_labels:", mr_val_labels)
                        #assert ct_val_labels == mr_val_labels
                        y_pred = torch.cat([y_pred, model(ct_val_images, mr_val_images)], dim=0)
                        y = torch.cat([y, mr_val_labels], dim=0)
    
                    val_loss = loss_function(y_pred, y)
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
                    del y_pred_act, y_onehot
                    
                    if val_loss < best_val_loss:
                        best_val_loss = val_loss
                        best_metric_epoch = epoch + 1
                        #torch.save(model.state_dict(), "mri_classification/models/5-Fold/MR_Fold{}.pth".format(fold_number))
                        torch.save(model.state_dict(), "/data/amciilab/ajoshi83/models/CT_Fold{}.pth".format(fold_number))
                        print("saved new best val loss model")
                    print(
                        "current epoch: {} val_accuracy: {:.4f} val_AUC: {:.4f} val_loss: {:.4f}; best val_loss: {:.4f}  at epoch {}".format(
                            epoch + 1, acc_metric, auc_result, val_loss, best_val_loss, best_metric_epoch
                        )
                    )
                    writer.add_scalar("val_acc:", acc_metric, epoch + 1)
        fold_number += 1
        print("train completed, best_loss: {:.4f} at epoch: {}".format(best_val_loss, best_metric_epoch))
        print("\n")
        print("Fold {} completed...Next Fold starting...".format(fold_number))
        writer.close()
    
if __name__ == "__main__":
    main()
