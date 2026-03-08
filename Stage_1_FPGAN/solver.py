from model import Generator
from model import Discriminator
from torch.autograd import Variable
from torchvision.utils import save_image
import torch
import torch.nn.functional as F
import numpy as np
import os
import time
import datetime
from torch.utils.data import Dataset, DataLoader
from sklearn.cluster import KMeans
import matplotlib .pyplot as plt
import torch
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image
from skimage.transform import resize
from torchvision import transforms

import torchvision.transforms.functional as tF
from torchvision import transforms as T
import glob
from pathlib import Path
from numpy import arange
# on the top of your script
# import tensorflow as tf
# gpus = tf.config.list_physical_devices('GPU')
# tf.config.experimental.set_memory_growth(gpus[0], True)

class CustomDataset(Dataset):
    def __init__(self, image_folder, mask_folder, transform=None):
        self.image_folder = image_folder  #Path('data/pilot2/test/ct')
        self.mask_folder = mask_folder
        self.transform = transform

        self.image_files = os.listdir(image_folder)
        self.mask_files = os.listdir(mask_folder)

        # Assuming the file names are the same in both folders
        self.file_names = [file_name for file_name in self.image_files if file_name in self.mask_files]

    def __len__(self):
        return len(self.file_names)

    def __getitem__(self, idx):
        img_name = self.file_names[idx]
        img_path = os.path.join(self.image_folder, img_name)
        mask_path = os.path.join(self.mask_folder, img_name)

        image = Image.open(img_path).convert('RGB')
        mask = Image.open(mask_path).convert('RGB')  # Assuming masks are grayscale

        if self.transform:
            image = self.transform(image)
            mask = self.transform(mask)

        return {'ct': image, 'mr': mask}
    

def save_image_mp(imgs, result_path):
        if not isinstance(imgs, list):
            imgs = [imgs]
        fig, axs = plt.subplots(ncols=2, nrows=2, squeeze=False)
        #axs.set_facecolor('black')
        for i, img in enumerate(imgs):
            img = img.detach()[0]
            #print(img.shape)
            img = tF.to_pil_image(img)
            if i <2:
                axs[0, i].imshow(np.asarray(img))
                axs[0, i].set(xticklabels=[], yticklabels=[], xticks=[], yticks=[])
                axs[0, i].set_facecolor('black')
            else:
                i = i- 2
                axs[1, i].imshow(np.asarray(img))
                axs[1, i].set(xticklabels=[], yticklabels=[], xticks=[], yticks=[])
                axs[1, i].set_facecolor('black')
        
        # plt.subplots_adjust(left=0.1,
        #             bottom=0.6, 
        #             right=0.9, 
        #             top=0.9, 
        #             wspace=0.4, 
        #             hspace=0.4)
        
        plt.savefig(result_path, bbox_inches='tight')

def save_image_solo(img, result_path):
    fig, ax = plt.subplots()
    img = img.detach().cpu()[0]
    img = np.transpose(img, (1,2,0))
    ax.imshow(np.asarray(img))
    ax.set(xticklabels=[], yticklabels=[], xticks=[], yticks=[])
    ax.set_facecolor('black')
    plt.savefig(result_path, bbox_inches='tight')

class Solver(object):
    """Solver for training and testing Fixed-Point GAN."""

    def __init__(self, data_loader, config):
        """Initialize configurations."""

        # Data loader.
        self.data_loader = data_loader

        # Model configurations.
        self.c_dim = config.c_dim
        self.c2_dim = config.c2_dim
        self.image_size = config.image_size
        self.g_conv_dim = config.g_conv_dim
        self.d_conv_dim = config.d_conv_dim
        self.g_repeat_num = config.g_repeat_num
        self.d_repeat_num = config.d_repeat_num
        self.lambda_cls = config.lambda_cls
        self.lambda_rec = config.lambda_rec
        self.lambda_gp = config.lambda_gp
        self.lambda_id = config.lambda_id

        # Training configurations.
        self.dataset = config.dataset
        self.batch_size = config.batch_size
        self.num_iters = config.num_iters
        self.num_iters_decay = config.num_iters_decay
        self.g_lr = config.g_lr
        self.d_lr = config.d_lr
        self.n_critic = config.n_critic
        self.beta1 = config.beta1
        self.beta2 = config.beta2
        self.resume_iters = config.resume_iters
        self.selected_attrs = config.selected_attrs

        # Test configurations.
        self.test_iters = config.test_iters

        # Miscellaneous.
        self.use_tensorboard = config.use_tensorboard
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

        # Directories.
        self.log_dir = config.log_dir
        self.sample_dir = config.sample_dir
        self.model_save_dir = config.model_save_dir
        self.result_dir = config.result_dir
        self.gen_dir = config.gen_dir

        # Step size.
        self.log_step = config.log_step
        self.sample_step = config.sample_step
        self.model_save_step = config.model_save_step
        self.lr_update_step = config.lr_update_step

        # Build the model and tensorboard.
        self.build_model()
        if self.use_tensorboard:
            self.build_tensorboard()

    def build_model(self):
        """Create a generator and a discriminator."""
        if self.dataset in ['CelebA', 'BRATS', 'Directory']:
            self.G = Generator(self.g_conv_dim, self.c_dim, self.g_repeat_num)
            self.D = Discriminator(self.image_size, self.d_conv_dim, self.c_dim, self.d_repeat_num) 

        self.g_optimizer = torch.optim.Adam(self.G.parameters(), self.g_lr, [self.beta1, self.beta2])
        self.d_optimizer = torch.optim.Adam(self.D.parameters(), self.d_lr, [self.beta1, self.beta2])
        self.print_network(self.G, 'G')
        self.print_network(self.D, 'D')
            
        self.G.to(self.device)
        self.D.to(self.device)

    def recreate_image(self, codebook, labels, w, h):
        """Recreate the (compressed) image from the code book & labels"""
        d = codebook.shape[1]
        image = np.zeros((w, h, d))
        label_idx = 0
        for i in range(w):
            for j in range(h):
                image[i][j] = codebook[labels[label_idx]]
                label_idx += 1
        return image

    def print_network(self, model, name):
        """Print out the network information."""
        num_params = 0
        for p in model.parameters():
            num_params += p.numel()
        print(model)
        print(name)
        print("The number of parameters: {}".format(num_params))

    def restore_model(self, resume_iters):
        """Restore the trained generator and discriminator."""
        print('Loading the trained models from step {}...'.format(resume_iters))
        G_path = os.path.join(self.model_save_dir, '{}-G.ckpt'.format(resume_iters))
        D_path = os.path.join(self.model_save_dir, '{}-D.ckpt'.format(resume_iters))
        self.G.load_state_dict(torch.load(G_path, map_location=lambda storage, loc: storage))
        self.D.load_state_dict(torch.load(D_path, map_location=lambda storage, loc: storage))

    def build_tensorboard(self):
        """Build a tensorboard logger."""
        from logger import Logger
        self.logger = Logger(self.log_dir)

    def update_lr(self, g_lr, d_lr):
        """Decay learning rates of the generator and discriminator."""
        for param_group in self.g_optimizer.param_groups:
            param_group['lr'] = g_lr
        for param_group in self.d_optimizer.param_groups:
            param_group['lr'] = d_lr

    def reset_grad(self):
        """Reset the gradient buffers."""
        self.g_optimizer.zero_grad()
        self.d_optimizer.zero_grad()

    def denorm(self, x):
        """Convert the range from [-1, 1] to [0, 1]."""
        out = (x + 1) / 2
        return out.clamp_(0, 1)

    def gradient_penalty(self, y, x):
        """Compute gradient penalty: (L2_norm(dy/dx) - 1)**2."""
        weight = torch.ones(y.size()).to(self.device)
        dydx = torch.autograd.grad(outputs=y,
                                   inputs=x,
                                   grad_outputs=weight,
                                   retain_graph=True,
                                   create_graph=True,
                                   only_inputs=True)[0]

        dydx = dydx.view(dydx.size(0), -1)
        dydx_l2norm = torch.sqrt(torch.sum(dydx**2, dim=1))
        return torch.mean((dydx_l2norm-1)**2)

    def label2onehot(self, labels, dim):
        """Convert label indices to one-hot vectors."""
        batch_size = labels.size(0)
        out = torch.zeros(batch_size, dim)
        out[np.arange(batch_size), labels.long()] = 1
        return out

    def create_labels(self, c_org, c_dim=5, dataset='CelebA', selected_attrs=None):
        """Generate target domain labels for debugging and testing."""
        # Get hair color indices.
        if dataset in ['CelebA']:
            hair_color_indices = []
            for i, attr_name in enumerate(selected_attrs):
                if attr_name in ['Black_Hair', 'Blond_Hair', 'Brown_Hair', 'Gray_Hair']:
                    hair_color_indices.append(i)

        c_trg_list = []
        for i in range(c_dim):
            if dataset in ['CelebA']:
                c_trg = c_org.clone()
                if i in hair_color_indices:  # Set one hair color to 1 and the rest to 0.
                    c_trg[:, i] = 1
                    for j in hair_color_indices:
                        if j != i:
                            c_trg[:, j] = 0
                else:
                    c_trg[:, i] = (c_trg[:, i] == 0)  # Reverse attribute value.
            elif dataset == 'BRATS':
                c_trg = c_org.clone()
                c_trg[:, i] = (c_trg[:, i] == 0)  # Reverse attribute value.
            elif dataset == 'Directory':
                c_trg = self.label2onehot(torch.ones(c_org.size(0))*i, c_dim)

            c_trg_list.append(c_trg.to(self.device))
        return c_trg_list

    def classification_loss(self, logit, target, dataset='CelebA'):
        """Compute binary or softmax cross entropy loss."""
        if dataset in ['CelebA', 'BRATS']:
            return F.binary_cross_entropy_with_logits(logit, target, size_average=False) / logit.size(0)
        elif dataset == 'Directory':
            return F.cross_entropy(logit, target)

    def train(self):
        """Train Fixed-Point GAN within a single dataset."""
        # Set data loader.
        if self.dataset in ['CelebA', 'BRATS', 'Directory']:
            data_loader = self.data_loader

        # Fetch fixed inputs for debugging.
        data_iter = iter(data_loader)
        x_fixed, c_org = next(data_iter)
        x_fixed = x_fixed.to(self.device)
        c_fixed_list = self.create_labels(c_org, self.c_dim, self.dataset, self.selected_attrs)

        # Learning rate cache for decaying.
        g_lr = self.g_lr
        d_lr = self.d_lr

        # Start training from scratch or resume training.
        start_iters = 0
        if self.resume_iters:
            start_iters = self.resume_iters
            self.restore_model(self.resume_iters)

        plot_losses={}
        plot_losses['g_loss']=[]
        plot_losses['d_loss']=[]

        # Start training.
        print('Start training...')
        start_time = time.time()
        for i in range(start_iters, self.num_iters):

            # =================================================================================== #
            #                             1. Preprocess input data                                #
            # =================================================================================== #

            # Fetch real images and labels.
            try:
                x_real, label_org = next(data_iter)
            except:
                data_iter = iter(data_loader)
                x_real, label_org = next(data_iter)

            # Generate target domain labels randomly.
            rand_idx = torch.randperm(label_org.size(0))
            label_trg = label_org[rand_idx]

            if self.dataset in ['CelebA', 'BRATS']:
                c_org = label_org.clone()
                c_trg = label_trg.clone()
            elif self.dataset == 'Directory':
                c_org = self.label2onehot(label_org, self.c_dim)
                c_trg = self.label2onehot(label_trg, self.c_dim)

            x_real = x_real.to(self.device)           # Input images.
            c_org = c_org.to(self.device)             # Original domain labels.
            c_trg = c_trg.to(self.device)             # Target domain labels.
            label_org = label_org.to(self.device)     # Labels for computing classification loss.
            label_trg = label_trg.to(self.device)     # Labels for computing classification loss.
            # print("label_orig:", label_org)
            # print("label_target:", label_trg)

            # =================================================================================== #
            #                             2. Train the discriminator                              #
            # =================================================================================== #

            # Compute loss with real images.
            out_src, out_cls = self.D(x_real)
            d_loss_real = - torch.mean(out_src)
            d_loss_cls = self.classification_loss(out_cls, label_org, self.dataset)

            # Compute loss with fake images.
            delta = self.G(x_real, c_trg)
            # print("delta.shape:", delta.shape)
            # print("x_real.shape:", x_real.shape)
            x_fake = torch.tanh(x_real + delta)
            out_src, out_cls = self.D(x_fake.detach())
            d_loss_fake = torch.mean(out_src)

            # Compute loss for gradient penalty.
            alpha = torch.rand(x_real.size(0), 1, 1, 1).to(self.device)
            x_hat = (alpha * x_real.data + (1 - alpha) * x_fake.data).requires_grad_(True)
            out_src, _ = self.D(x_hat)
            d_loss_gp = self.gradient_penalty(out_src, x_hat)

            # Backward and optimize.
            d_loss = d_loss_real + d_loss_fake + self.lambda_cls * d_loss_cls + self.lambda_gp * d_loss_gp
            self.reset_grad()
            d_loss.backward()
            self.d_optimizer.step()
            

            # Logging.
            loss = {}
            loss['D/loss_real'] = d_loss_real.item()
            loss['D/loss_fake'] = d_loss_fake.item()
            loss['D/loss_cls'] = d_loss_cls.item()
            loss['D/loss_gp'] = d_loss_gp.item()
            
            # =================================================================================== #
            #                               3. Train the generator                                #
            # =================================================================================== #
            
            if (i+1) % self.n_critic == 0:
                # Original-to-target domain.
                delta = self.G(x_real, c_trg)
                x_fake = torch.tanh(x_real + delta)
                out_src, out_cls = self.D(x_fake)
                g_loss_fake = - torch.mean(out_src)
                g_loss_cls = self.classification_loss(out_cls, label_trg, self.dataset)

                # Original-to-original domain.
                delta_id = self.G(x_real, c_org)
                x_fake_id = torch.tanh(x_real + delta_id)
                out_src_id, out_cls_id = self.D(x_fake_id)
                g_loss_fake_id = - torch.mean(out_src_id)
                g_loss_cls_id = self.classification_loss(out_cls_id, label_org, self.dataset)
                g_loss_id = torch.mean(torch.abs(x_real - torch.tanh(delta_id + x_real)))

                # Target-to-original domain.
                delta_reconst = self.G(x_fake, c_org)
                x_reconst = torch.tanh(x_fake + delta_reconst)
                g_loss_rec = torch.mean(torch.abs(x_real - x_reconst))

                # Original-to-original domain.
                delta_reconst_id = self.G(x_fake_id, c_org)
                x_reconst_id = torch.tanh(x_fake_id + delta_reconst_id)
                g_loss_rec_id = torch.mean(torch.abs(x_real - x_reconst_id))

                # Backward and optimize.
                g_loss_same = g_loss_fake_id + self.lambda_rec * g_loss_rec_id + self.lambda_cls * g_loss_cls_id + self.lambda_id * g_loss_id
                g_loss = g_loss_fake + self.lambda_rec * g_loss_rec + self.lambda_cls * g_loss_cls + g_loss_same

                self.reset_grad()
                g_loss.backward()
                self.g_optimizer.step()
                plot_losses['d_loss'].append(d_loss.item())
                plot_losses['g_loss'].append(g_loss.item())
    

                # Logging.
                loss['G/loss_fake'] = g_loss_fake.item()
                loss['G/loss_rec'] = g_loss_rec.item()
                loss['G/loss_cls'] = g_loss_cls.item()
                loss['G/loss_fake_id'] = g_loss_fake_id.item()
                loss['G/loss_rec_id'] = g_loss_rec_id.item()
                loss['G/loss_cls_id'] = g_loss_cls_id.item()
                loss['G/loss_id'] = g_loss_id.item()

            # =================================================================================== #
            #                                 4. Miscellaneous                                    #
            # =================================================================================== #

            # Print out training information.
            if (i+1) % self.log_step == 0:
                et = time.time() - start_time
                et = str(datetime.timedelta(seconds=et))[:-7]
                log = "Elapsed [{}], Iteration [{}/{}]".format(et, i+1, self.num_iters)
                for tag, value in loss.items():
                    log += ", {}: {:.4f}".format(tag, value)
                print(log)
                print("Generator_loss: {:.4f}, Discriminator Loss: {:.4f}".format(g_loss.item(), d_loss.item()))
                

                if self.use_tensorboard:
                    for tag, value in loss.items():
                        self.logger.scalar_summary(tag, value, i+1)

            # Translate fixed images for debugging.
            if (i+1) % self.sample_step == 0:
                with torch.no_grad():
                    x_fake_list = [x_fixed]
                    for c_fixed in c_fixed_list:
                        delta = self.G(x_fixed, c_fixed)
                        x_fake_list.append(torch.tanh(delta + x_fixed))
                    x_concat = torch.cat(x_fake_list, dim=3)
                    sample_path = os.path.join(self.sample_dir, '{}-images.jpg'.format(i+1))
                    save_image(self.denorm(x_concat.data.cpu()), sample_path, nrow=1, padding=0)
                    print('Saved real and fake images into {}...'.format(sample_path))

            # Save model checkpoints.
            if (i+1) % self.model_save_step == 0:
                G_path = os.path.join(self.model_save_dir, '{}-G.ckpt'.format(i+1))
                D_path = os.path.join(self.model_save_dir, '{}-D.ckpt'.format(i+1))
                torch.save(self.G.state_dict(), G_path)
                torch.save(self.D.state_dict(), D_path)
                print('Saved model checkpoints into {}...'.format(self.model_save_dir))

            # Decay learning rates.
            if (i+1) % self.lr_update_step == 0 and (i+1) > (self.num_iters - self.num_iters_decay):
                g_lr -= (self.g_lr / float(self.num_iters_decay))
                d_lr -= (self.d_lr / float(self.num_iters_decay))
                self.update_lr(g_lr, d_lr)
                print ('Decayed learning rates, g_lr: {}, d_lr: {}.'.format(g_lr, d_lr))

        epochs = range(int(self.num_iters/5))
        
        # Plot and label the training and validation loss values
        plt.figure()
        plt.plot(epochs, plot_losses['d_loss'], label='Discriminator Loss')
        plt.plot(epochs, plot_losses['g_loss'], label='Generator Loss') 
        # Add in a title and axes labels
        plt.title('Training Loss')
        plt.xlabel('Epochs')
        plt.ylabel('Loss')
        plt.legend(loc='best')
        plt.savefig('{}/loss_plot.png'.format(self.result_dir), bbox_inches='tight')

        # Plot and label the training and validation loss values
        plt.figure()
        plt.plot(epochs, plot_losses['d_loss'], label='Discriminator Loss')
        # Add in a title and axes labels
        plt.title('Training Loss')
        plt.xlabel('Epochs')
        plt.ylabel('Loss')
        plt.legend(loc='best')
        plt.savefig('{}/disc_loss_plot.png'.format(self.result_dir), bbox_inches='tight')
        
        # Plot and label the training and validation loss values
        plt.figure()
        plt.plot(epochs, plot_losses['g_loss'], label='Generator Loss') 
        # Add in a title and axes labels
        plt.title('Training Loss')
        plt.xlabel('Epochs')
        plt.ylabel('Loss')
        plt.legend(loc='best')
        plt.savefig('{}/gen_loss_plot.png'.format(self.result_dir), bbox_inches='tight')

        
        fig, (ax1, ax2) = plt.subplots(2, 1, sharex=True)
        plt.subplot(211)
        plt.title('Training Loss')
        plt.plot(epochs, plot_losses['d_loss'], label='Discriminator Loss')
        plt.legend(loc='best')
        plt.xlabel('Iterations')
        plt.ylabel('Loss')
        plt.subplot(212)
        plt.plot(epochs, plot_losses['g_loss'], label='Generator Loss', color='orange')
        plt.xlabel('Iterations')
        plt.ylabel('Loss')
        plt.legend(loc='best')
        plt.savefig('{}/loss_subplot.png'.format(self.result_dir), bbox_inches='tight')
        
        print("All loss plots saved succesfully!")

        with open("{}/g_loss.txt".format(self.result_dir), 'w') as f:
            for line in plot_losses['g_loss']:
                f.write(f"{line}\n")

        with open("{}/d_loss.txt".format(self.result_dir), 'w') as f:
            for line in plot_losses['d_loss']:
                f.write(f"{line}\n")

        print("Loss history saved succesfully!")

    def test(self):
        """Translate images using Fixed-Point GAN trained on a single dataset."""
        # Load the trained generator.
        self.restore_model(self.test_iters)
        
        # Set data loader.
        if self.dataset in ['CelebA', 'Directory', 'BRATS']:
            data_loader = self.data_loader
        
        with torch.no_grad():
            for i, (x_real, c_org) in enumerate(data_loader):

                # Prepare input images and target domain labels.
                x_real = x_real.to(self.device)
                c_trg_list = self.create_labels(c_org, self.c_dim, self.dataset, self.selected_attrs)

                # Translate images.
                x_fake_list = [x_real]
                for c_trg in c_trg_list:
                    x_fake_list.append(torch.tanh(x_real + self.G(x_real, c_trg)))

                # Save the translated images.
                x_concat = torch.cat(x_fake_list, dim=3)
                result_path = os.path.join(self.result_dir, '{}-images.jpg'.format(i+1))
                save_image(self.denorm(x_concat.data.cpu()), result_path, nrow=1, padding=0)
                print('Saved real and fake images into {}...'.format(result_path))


    # def test_amj(self):
    #     """Translate images using Fixed-Point GAN trained on a single dataset."""

    #             # Load the trained generator.
    #     self.restore_model(self.test_iters)
    #     data_loader = self.data_loader
    #     with torch.no_grad():
    #         for i, batch in enumerate(data_loader):
    #             ct_real, mr_real = batch['ct'], batch['mr']
    #             ct_real, mr_real = ct_real.to(self.device), mr_real.to(self.device)
                
    #             # CT to MR translation: C_org is 1
    #             c_org = torch.FloatTensor([[0]])
    #             c_trg_list = self.create_labels(c_org, self.c_dim, self.dataset, self.selected_attrs)
                
    #             output_list = [mr_real]
    #             for c_trg in c_trg_list:
    #                 output_list.append(torch.tanh(mr_real + self.G(mr_real, c_trg)))

    #             # MR to CT translation: C_org is 0
    #             c_org = torch.FloatTensor([[1]])
    #             c_trg_list = self.create_labels(c_org, self.c_dim, self.dataset, self.selected_attrs)
                
    #             output_list.append(ct_real)
    #             for c_trg in c_trg_list:
    #                 output_list.append(torch.tanh(ct_real + self.G(ct_real, c_trg)))
    
    #             # Save the translated images.
    #             x_concat = torch.cat(output_list, dim=3)
    #             result_path = os.path.join(self.result_dir, '{}-images.jpg'.format(i+1))
    #             save_image(self.denorm(x_concat.data.cpu()), result_path, nrow=1, padding=0)
    #             print('Saved real and fake images into {}...'.format(result_path))


    def test_amj(self):
        """Translate images using Fixed-Point GAN trained on a single dataset."""

                # Load the trained generator.
        self.restore_model(self.test_iters)
        data_loader = self.data_loader

        tf=transforms.Compose([
                transforms.ToPILImage(),
                #transforms.Resize((218,224)),
                transforms.ToTensor()
            ])
        with torch.no_grad():
            for i, batch in enumerate(data_loader):
                filename = batch['filename']
                filename = str(filename)[2:-6]
                #print(filename)
                ct_real, mr_real = batch['ct'], batch['mr']
                ct_real, mr_real = ct_real.to(self.device), mr_real.to(self.device)
                
                # MR to CT translation: C_org is 0
                c_org = torch.FloatTensor([[0]])
                c_trg_list = self.create_labels(c_org, self.c_dim, self.dataset, self.selected_attrs)
                
                for c_trg in c_trg_list:
                    fake_ct = torch.tanh(mr_real + self.G(mr_real, c_trg))
                #output_mr.append(ct_real)

                # CT to MR translation: C_org is 1
                c_org = torch.FloatTensor([[1]])
                c_trg_list = self.create_labels(c_org, self.c_dim, self.dataset, self.selected_attrs)
                
                for c_trg in c_trg_list:
                    fake_mr = torch.tanh(ct_real + self.G(ct_real, c_trg))
                #output_ct.append(mr_real)

                # Save the translated images: MR to CT
                #x_concat = torch.cat(output_mr, dim=3)
                ct_result_dir = os.path.join(self.gen_dir, 'ct')
                mr_result_dir = os.path.join(self.gen_dir, 'mr')
                ct_result_path = os.path.join(ct_result_dir, '{}.jpg'.format(filename))
                mr_result_path = os.path.join(mr_result_dir, '{}.jpg'.format(filename))
                #save_image(self.denorm(x_concat.data.cpu()), result_path, nrow=1, padding=10)
                # save_image(fake_mr, mr_result_path)
                # save_image(fake_ct, ct_result_path)
                
                #fig, ax = plt.subplots()
                fake_ct = self.denorm(fake_ct.detach().cpu()[0])
                fake_ct = tf(fake_ct)
                # img = self.denorm(fake_ct.detach().cpu()[0])
                # img = np.asarray(np.transpose(img, (1,2,0)))
                # img = resize((img * 255).astype('uint8'), (218, 182),anti_aliasing=True)
                # img_tensor = torch.from_numpy(img)
                save_image(fake_ct, ct_result_path, padding=0)
                
                # ax.imshow(img, cmap='gray')
                # ax.set(xticklabels=[], yticklabels=[], xticks=[], yticks=[])
                # ax.set_facecolor('black')
                # plt.savefig(ct_result_path, bbox_inches='tight', pad_inches=0)

                fake_mr = self.denorm(fake_mr.detach().cpu()[0])
                fake_mr = tf(fake_mr)
                # fig, ax = plt.subplots()
                # img = self.denorm(fake_mr.detach().cpu()[0])
                # img = np.asarray(np.transpose(img, (1,2,0)))
                # img = resize((img * 255).astype('uint8'), (218, 182),anti_aliasing=True)
                # img_tensor = torch.from_numpy(img)
                save_image(fake_mr, mr_result_path, padding=0)
                
                # im_solo = fake_ct.detach().cpu()[0]
                # im_np = np.asarray(self.denorm(im_solo))
                # im = Image.fromarray((im_np * 255).astype('uint8'))
                # im = im.resize(size=(182,218)) #.convert('L')
                # im.save(ct_result_path)

                # im_solo = fake_mr.detach().cpu()[0]
                # im_np = np.asarray(self.denorm(im_solo))
                # im = Image.fromarray((im_np * 255).astype('uint8'))
                # im = im.resize(size=(182,218))  #.convert('L')
                # im.save(mr_result_path)
                
                # save_image(self.denorm(fake_ct.cpu()), ct_result_path, padding=0)
                # save_image(self.denorm(fake_mr.cpu()), mr_result_path, padding=0)
                print('Generated both images for {}'.format(filename))

                # if i>200:
                #     break
        

                # Save the translated images: CT to MR
                #x_concat = torch.cat(output_ct, dim=3)
                # result_path = os.path.join(self.result_dir, '{}-ct2mr.jpg'.format(i+1))
                # #save_image(self.denorm(x_concat.data.cpu()), result_path, nrow=1, padding=10)
                # save_image_mp(output_ct, result_path)
                # print('Saved CT to MR translation images into {}...'.format(result_path))

    def compute_test_metrics(self):
        """Compute test metrics for FPGAN"""

        from torch.utils.data import DataLoader
        from skimage.metrics import structural_similarity as ssim
        from skimage.metrics import peak_signal_noise_ratio as psnr

        # Load the trained generator.
        total_ct_l1, total_mr_l1 = 0.0, 0.0
        ct_ssim_score, mr_ssim_score = 0.0, 0.0
        ct_psnr_score, mr_psnr_score = 0.0, 0.0
        total_samples = 0
        self.restore_model(self.test_iters)

        transform = []
        transform.append(T.CenterCrop(224))
        transform.append(T.Resize(224))
        transform.append(T.ToTensor())
        transform.append(T.Normalize(mean=(0.5, 0.5, 0.5), std=(0.5, 0.5, 0.5)))
        transform = T.Compose(transform)

        total_samples=0

        for gen_img_path in glob.glob("/scratch/ajoshi83/generated_imgs/mr/*"):
            img_name = str(gen_img_path)[-19:]
            gen_img = Image.open(gen_img_path).convert("RGB")
            gen_img = transform(gen_img)
            
            if img_name in os.listdir("data/pilot/mr_all"):
                real_img_path = os.path.join(Path("data/pilot/mr_all"), img_name)
            else:
                print("Image not found anywhere!")
                break
            
            real_img = Image.open(real_img_path).convert("RGB")
            real_img = transform(real_img)

            real_img_np = real_img.detach().squeeze().cpu().numpy()
            gen_img_np = gen_img.detach().squeeze().cpu().numpy()

            mr_ssim = ssim(gen_img_np, real_img_np, channel_axis=0, data_range=gen_img_np.max() - gen_img_np.min())
            mr_ssim_score += mr_ssim
            
            mr_psnr = psnr(gen_img_np, real_img_np)
            mr_psnr_score += mr_psnr
    
            mr_l1 = torch.abs(gen_img - real_img).mean().item()
            total_mr_l1 += mr_l1
            total_samples += 1

        for gen_img_path in glob.glob("/scratch/ajoshi83/generated_imgs/ct/*"):
            img_name = str(gen_img_path)[-19:]
            gen_img = Image.open(gen_img_path).convert("RGB")
            gen_img = transform(gen_img)
            
            if img_name in os.listdir("data/pilot/ct_all"):
                real_img_path = os.path.join(Path("data/pilot/ct_all"), img_name)
            else:
                print("Image not found anywhere!")
                break
            
            real_img = Image.open(real_img_path).convert("RGB")
            real_img = transform(real_img)

            real_img_np = real_img.detach().squeeze().cpu().numpy()
            gen_img_np = gen_img.detach().squeeze().cpu().numpy()

            ct_ssim = ssim(gen_img_np, real_img_np, channel_axis=0, data_range=gen_img_np.max() - gen_img_np.min())
            ct_ssim_score += ct_ssim
            
            ct_psnr = psnr(gen_img_np, real_img_np)
            ct_psnr_score += ct_psnr
    
            ct_l1 = torch.abs(gen_img - real_img).mean().item()
            total_ct_l1 += ct_l1

        avg_mr_l1 = total_mr_l1/total_samples
        avg_ct_l1 = total_ct_l1/total_samples
        avg_mr_ssim = mr_ssim_score/total_samples
        avg_ct_ssim = ct_ssim_score/total_samples
        avg_mr_psnr = mr_psnr_score/total_samples
        avg_ct_psnr = ct_psnr_score/total_samples

        with open("image_metrics.txt", 'w') as f:
                f.write(f"Average MR (Fake - Real) L1 Distance: {avg_mr_l1}\n")
                f.write(f"Average CT (Fake - Real) L1 Distance: {avg_ct_l1}\n")
                f.write(f"\n")
                f.write(f"Average MR (Fake - Real) SSIM Score: {avg_mr_ssim}\n")
                f.write(f"Average CT (Fake - Real) SSIM Score: {avg_ct_ssim}\n")
                f.write(f"\n")
                f.write(f"Average MR (Fake - Real) PSNR: {avg_mr_psnr}\n")
                f.write(f"Average CT (Fake - Real) PSNR: {avg_ct_psnr}\n")

        print("Done !")
            

        
    # def compute_test_metrics(self):
    #     """Compute test metrics for FPGAN"""

    #     from torch.utils.data import DataLoader
    #     from skimage.metrics import structural_similarity as ssim
    #     from skimage.metrics import peak_signal_noise_ratio as psnr

    #     # Load the trained generator.
    #     total_ct_l1, total_mr_l1 = 0.0, 0.0
    #     ct_ssim_score, mr_ssim_score = 0.0, 0.0
    #     ct_psnr_score, mr_psnr_score = 0.0, 0.0
    #     total_samples = 0
    #     self.restore_model(self.test_iters)
    #     data_loader = self.data_loader
    #     with torch.no_grad():
    #         for i, batch in enumerate(data_loader):
    #             ct_real, mr_real = batch['ct'], batch['mr']
    #             ct_real, mr_real = ct_real.to(self.device), mr_real.to(self.device)
                
    #             # MR to CT translation: C_org is 0
    #             c_org = torch.FloatTensor([[0]])
    #             c_trg_list = self.create_labels(c_org, self.c_dim, self.dataset, self.selected_attrs)
                
    #             for c_trg in c_trg_list:
    #                 fake_ct = torch.tanh(mr_real + self.G(mr_real, c_trg))
    #                 fake_ct_np = fake_ct.detach().squeeze().cpu().numpy()
    #                 ct_real_np = ct_real.detach().squeeze().cpu().numpy()
    #                 # fake_ct_np = np.squeeze(fake_ct_np)
    #                 # ct_real_np = np.squeeze(ct_real_np)
    #                 # Compute SSIM score
    #                 ct_ssim = ssim(fake_ct_np, ct_real_np, channel_axis=0, data_range=fake_ct_np.max() - fake_ct_np.min())
    #                 #print(ct_ssim)   #, multichannel=True
    #                 ct_ssim_score += ct_ssim
    #                 # Compute PSNR score
    #                 ct_psnr = psnr(fake_ct_np, ct_real_np)
    #                 ct_psnr_score += ct_psnr
    #                 # Compute L1 dist
    #                 ct_l1 = torch.abs(fake_ct - ct_real).mean().item()
    #                 total_ct_l1 += ct_l1

    #             # CT to MR translation: C_org is 1
    #             c_org = torch.FloatTensor([[1]])
    #             c_trg_list = self.create_labels(c_org, self.c_dim, self.dataset, self.selected_attrs)
                
    #             for c_trg in c_trg_list:
    #                 fake_mr = torch.tanh(ct_real + self.G(ct_real, c_trg))
    #                 fake_mr_np = fake_mr.squeeze().detach().cpu().numpy()
    #                 mr_real_np = mr_real.squeeze().detach().cpu().numpy()
    #                 # Compute SSIM score
    #                 mr_ssim = ssim(fake_mr_np, mr_real_np, channel_axis=0, data_range=fake_mr_np.max() - fake_mr_np.min())
    #                 mr_ssim_score += mr_ssim
    #                 # Compute PSNR score
    #                 mr_psnr = psnr(fake_mr_np, mr_real_np)
    #                 mr_psnr_score += mr_psnr
    #                 # Compute L1 dist
    #                 mr_l1 = torch.abs(fake_mr - mr_real).mean().item()
    #                 total_mr_l1 += mr_l1
                
    #             total_samples += ct_real.size(0)
    #         avg_mr_l1 = total_mr_l1/total_samples
    #         avg_ct_l1 = total_ct_l1/total_samples
    #         avg_mr_ssim = mr_ssim_score/total_samples
    #         avg_ct_ssim = ct_ssim_score/total_samples
    #         avg_mr_psnr = mr_psnr_score/total_samples
    #         avg_ct_psnr = ct_psnr_score/total_samples
            

    #         print(f"Average MR (Fake - Real) L1 Distance: {avg_mr_l1}")
    #         print(f"Average CT (Fake - Real) L1 Distance: {avg_ct_l1}")
            
    #         print(f"Average MR (Fake - Real) SSIM Score: {avg_mr_ssim}")
    #         print(f"Average CT (Fake - Real) SSIM Score: {avg_ct_ssim}")

    #         print(f"Average MR (Fake - Real) PSNR: {avg_mr_psnr}")
    #         print(f"Average CT (Fake - Real) PSNR: {avg_ct_psnr}")

    # with open("image_metrics.txt", 'w') as f:
    #             f.write(f"Average MR (Fake - Real) L1 Distance: {avg_mr_l1}\n")
    #             f.write(f"Average CT (Fake - Real) L1 Distance: {avg_ct_l1}\n")
    #             f.write(f"\n")
    #             f.write(f"Average MR (Fake - Real) SSIM Score: {avg_mr_ssim}\n")
    #             f.write(f"Average CT (Fake - Real) SSIM Score: {avg_ct_ssim}\n")
    #             f.write(f"\n")
    #             f.write(f"Average MR (Fake - Real) PSNR: {avg_mr_psnr}\n")
    #             f.write(f"Average CT (Fake - Real) PSNR: {avg_ct_psnr}\n")

    # print("Done !")


    def test_brats(self):
        """Translate images using Fixed-Point GAN trained on a single dataset."""
        # Load the trained generator.
        self.restore_model(self.test_iters)
        
        # Set data loader.
        if self.dataset in ['BRATS']:
            data_loader = self.data_loader
        
        with torch.no_grad():
            for i, (x_real, c_org) in enumerate(data_loader):
                x_real = x_real.to(self.device)

                c_trg = c_org.clone()
                c_trg[:, 0] = 0 # always to healthy              
                c_trg_list = [c_trg.to(self.device)]

                # Translate images.
                x_fake_list = [x_real]
                print("Hey!")
                for c_trg in c_trg_list:
                    delta = self.G(x_real, c_trg)
                    delta_org = torch.abs(torch.tanh(delta + x_real) - x_real) - 1.0
                    delta_gray = np.mean(delta_org.data.cpu().numpy(), axis=1)
                    delta_gray_norm = []

                    loc = []
                    cls_mul = []

                    for indx in range(delta_gray.shape[0]):
                        temp = delta_gray[indx, :, :] + 1.0  
                        tempimg_th = np.percentile(temp, 99)
                        tempimg = np.float32(temp >= tempimg_th)
                        temploc = np.reshape(tempimg, (self.image_size*self.image_size, 1))

                        kmeans = KMeans(n_clusters=2, random_state=0).fit(temploc)
                        labels = kmeans.predict(temploc)

                        recreated_loc = self.recreate_image(kmeans.cluster_centers_, labels, self.image_size, self.image_size)
                        recreated_loc = ((recreated_loc - np.min(recreated_loc)) / (np.max(recreated_loc) - np.min(recreated_loc)))

                        loc.append(recreated_loc)
                        delta_gray_norm.append( tempimg )


                    loc = np.array(loc, dtype=np.float32)[:, :, :, 0]
                    delta_gray_norm = np.array(delta_gray_norm)

                    loc = (loc * 2.0) - 1.0
                    delta_gray_norm = (delta_gray_norm * 2.0) - 1.0

                    x_fake_list.append( torch.from_numpy(np.repeat(delta_gray[:, np.newaxis, :, :], 3, axis=1)).to(self.device) ) # difference map
                    x_fake_list.append( torch.from_numpy(np.repeat(delta_gray_norm[:, np.newaxis, :, :], 3, axis=1)).to(self.device) ) # localization thershold
                    x_fake_list.append( torch.from_numpy(np.repeat(loc[:, np.newaxis, :, :], 3, axis=1)).to(self.device) ) # localization kmeans
                    x_fake_list.append( torch.tanh(delta + x_real) ) # generated image

                # Save the translated images.
                x_concat = torch.cat(x_fake_list, dim=3)
                result_path = os.path.join(self.result_dir, '{}-images.jpg'.format(i+1))
                save_image(self.denorm(x_concat.data.cpu()), result_path, nrow=1, padding=0)
                print('Saved real and fake images into {}...'.format(result_path))