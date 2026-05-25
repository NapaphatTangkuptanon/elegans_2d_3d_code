# Core Libraries
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim

# Data Handling & Augmentation
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

# Logging & Monitoring
from torch.utils.tensorboard import SummaryWriter

# Advanced Layers
from torch.nn import MultiheadAttention
from torchmetrics.functional import structural_similarity_index_measure as ssim

# External Utilities

import gc
import pickle
from collections import Counter
from datetime import datetime
import igraph
from igraph import *
import numpy as np
from Connectome_Reader import Connectome_Reader

import argparse
import random
import cv2
import os 
from os import path
import piq

# Tensor Manipulation
from einops import rearrange, repeat
from einops.layers.torch import Rearrange

from functions.neuron_neuron import s_to_i_and_m, na_to_s_and_m, m_to_s_and_na
from functions.interneuron import s_to_s, na_to_na, m_to_m
from functions.reservoir import s_to_i_and_m_reservoir, na_to_s_and_m_reservoir, m_to_s_and_na_reservoir

from CSVLoggerCallback import CSVLoggerCallback

from torch.utils.tensorboard import SummaryWriter

# parser = argparse.ArgumentParser(description="Elegans-AI : pytorch migration")
# parser.add_argument('--ratio',                     type=int,     help="Dense layers time Ratio",   default=1)
# parser.add_argument('deep_neurons',                type=int,     help="unit_neurons",              default=512)
# parser.add_argument('--batch_size',                type=int,     help='batch size',                 default = 128)
# parser.add_argument('--num_epochs',                type=int,     help='number of epochs',           default = 1000)
# parser.add_argument('--seed',                      type=int,     help='seed',                       default = 6386)
# parser.add_argument('--learning_rate',             type=float,   help='Learning Rate %%%',          default = 0.001)  
# parser.add_argument('--min_learning_rate',         type=float,   help="min lr on reduce",           default = 0.003)
# parser.add_argument('--split_val',                 type=float,   help='Validation set %%%',         default = 0.50)
# parser.add_argument('--gpus',                      type=int,     help='The number of GPUs to use',  default = 1 )
# parser.add_argument('--gpuids',                    type=str,     help='IDs of GPUs to use 0,1,2,3', default = '0,1,2,3')
# parser.add_argument('--model_code',                type=str,     help='model code number',          default = "original")
# parser.add_argument('--subd',                      type=str,     help='subd',                       default = "org")
# parser.add_argument('--save_to',                   type=str,     help='save_to',                    default = './ElegansM2_echo')

# args = parser.parse_args()

# ratio         = args.ratio
# deep_neurons  = args.deep_neurons
# batch_size    = args.batch_size
# num_epochs    = args.num_epochs
# seed          = args.seed
# learning_rate = args.learning_rate
# min_learning_rate = args.min_learning_rate
# split_val     = args.split_val
# gpus          = args.gpus
# gpuids        = args.gpuids
# model_code    = args.model_code

# subd          = args.subd
# save_to       = args.save_to

learning_rate = 0.001
num_epochs = 1000
batch_size = 128
ratio = 1

seed_value = 0
os.environ['PYTHONHASHSEED']=str(seed_value)
random.seed(seed_value)

np.random.seed(seed_value)

torch.manual_seed(seed_value)
torch.cuda.manual_seed(seed_value)
torch.cuda.manual_seed_all(seed_value)

torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False

print("pyTorch version: ")
print(torch.__version__)

factor = 1
act_fun = "relu"
actsene = "relu"
patch_pattern = 1

#make callback func(tf.keras.callbacks.Callback)
class CheckGradient:
    def __init__(self, model):
        self.model = model

    def on_epoch_end(self, epoch):
        print(f"\nEpoch {epoch} gradient summary:")
        for name, param in self.model.named_parameters():
            if param.requires_grad:
                grad = param.grad
                if grad is not None:
                    print(f"  {name:30s} | mean: {grad.mean():.6f}, std: {grad.std():.6f}")
                else:
                    print(f"  {name:30s} | grad: None")
                    
class bcolors:
    HEADER = '\033[95m'
    OKBLUE = '\033[94m'
    OKCYAN = '\033[96m'
    OKGREEN = '\033[92m'
    WARNING = '\033[93m'
    FAIL = '\033[91m'
    ENDC = '\033[0m'
    BOLD = '\033[1m'
    UNDERLINE = '\033[4m'
    
def exists(val):
    return val is not None

##Autoencoder

def ssi_acc(y_true, y_pred):
    max_max = torch.max(torch.stack([y_true.max(), y_pred.max()]))
    
    return piq.ssim(y_pred, y_true, 
                    data_range = max_max, 
                    kernel_size = 3, 
                    sigma = 1.5, 
                    k1 = 0.01, 
                    k2 = 0.03)

class ElegansMnist280Recon:
    def __init__(self, path_connectome= 'celegans\celegans.graphml.xml'):
        
        transform = transforms.Compose([
            transforms.ToTensor()
        ])

        train_dataset = datasets.MNIST(
            root='./data',
            train=True,
            download=True,
            transform=transform
        )

        test_dataset = datasets.MNIST(
            root='./data',
            train=False,
            download=True,
            transform=transform
        )
        self.x_train = train_dataset.data.float() / 255.0
        self.x_test = test_dataset.data.float() / 255.0

        self.x_train = torch.where(self.x_train >= 0.3, 1.0, 0.0)
        self.x_test = torch.where(self.x_test >= 0.3, 1.0, 0.0)

        self.x_train = self.x_train.unsqueeze(1)
        self.x_test = self.x_test.unsqueeze(1)

        self.x_train = self.x_train.numpy().astype("float32")
        self.x_test = self.x_test.numpy().astype("float32")
        
        self.sample_size,       self.hi, self.wi, self.chi = self.x_train.shape
        self.sample_size_test,  self.hi, self.wi, self.chi = self.x_test.shape
        
        self.graph_ith_aug = path_connectome
        
        self.elegans_graph = Connectome_Reader(self.graph_ith_aug)
        self.gg = self.elegans_graph.read(1, 0, 0)
        
        self.unique_name = 0
        seq_vs = self.gg.vs()['name']
        self.seq_vs = [int(x) for x in seq_vs]
        
        self.matrix = np.zeros((self.gg.vcount(), self.gg.vcount()))
        self.matrix_original = self.get_mat_original()
        
    def net_tensor_track(self, i, j, el=None):
        if el == "E":
            self.matrix[i][j] = 1
            self.matrix[j][i] = 1
        else:
            self.matrix[i][j] = 1
    def get_tensor_track(self, i, j, el=None):
        print("------------")
        return self.matrix[i][j]
    
    def t_n(self, label, synapse_type, node_a, node_b):
        self.unique_name += 1
        nn = label + "_" + str(self.unique_name) + str(synapse_type) + "_" + str(node_a) + str(node_b) + ""
        return nn

    def get_mat_original(self):
        g = self.gg
        adjacency_matrix = [[0 for x in range(g.vcount())] for y in range(g.vcount())]

        # scorre tutti i vertici
        for i in range(0, g.vcount()):
            for j in range(0, g.vcount()):
                if g.are_connected(i, j):
                    edge = g.get_eid(i, j)
                    if g.es[edge]["synapse_type"] == "E":
                        adjacency_matrix[i][j] = 1
                        adjacency_matrix[j][i] = 1

        for i in range(0, g.vcount()):
            for j in range(0, g.vcount()):
                if g.are_connected(i, j):
                    edge = g.get_eid(i, j)
                    if g.es[edge]["synapse_type"] == "C":
                        adjacency_matrix[i][j] = 1

        return adjacency_matrix

    def init_graph_allocations(self, x, 
                               sensors, interneurons, motors,
                               sensors_to, motors_to, interneurons_to, 
                               patch_pattern, activation_line):
        apply_cross_conn = True
        role_list = self.gg.vs()['role']
        
        for el in role_list:
            if el in ['S', 0]:
                sensors[i] = x 
            i += 1

        # S to Iand M function call back from neuron_neuron
        s_to_i_and_m(
        gg=self.gg,
        sensors=sensors,
        motors=motors,
        interneurons=interneurons,
        patch_pattern=patch_pattern,
        activation_line=activation_line,
        apply_cross_conn=apply_cross_conn,
        t_n=self.t_n,
        net_tensor_track=self.net_tensor_track,
        motors_out=motors_to,
        interneurons_out=interneurons_to,
        verbose=True
        )

        # NA to S and M function callback from neuron_neuron

        na_to_s_and_m(
        gg=self.gg,
        sensors=sensors,
        motors=motors,
        interneurons=interneurons,
        patch_pattern=patch_pattern,
        activation_line=activation_line,
        apply_cross_conn=apply_cross_conn,
        t_n=self.t_n,
        net_tensor_track=self.net_tensor_track,
        motors_out=motors_to,
        interneurons_out=interneurons_to,
        verbose=True
        )

        m_to_s_and_na(
        gg=self.gg,
        sensors=sensors,
        motors=motors,
        interneurons=interneurons,
        patch_pattern=patch_pattern,
        activation_line=activation_line,
        apply_cross_conn=apply_cross_conn,
        t_n=self.t_n,
        net_tensor_track=self.net_tensor_track,
        motors_out=motors_to,
        interneurons_out=interneurons_to,
        verbose=True
        )


        #sensors       = [item for item in sensors if not isinstance(item, keras.engine.sequential.Sequential)]
        #motors        = [item for item in motors if not isinstance(item, keras.engine.sequential.Sequential)]
        #interneurons  = [item for item in interneurons if not isinstance(item, keras.engine.sequential.Sequential)]

        #x2 = [item for item in x2 if not isinstance(item, keras.engine.sequential.Sequential)]
        #print(x2)
        #input()


        return sensors, motors, interneurons
    def init_graph_inter_allocations(self, 
                                     sensors, motors, interneurons,
                                     sensors_to, motors_to, interneurons_to, 
                                     patch_pattern, activation_line):
        s_to_s(
            gg=self.gg,
            sensors=sensors,
            motors=motors,
            net_tensor_track=self.net_tensor_track,
            verbose=True
        )
        
        na_to_na(
        gg=self.gg,
        interneurons=interneurons,
        net_tensor_track=self.net_tensor_track,
        verbose=True
        )
        
        m_to_m(
        gg=self.gg,
        motors=motors,
        sensors=sensors,             
        net_tensor_track=self.net_tensor_track,
        verbose=True
        )
    def init_graph_allocations_reservoir(self, x, 
                                        sensors, interneurons, motors,
                                        sensors_to, motors_to, interneurons_to,
                                        patch_pattern, activation_line
                                        ):
        apply_cross_conn = True
        role_list = self.gg.vs()['role']
        i=0
        print(sensors)
        for i, el in enumerate(role_list):
            if el in ['S', 0]: sensors[i] = x
        
        s_to_i_and_m_reservoir(
            gg=self.gg,
            sensors=sensors,
            motors=motors,
            interneurons=interneurons,
            patch_pattern=patch_pattern,
            activation_line=activation_line,
            apply_cross_conn=True,
            net_tensor_track=self.net_tensor_track,
            verbose=True
        )
        
        na_to_s_and_m_reservoir(
            gg=self.gg,
            sensors=sensors,
            motors=motors,
            interneurons=interneurons,
            patch_pattern=patch_pattern,
            activation_line=activation_line,
            apply_cross_conn=apply_cross_conn,
            net_tensor_track=self.net_tensor_track,
            sensors_to=sensors_to,  
            motors_to=motors_to, 
            verbose=True
        )

        m_to_s_and_na_reservoir(
            gg=self.gg,
            sensors=sensors,
            motors=motors,
            interneurons=interneurons,
            patch_pattern=patch_pattern,
            activation_line=activation_line,
            apply_cross_conn=apply_cross_conn,
            net_tensor_track=self.net_tensor_track,
            verbose=True
        )

        return sensors, motors, interneurons   
    
    
    def elegans_latent_graph_total(self, x, 
                                   patch_pattern, activation_line=nn.GELU):
        node_layer = nn.Sequential()
        sensors = np.repeat(node_layer, self.gg.vcount() + 1)
        
        node_layer = nn.Sequential()
        sensors_to = np.repeat(node_layer, self.gg.vcount() + 1)
        
        node_layer = nn.Sequential()
        interneurons = np.repeat(node_layer, self.gg.vcount() + 1)
        
        node_layer = nn.Sequential()
        interneurons_to = np.repeat(node_layer, self.gg.vcount() + 1)
        
        node_layer = nn.Sequential()
        motors = np.repeat(node_layer, self.gg.vcount() + 1)
        
        node_layer = nn.Sequential()
        motors_to = np.repeat(node_layer, self.gg.vcount() + 1)
        print(sensors, motors, interneurons, x)
        print(x.size())
        
        sensors, motors, interneurons = self.init_graph_allocations_reservoir(self, x, 
                                                                              sensors, motors, interneurons, 
                                                                              sensors_to, motors_to, interneurons_to, 
                                                                              patch_pattern)
        sensors, motors, interneurons = self.init_graph_inter_allocations(sensors, motors, interneurons, 
                                                                          sensors_to, motors_to, interneurons_to, 
                                                                          patch_pattern, activation_line)
        
        sensors = [item for item in sensors if not isinstance(item, nn.Sequential)]
        motors = [item for item in motors if not isinstance(item, nn.Sequential)]
        interneurons = [item for item in interneurons if not isinstance(item, nn.Sequential)]
        
        indirect_count = 0
        direct_count = 0
        motor_count = 0
        sensor_count = 0
        interneuron_count = 0
        mot_out = []
        unique_name = 0
        for j in range(0, len(motors), 1):
            try:
                if not isinstance(motors[int(j)], nn.Sequential):
                    if "SM" in motors[int(j)].__dict__['_name']:    #nota era 1
                        mot_out.append(motors[int(j)])
                    if "NAM" in motors[int(j)].__dict__['_name']:    #nota era 1
                        mot_out.append(motors[int(j)])
                    if "MM" in motors[int(j)].__dict__['_name']:    #nota era 1
                        mot_out.append(motors[int(j)])

            except IndexError:
                print(motors[int(j)])
                input()

            except KeyError:
                continue
        
            for j in range(0, len(sensors), 1):
                try:
                    if not isinstance(sensors[int(j)], nn.Sequential):
                        sensor_count +=1
                        unique_name  +=1
                        if "C" in sensors[int(j)].__dict__['_name']:  # nota era 1
                            direct_count += 1
                        if "E" in sensors[int(j)].__dict__['_name']: # nota era 1
                            indirect_count += 1
                except IndexError:
                    print(motors[int(j)])
                    input()

                except KeyError:
                    continue
            for j in range(0, len(motors), 1):
                try:
                    if not isinstance(motors[int(j)], nn.Sequential):
                        motor_count  +=1
                        unique_name  +=1
                        if "C" in motors[int(j)].__dict__['_name']:  # nota era 1
                            direct_count += 1
                        if "E" in motors[int(j)].__dict__['_name']:  # nota era 1
                            indirect_count += 1
                except IndexError:
                    print(motors[int(j)])
                    input()

                except KeyError:
                    continue
            
            for j in range(0, len(interneurons), 1):
                try:
                    if not isinstance(interneurons[int(j)], nn.Sequential):
                        interneuron_count +=1
                        unique_name       +=1
                        if "C" in interneurons[int(j)].__dict__['_name']:  # nota era 1
                            direct_count += 1
                        if "E" in interneurons[int(j)].__dict__['_name']: # nota era 1
                            indirect_count += 1

                except IndexError:
                    print(motors[int(j)])
                    input()

                except KeyError:
                    continue
                
            print(bcolors.OKCYAN  + "Graph structured latent space with synapse type: " + bcolors.ENDC)
            print(bcolors.OKCYAN  + "Indirect (E) layers  : " + bcolors.ENDC + str(indirect_count))
            print(bcolors.OKCYAN  + "Direct   (C) layers  : " + bcolors.ENDC + str(direct_count))
            print(bcolors.OKBLUE  + "Sensors layers (S)   : " + bcolors.ENDC + str(sensor_count))
            print(bcolors.OKBLUE  + "Intern. layers (NA)  : " + bcolors.ENDC + str(interneuron_count))
            print(bcolors.OKBLUE  + "Motor   layers (M)   : " + bcolors.ENDC + str(motor_count))
            print(bcolors.OKGREEN + "Unique name count    : " + bcolors.ENDC + str(unique_name))
            
            merged_m1 = torch.stack(mot_out)
            merged_m1 = Rearrange('a b c -> b a c')(merged_m1)
            x = torch.unsqueeze(1)
            l_x_mot_out = MultiheadAttention(num_heads=motor_count, key_dim=32, attention_axes=(1, 2), trainable=False)
            output_tensor, _ = l_x_mot_out(x, merged_m1, return_attention_scores=True)
            #print(output_tensor.shape)
            output_tensor = nn.LayerNorm(output_tensor.shape[1:])(output_tensor)
            
            return output_tensor
    
    def share_w(self, xp, i, flux, 
                xp_l, xe_l, 
                patch_pattern, act_fun, x1): 
        xp[i] = flux[:, i, :, :]
        xp[i] = torch.flatten(xp[i], start_dim=1)
        xp_l.append(xp[i])
        xe_l.append(self.elegans_latent_graph_total(xp_l[-1], x1, patch_pattern, act_fun))
        return xp_l, xe_l
    
    def build6(self, m_lr=0.01, m_epochs=3, batch_size=32, ratio=1, node_number=280, patch_pattern=14):
        
        
        device = getattr(self, "device", torch.device("cuda" if torch.cuda.is_available() else "cpu"))
        x = torch.zeros((batch_size, 1, 28, 28), device=device, dtype=torch.float32)

        x = F.max_pool2d(x, kernel_size=2, stride=2, padding=0)

        ############################################################
        # factor are not defined - from tf also                    #
        #
        #
        #
        #
        #
        #
        #
        ###########################################################
        
        conv1 = nn.Conv2d(in_channels=x.shape[1], out_channels=8 * factor, kernel_size=3, padding=1, bias=True)
        torch.nn.init.xavier_uniform_(conv1.weight)
        torch.nn.init.zeros_(conv1.bias)
        for p in conv1.parameters(): p.requires_grad = False
        x = conv1(x)
        if act_fun == "relu": x = F.relu(x)
        elif act_fun == "tanh": x = torch.tanh(x)
        elif act_fun == "sigmoid": x = torch.sigmoid(x)
        elif act_fun == "softmax": x = F.softmax(x, dim=1)
        elif act_fun == "elu": x = F.elu(x)

        x = F.max_pool2d(x, kernel_size=2, stride=2, padding=0)

        conv2 = nn.Conv2d(in_channels=x.shape[1], out_channels=8 * factor, kernel_size=3, padding=1, bias=True)
        torch.nn.init.xavier_uniform_(conv2.weight)
        torch.nn.init.zeros_(conv2.bias)
        for p in conv2.parameters(): p.requires_grad = False
        encoded_k = conv2(x)
        if act_fun == "relu": encoded_k = F.relu(encoded_k)
        elif act_fun == "tanh": encoded_k = torch.tanh(encoded_k)
        elif act_fun == "sigmoid": encoded_k = torch.sigmoid(encoded_k)
        elif act_fun == "softmax": encoded_k = F.softmax(encoded_k, dim=1)
        elif act_fun == "elu": encoded_k = F.elu(encoded_k)

        xp = torch.flatten(encoded_k, start_dim=1)
        fc0 = nn.Linear(in_features=xp.shape[-1], out_features=patch_pattern, bias=True)
        torch.nn.init.xavier_uniform_(fc0.weight)
        torch.nn.init.zeros_(fc0.bias)
        for p in fc0.parameters(): p.requires_grad = False
        xp = fc0(xp)
        if act_fun == "relu": xp = F.relu(xp)
        elif act_fun == "tanh": xp = torch.tanh(xp)
        elif act_fun == "sigmoid": xp = torch.sigmoid(xp)
        elif act_fun == "softmax": xp = F.softmax(xp, dim=-1)
        elif act_fun == "elu": xp = F.elu(xp)

        ln_s_init = nn.LayerNorm(patch_pattern)
        xp = ln_s_init(xp)

        xp_l, xe_l = [], []
        xp_l.append(xp)
        xe_l.append(self.elegans_latent_graph_total(xp_l[-1], patch_pattern, activation_line=act_fun))
        xxp = torch.stack(xp_l, dim=0)
        xxe = torch.stack(xe_l, dim=0)

        flux_x = rearrange(xxp, 'n_p b pat -> b n_p pat', n_p=1)
        flux_e = rearrange(xxe, 'n_p b 1 pat -> b n_p pat', n_p=1)

        ln_e = nn.LayerNorm(flux_e.shape[-1])
        ln_x = nn.LayerNorm(flux_x.shape[-1])
        flux_e = ln_e(flux_e)
        flux_x = ln_x(flux_x)

        _, a, b_pat = flux_e.shape
        flux_e = flux_e.transpose(1, 2) 
        flux_x = flux_x.transpose(1, 2)  
        flux_e = rearrange(flux_e, 'b a 1 -> b a')
        flux_x = rearrange(flux_x, 'b a 1 -> b a')

        encoded_e = flux_e
        encoded_x = flux_x
        encoded = encoded_e * encoded_x

        encoded = (encoded - encoded.mean(dim=0, keepdim=True)) / (encoded.std(dim=0, keepdim=True) + 1e-6)

        torch.manual_seed(631986)
        init_fn = torch.nn.init.xavier_uniform_

        fc1 = nn.Linear(encoded.shape[-1], patch_pattern, bias=True)
        init_fn(fc1.weight); torch.nn.init.zeros_(fc1.bias)
        encoded = fc1(encoded)
        if act_fun == "relu": encoded = F.relu(encoded)
        elif act_fun == "tanh": encoded = torch.tanh(encoded)
        elif act_fun == "sigmoid": encoded = torch.sigmoid(encoded)
        elif act_fun == "softmax": encoded = F.softmax(encoded, dim=-1)
        elif act_fun == "elu": encoded = F.elu(encoded)

        fc2 = nn.Linear(encoded.shape[-1], 512, bias=True)
        init_fn(fc2.weight); torch.nn.init.zeros_(fc2.bias)
        encoded = fc2(encoded)
        if act_fun == "relu": encoded = F.relu(encoded)
        elif act_fun == "tanh": encoded = torch.tanh(encoded)
        elif act_fun == "sigmoid": encoded = torch.sigmoid(encoded)
        elif act_fun == "softmax": encoded = F.softmax(encoded, dim=-1)
        elif act_fun == "elu": encoded = F.elu(encoded)

        fc3 = nn.Linear(encoded.shape[-1], 256, bias=True)
        init_fn(fc3.weight); torch.nn.init.zeros_(fc3.bias)
        encoded = fc3(encoded)
        if act_fun == "relu": encoded = F.relu(encoded)
        elif act_fun == "tanh": encoded = torch.tanh(encoded)
        elif act_fun == "sigmoid": encoded = torch.sigmoid(encoded)
        elif act_fun == "softmax": encoded = F.softmax(encoded, dim=-1)
        elif act_fun == "elu": encoded = F.elu(encoded)

        fc4 = nn.Linear(encoded.shape[-1], 128, bias=True)
        init_fn(fc4.weight); torch.nn.init.zeros_(fc4.bias)
        encoded = fc4(encoded)
        if act_fun == "relu": encoded = F.relu(encoded)
        elif act_fun == "tanh": encoded = torch.tanh(encoded)
        elif act_fun == "sigmoid": encoded = torch.sigmoid(encoded)
        elif act_fun == "softmax": encoded = F.softmax(encoded, dim=-1)
        elif act_fun == "elu": encoded = F.elu(encoded)

        encoded = encoded.view(encoded.shape[0], 8, 4, 4)
        bn = nn.BatchNorm2d(8)
        encoded = bn(encoded)
        
        conv_d1 = nn.Conv2d(in_channels=8, out_channels=8 * factor, kernel_size=3, padding=1, bias=True)
        init_fn(conv_d1.weight); torch.nn.init.zeros_(conv_d1.bias)
        x = conv_d1(encoded)
        if act_fun == "relu": x = F.relu(x)
        elif act_fun == "tanh": x = torch.tanh(x)
        elif act_fun == "sigmoid": x = torch.sigmoid(x)
        elif act_fun == "softmax": x = F.softmax(x, dim=1)
        elif act_fun == "elu": x = F.elu(x)

        x = F.interpolate(x, scale_factor=2, mode="nearest")

        conv_d2 = nn.Conv2d(in_channels=x.shape[1], out_channels=8 * factor, kernel_size=3, padding=1, bias=True)
        init_fn(conv_d2.weight); torch.nn.init.zeros_(conv_d2.bias)
        x = conv_d2(x)
        if act_fun == "relu": x = F.relu(x)
        elif act_fun == "tanh": x = torch.tanh(x)
        elif act_fun == "sigmoid": x = torch.sigmoid(x)
        elif act_fun == "softmax": x = F.softmax(x, dim=1)
        elif act_fun == "elu": x = F.elu(x)

        x = F.interpolate(x, scale_factor=2, mode="nearest")

        conv_d3 = nn.Conv2d(in_channels=x.shape[1], out_channels=16 * factor, kernel_size=3, padding=0, bias=True)  # 'valid'
        init_fn(conv_d3.weight); torch.nn.init.zeros_(conv_d3.bias)
        x = conv_d3(x)
        if act_fun == "relu": x = F.relu(x)
        elif act_fun == "tanh": x = torch.tanh(x)
        elif act_fun == "sigmoid": x = torch.sigmoid(x)
        elif act_fun == "softmax": x = F.softmax(x, dim=1)
        elif act_fun == "elu": x = F.elu(x)

        x = F.interpolate(x, scale_factor=2, mode="nearest")

        conv_out = nn.Conv2d(in_channels=x.shape[1], out_channels=1, kernel_size=3, padding=1, bias=True)
        init_fn(conv_out.weight); torch.nn.init.zeros_(conv_out.bias)
        model = torch.sigmoid(conv_out(x))

        return model
    
    def build6_train(self, m_lr=0.01, m_epochs=3, batch_size=32, ratio=1, node_number=280, patch_size=28 ):


        node_number= int(self.gg.ecount())
        model = self.build6(m_lr, m_epochs, batch_size, ratio, node_number, patch_size)
        print(model.summary())
        #input()

        csv_callback = CSVLoggerCallback(filepath=os.path.join(save_to, "logs.csv"), separator=',', append=False)

        model.fit(self.x_train, self.x_train, shuffle=True, batch_size=batch_size, epochs=m_epochs,
                            validation_data=(self.x_test, self.x_test),  callbacks=[csv_callback])
        
        return model
    
    def build6_test(self, model,  m_lr=0.01, m_epochs=3, batch_size=32, 
                    ratio=1, node_number=280, patch_size=28, 
                    subd="org", 
                    save_to="./ElegansMNIST_Autoencoder_dir/mnist_autoenc/"):
        
        results = model.evaluate(self.x_test, self.x_test, batch_size=batch_size, verbose=0)
        print("load model eval:::")
        print(results)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
recon = ElegansMnist280Recon()
mod = recon.build6_train(learning_rate, num_epochs, batch_size, ratio)
mod = mod.to(device)

exit()