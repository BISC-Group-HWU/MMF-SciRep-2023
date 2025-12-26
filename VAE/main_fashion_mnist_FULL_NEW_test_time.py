# autopep8 -i main_mnist.py
'''

optimise:
MMF: BW+NONE
MMF2: NONE

MMF_2: np.array([10,30,50,80,100])

labeled loss (all other tests two gaussian loss) - DIDN'T WORK (GIVES NAN)

MMF3: BW+COS

optimise2: is for roto (check roto file)


The paper results are from:

./FINAL_PAPER_CONV2DTRANSPOSE/MMF_FINAL_w_recon=50_w_metric=50_w_cat=200_w_kl=1_im=6000_classes=8_TM=5_epoch=300_latent=1024_norm_type=BW+NONE_s=10_sig=0.015_metric=triplet.h5

Note that the different TESTS shown in the results sub-folder correspond to different estimations for the same saved weights

Note that results_new are results for the same saved weights but combining all data needed for plots together. Also getting data from all bends.

results_new_old, x_test=8000 (no new classes) - used for confusion matrix
results_new, x_test=10000 (with new classes) - used for psnr

'''

# %%

import numpy as np

im_size = 64
num_data1 = 6000
num_data2 = 1000
digits_ind = np.array([0, 1, 3, 4, 5, 6, 7, 9])
num_digits = len(digits_ind)

# TM_ind = np.array([0])
# TM_ind = np.array([0,10,30,40,50,70,80,90,100])
# TM_ind = np.array([0,50,100])
TM_ind = np.array([10,30,50,70,100])
# TM_ind = np.array([10,30,50,80,100])

num_TM = len(TM_ind)
# TM_ind_test = np.array([50])

learn_type = 'supervised'
latent_dim = 1024
# num_steps = 1500000
num_epochs = 30
batch_size = 100
sig = 0.015 #10000
s = 10

norm_type = "BW+NONE"
metric_loss = 'triplet'
load_model = 0

import os
import sys
# from matplotlib.pyplot import axis, colorbar

# os.chdir(os.path.dirname(os.getcwd()))
CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
# Consider also the parent directory for the module lookup
sys.path.append('../')

import tensorflow as tf
import tensorflow_addons as tfa
import argparse
from utils_old import dotdict
import data
# from augmentation import Augmentator
from model import GMVae
import trainer
from utils.partition_NEW import *
from utils.plots import *
from scipy.io import loadmat, savemat

from matplotlib import pyplot as plt
# import tkinter
import matplotlib
from scipy.io import loadmat
matplotlib.use('TkAgg')
from metric_loss_ops import *
from sklearn.metrics import accuracy_score
import time
import hickle as hkl

# os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'

# os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
os.environ["CUDA_VISIBLE_DEVICES"] = "0"

# export CUDA_VISIBLE_DEVICES=0,1   #The magic
print("Num GPUs Available: ", len(tf.config.list_physical_devices('GPU')))

# sess = tf.compat.v1.Session(
#     config=tf.compat.v1.ConfigProto(log_device_placement=True))

parser = argparse.ArgumentParser()
parser.add_argument('-viz', action='store_true',
                    default=True)  # visualize results
parser.add_argument('--global_latent_dims', type=int, nargs='?', default=latent_dim)
parser.add_argument('--learning_rate', type=float, nargs='?', default=1e-4)
parser.add_argument('--w_recon', type=float, nargs='?', default=100)
parser.add_argument('--w_gauss', type=float, nargs='?', default=1)
parser.add_argument('--w_categ', type=float, nargs='?', default=100)
parser.add_argument('--w_metric', type=float, nargs='?', default=50)
parser.add_argument('--dataset', type=str, nargs='?', default='fashion-mnist')
# parser.add_argument('--training_steps', type=int, nargs='?', default=num_steps)
parser.add_argument('--batch_size', type=int, nargs='?', default=batch_size)
parser.add_argument('--patch_size', type=int, nargs='?', default=1)
parser.add_argument('--augmentation', type=str, nargs='?', default='scramble')
parser.add_argument('-no_label', action='store_true')
parser.add_argument('--model', type=str, nargs='?', default='gmvae')
parser.add_argument('--y_size', type=int, nargs='?', default=num_digits)
parser.add_argument('--tau', type=float, nargs='?', default=0.51) # Temperature  
parser.add_argument('-allow_growth', action='store_true', default=True)

args = parser.parse_args()

if args.allow_growth:
    from tensorflow.compat.v1 import ConfigProto
    from tensorflow.compat.v1 import InteractiveSession
    config = ConfigProto()
    config.gpu_options.allow_growth = True
    session = InteractiveSession(config=config)

BATCH_SIZE = args.batch_size
AUTOTUNE = tf.data.experimental.AUTOTUNE

args_dict = vars(args)
config = dotdict(args_dict)
config.label = not config.no_label


print('Config:', config)

#########################################################
# Read Data
#########################################################
start = time.time()
x_train_, y_train_, x_test_, y_test_ = read_dataset(args.dataset)
print('Training time: {:.2f}'.format(time.time()-start))

start = time.time()
x_train1, y_train1, _, _ = split_dataset(x_train_, y_train_, digits_ind, num_data1)
print('Training time: {:.2f}'.format(time.time()-start))

start = time.time()
x_test1, y_test1, x_test2, y_test2 = split_dataset(x_test_, y_test_, digits_ind, num_data2)
print('Training time: {:.2f}'.format(time.time()-start))

if not load_model:
    start = time.time()
    x_train, y_train, z_train = data2speckles(x_train1, y_train1, im_size, TM_ind,sig,s,norm_type)
    print('Training time: {:.2f}'.format(time.time()-start))

    train_dataset = tf.data.Dataset.from_tensor_slices((x_train, y_train, z_train))

    config.epoch_step = x_train.shape[0] / batch_size
    config.training_steps = config.epoch_step * num_epochs
    print(config.epoch_step)

    train_dataset = train_dataset.repeat().batch(BATCH_SIZE).prefetch(buffer_size=tf.data.experimental.AUTOTUNE)

    start = time.time()
    x_test, y_test, z_test = data2speckles(x_test1, y_test1, im_size, [TM_ind[0]],sig,s,shuffling=False)
    print('Training time: {:.2f}'.format(time.time()-start))

    test_dataset = tf.data.Dataset.from_tensor_slices((x_test, y_test, z_test))
    test_dataset = test_dataset.batch(BATCH_SIZE).prefetch(buffer_size=tf.data.experimental.AUTOTUNE)

config.w_recon = 50
config.w_metric = 50
config.w_categ = 200
config.w_gauss = 1

name_save = './FINAL_PAPER_CONV2DTRANSPOSE/MMF_FINAL'+'_w_recon='+str(config.w_recon)+'_w_metric='+str(config.w_metric)+'_w_cat='+str(config.w_categ)+'_w_kl='+str(config.w_gauss)+'_im='+str(num_data1)+'_classes='+str(num_digits)+'_TM='+str(num_TM)+'_epoch='+str(num_epochs)+'_latent='+str(latent_dim)+'_norm_type='+norm_type+'_s='+str(s)+'_sig='+str(sig)+'_metric='+metric_loss
config.name_save = name_save
                        
optimizer = tf.compat.v1.train.AdamOptimizer(config.learning_rate)
model = GMVae(global_latent_dims=config.global_latent_dims, y_size=config.y_size)
model(tf.zeros([8, 4096]),training=True)
model.summary()
if not load_model:
    t0 = time.time()
    trainer.train_local_global_autoencoder(model, optimizer, train_dataset, test_dataset, config=config)
    t1 = time.time() - t0
    print(int(t1))
    print(int(t1/60))
    print(int(t1/3600))

    model.save_weights(name_save+'.h5')                        
else:
    model.load_weights(name_save+'.h5')
    print("LOAD MODEL!")

# train_data, train_labels, train_z, val_data, val_labels, val_z = partition_train_val(x_train, y_train, z_train, 0.9, num_digits)

#=============== test real data ===========================
def readLabview(filepath):
    arraySize = np.fromfile(filepath, dtype='>u4',count=2)
    return(np.fromfile(filepath, dtype='>d', offset=8).reshape(arraySize))

FMNIST_images = loadmat('FMNIST_test_64.mat')
z1 = FMNIST_images['x_FMNIST'].reshape((20, -1)).astype(np.float32)
y1 = y_test2[:20].astype(np.int32)

TM_ind_test = np.array([0,10,20,30,40,50,60,70,80,90,100])
for TM_i, TM_ind_test_i in enumerate(TM_ind_test):
    print('TM = ',TM_ind_test_i)
    start = time.time()
    # x_test, y_test, z_test = data2speckles(x_test1, y_test1, im_size, [TM_ind_test_i],sig,s,shuffling=False)
    x_test, y_test, z_test = data2speckles(x_test_, y_test_, im_size, [TM_ind_test_i],sig,s,shuffling=False)
    print('Training time: {:.2f}'.format(time.time()-start))

    name_save = './FINAL_PAPER_CONV2DTRANSPOSE/results_new/MMF'+'_w_recon='+str(config.w_recon)+'_w_metric='+str(config.w_metric)+'_w_cat='+str(config.w_categ)+'_w_kl='+str(config.w_gauss)+'_im='+str(num_data1)+'_classes='+str(num_digits)+'_TM='+str(num_TM)+'_epoch='+str(num_epochs)+'_latent='+str(latent_dim)+'_norm_type='+norm_type+'_s='+str(s)+'_sig='+str(sig)+'_metric='+metric_loss
    name = name_save+'_TM='+str(TM_ind_test_i).zfill(2) #+'_TEST'+str(ss)

    #=============== test sim ===========================
    num_img = 1000
    recon_full = np.empty((0,im_size*im_size))
    predicted_labels_full = np.empty((0,))
    z_x_full = np.empty((0,latent_dim))
    z_mean_x_full = np.empty((0,latent_dim))
    for i in range(len(x_test)//num_img):  
        print(i)                  
        z_x, z_mean_x, z_sig_x, y, y_logits, z_prior_mean, z_prior_sig = model.encode(x_test[i*num_img:i*num_img+num_img])
        zx_tmp = tf.make_ndarray(tf.make_tensor_proto(z_x))
        z_x_full = np.append(z_x_full,zx_tmp,axis=0)
        zx_mean_tmp = tf.make_ndarray(tf.make_tensor_proto(z_mean_x))
        z_mean_x_full = np.append(z_mean_x_full,zx_mean_tmp,axis=0)        
        out, reconstructed2 = model.decode(z_mean_x)  
        x_recon_np2 = tf.make_ndarray(tf.make_tensor_proto(reconstructed2))  
        recon_full = np.append(recon_full,x_recon_np2,axis=0)

        predicted_labels = tf.make_ndarray(tf.make_tensor_proto(tf.argmax(y_logits, axis=1)))
        predicted_labels_full = np.append(predicted_labels_full,predicted_labels)

    ave_psnr2 = plot_reconstruction(recon_full, z_test, y_test, num_digits, name+'_Recon_SNR=')              

    acc = accuracy_score(y_test, predicted_labels_full)
    plot_confusion_matrix(predicted_labels_full, y_test,name+'_Confusion_acc='+str(round(acc,2))+'.png')

    #=============== test real data ===========================
    if (TM_ind_test_i == 0) | (TM_ind_test_i == 20) | (TM_ind_test_i == 50) | (TM_ind_test_i == 70) | (TM_ind_test_i == 100):
    # if False:
        start = time.time()
        test_image_org, y, z = data2speckles(z1, y1, im_size, [TM_ind_test_i],sig,s,norm_type,shuffling=False)
        print('Training time: {:.2f}'.format(time.time()-start))

        W_test = readLabview('/home/aa587/codes/VAE/Python/MMF_expirements/Data/Compound_Bend_Raster/'+str(TM_ind_test_i).zfill(2)+'/W.dat').astype("float32")
        W_test = np.sum(W_test[:,27:32],axis=1)
        B_test = readLabview('/home/aa587/codes/VAE/Python/MMF_expirements/Data/Compound_Bend_Raster/'+str(TM_ind_test_i).zfill(2)+'/B.dat').astype("float32")
        B_test = np.sum(B_test[:,27:32],axis=1)

        test_image = np.zeros((20, 4096))
        for i in range(20):
            data_ = readLabview('/home/aa587/codes/VAE/Python/MMF_expirements/Data/Compound_Bend_Raster/'+str(TM_ind_test_i).zfill(2)+'/F'+str(i+1)+'.dat')
            test_image[i] = np.sum(data_[:,27:32],axis=1) #try max
            test_image[i] = (test_image[i] - B_test) / (W_test-B_test)
            test_image[i] = test_image[i]/np.max(np.abs(test_image[i]))
        test_image = test_image.astype(np.float32)

        test_image0 = np.zeros((20, 4096))
        for i in range(20):
            data_ = readLabview('/home/aa587/codes/VAE/Python/MMF_expirements/Data/Compound_Bend_Raster/'+str(TM_ind_test_i).zfill(2)+'/F'+str(i+1)+'.dat')
            test_image0[i] = np.sum(data_[:,27:32],axis=1) #try max
            test_image0[i] = test_image0[i]/np.max(np.abs(test_image0[i]))
        test_image0 = test_image0.astype(np.float32)
    
        z_x, z_mean_x, z_sig_x, y, y_logits, z_prior_mean, z_prior_sig = model.encode(test_image_org)
        out, reconstructed2 = model.decode(z_mean_x)
        recon_test_org = tf.make_ndarray(tf.make_tensor_proto(reconstructed2))
        ave_psnr2 = plot_reconstruction_realdata(test_image_org,recon_test_org,z,name+'_Recon_real_org_SNR=')

        z_x, z_mean_x, z_sig_x, y, y_logits, z_prior_mean, z_prior_sig = model.encode(test_image)
        out, reconstructed2 = model.decode(z_mean_x)
        recon_test = tf.make_ndarray(tf.make_tensor_proto(reconstructed2))
        ave_psnr2 = plot_reconstruction_realdata(test_image,recon_test,z,name+'_Recon_real_SNR=')

        z_x, z_mean_x, z_sig_x, y, y_logits, z_prior_mean, z_prior_sig = model.encode(test_image0)
        out, reconstructed2 = model.decode(z_mean_x)
        recon_test0 = tf.make_ndarray(tf.make_tensor_proto(reconstructed2))
        ave_psnr2 = plot_reconstruction_realdata(test_image0,recon_test0,z,name+'_Recon_real0_SNR=')

        hkl.dump([test_image_org,recon_test_org,test_image,recon_test,test_image0,recon_test0,x_test,y_test,z_test,z_x_full,z_mean_x_full,recon_full,predicted_labels_full,acc], name)
    else:
        hkl.dump([x_test,y_test,z_test,z_x_full,z_mean_x_full,recon_full,predicted_labels_full,acc], name)

print("Done!")