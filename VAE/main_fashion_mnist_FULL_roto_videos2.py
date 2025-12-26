# autopep8 -i main_mnist.py
'''
Author: Abdullah Abdulaziz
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
# TM_ind = np.array([10,30,50,70,100])
TM_ind = np.array([50,70,80,90,100])

num_TM = len(TM_ind)

TM_ind_test = np.array([100])

learn_type = 'supervised'
latent_dim = 1024
num_epochs = 300
# num_steps = 150000
batch_size = 100
sig = 0.05 #0.015 #10000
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
from utils.partition_NEW2 import *
from utils.plots import *
from utils.video_utils import *
from scipy.io import loadmat, savemat

from matplotlib import pyplot as plt
import tkinter
import matplotlib
from scipy.io import loadmat
# matplotlib.use('TkAgg')
from metric_loss_ops import *
from sklearn.metrics import accuracy_score
import time

# os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'

# os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
os.environ["CUDA_VISIBLE_DEVICES"] = "1"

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
	x_train, y_train, z_train = data2speckles(x_train1, y_train1, im_size, TM_ind,sig,s,norm_none=True,norm_bw=True,norm_cos=False, roto_gen=True,num_clean=2000)
	print('Training time: {:.2f}'.format(time.time()-start))

	train_dataset = tf.data.Dataset.from_tensor_slices((x_train, y_train, z_train))
	train_dataset = train_dataset.repeat().batch(BATCH_SIZE).prefetch(buffer_size=tf.data.experimental.AUTOTUNE)

	start = time.time()
	x_test, y_test, z_test = data2speckles(x_test1, y_test1, im_size, TM_ind_test,sig,s,norm_none=True,norm_bw=True,norm_cos=False , roto_gen=True,num_clean=2000)
	print('Training time: {:.2f}'.format(time.time()-start))

	test_dataset = tf.data.Dataset.from_tensor_slices((x_test, y_test, z_test))
	test_dataset = test_dataset.batch(BATCH_SIZE).prefetch(buffer_size=tf.data.experimental.AUTOTUNE)

	config.epoch_step = x_train.shape[0] / batch_size
	config.training_steps = config.epoch_step * num_epochs
	print(config.epoch_step)
else:
    config.epoch_step = 4800.0

# train_data, train_labels, train_z, val_data, val_labels, val_z = partition_train_val(x_train, y_train, z_train, 0.9, num_digits)

# augmentor = Augmentator(type=config.augmentation, size=config.patch_size)
# x_train, y_train1, z_train, x_test, y_test1, z_test, train_dataset, test_dataset,
#  input_shape = data.get_dataset(dataset=args.dataset, get_label=config.label)
# train_dataset = train_dataset.shuffle(1000).repeat().map(lambda x, y: (augmentor.augment(x), y), num_parallel_calls=8).batch(BATCH_SIZE).prefetch(buffer_size=tf.data.experimental.AUTOTUNE)
# test_dataset = test_dataset.map(lambda x, y: (augmentor.augment(x), y), num_parallel_calls=8).batch(BATCH_SIZE).prefetch(buffer_size=tf.data.experimental.AUTOTUNE)

# %%
# config.w_recon = 50
# config.w_metric = 50
# config.w_categ = 200
# config.w_gauss = 1

config.w_recon = 200
config.w_metric = 200
config.w_categ = 200
config.w_gauss = 1

# name_save = './videos/MMF_FINAL'+'_w_recon='+str(config.w_recon)+'_w_metric='+str(config.w_metric)+'_w_cat='+str(config.w_categ)+'_w_kl='+str(config.w_gauss)+'_im='+str(num_data1)+'_classes='+str(num_digits)+'_TM='+str(num_TM)+'_epoch='+str(config.epoch_step)+'_latent='+str(latent_dim)+'_norm_type='+norm_type+'_s='+str(s)+'_sig='+str(sig)+'_metric='+metric_loss
name_save = './videos_final/MMF_FINAL_roto=45_clean=2000_trans=5'+'_w_recon='+str(config.w_recon)+'_w_metric='+str(config.w_metric)+'_w_cat='+str(config.w_categ)+'_w_kl='+str(config.w_gauss)+'_im='+str(num_data1)+'_classes='+str(num_digits)+'_TM='+str(num_TM)+'_epoch='+str(num_epochs)+'_latent='+str(latent_dim)+'_norm_type='+norm_type+'_s='+str(s)+'_sig='+str(sig)+'_metric='+metric_loss

optimizer = tf.compat.v1.train.AdamOptimizer(config.learning_rate)
model = GMVae(global_latent_dims=config.global_latent_dims, y_size=config.y_size)
model(tf.zeros([8, im_size*im_size]),training=True)
model.summary()
if not load_model:
        trainer.train_local_global_autoencoder(model, optimizer, train_dataset, test_dataset, config=config)
        model.save_weights(name_save+'.h5')                        
else:
	model.load_weights(name_save+'.h5')
	print("LOAD MODEL!")

#=============== test video ===========================
# name_save = './videos_final/MMF_FINAL'+'_w_recon='+str(config.w_recon)+'_w_metric='+str(config.w_metric)+'_w_cat='+str(config.w_categ)+'_w_kl='+str(config.w_gauss)+'_im='+str(num_data1)+'_classes='+str(num_digits)+'_TM='+str(num_TM)+'_epoch='+str(config.epoch_step)+'_latent='+str(latent_dim)+'_norm_type='+norm_type+'_s='+str(s)+'_sig='+str(sig)+'_metric='+metric_loss

TM_ind_test = np.array([100])
name = name_save+'_TM='+str(TM_ind_test[0]).zfill(2)
y0_f1_100, x0_f1_100, y_f1_100, x_f1_100 = plot_videos(model,TM_ind_test,name,'F',1,'a')
y0_f7_100, x0_f7_100, y_f7_100, x_f7_100 = plot_videos(model,TM_ind_test,name,'F',7,'a')
y0_f12_100, x0_f12_100, y_f12_100, x_f12_100 = plot_videos(model,TM_ind_test,name,'F',12,'a')

TM_ind_test = np.array([50])
name = name_save+'_TM='+str(TM_ind_test[0]).zfill(2)
y0_f1_50, x0_f1_50, y_f1_50, x_f1_50 = plot_videos(model,TM_ind_test,name,'F',1,'a')
y0_f7_50, x0_f7_50, y_f7_50, x_f7_50 = plot_videos(model,TM_ind_test,name,'F',7,'a')
y0_f12_50, x0_f12_50, y_f12_50, x_f12_50 = plot_videos(model,TM_ind_test,name,'F',12,'a')

TM_ind_test = np.array([150])
name = name_save+'_TM='+str(TM_ind_test[0]).zfill(2)
y0_f1_150, x0_f1_150, y_f1_150, x_f1_150 = plot_videos(model,TM_ind_test,name,'F',1,'a')
y0_f7_150, x0_f7_150, y_f7_150, x_f7_150 = plot_videos(model,TM_ind_test,name,'F',7,'a')
y0_f12_150, x0_f12_150, y_f12_150, x_f12_150 = plot_videos(model,TM_ind_test,name,'F',12,'a')

mdic = {"y0_f1_100": y0_f1_100, "x0_f1_100": x0_f1_100, "y_f1_100": y_f1_100, "x_f1_100": x_f1_100,
		"y0_f7_100": y0_f7_100, "x0_f7_100": x0_f7_100, "y_f7_100": y_f7_100, "x_f7_100": x_f7_100,
		"y0_f12_100": y0_f12_100, "x0_f12_100": x0_f12_100, "y_f12_100": y_f12_100, "x_f12_100": x_f12_100,
		"y0_f1_50": y0_f1_50, "x0_f1_50": x0_f1_50, "y_f1_50": y_f1_50, "x_f1_50": x_f1_50,
		"y0_f7_50": y0_f7_50, "x0_f7_50": x0_f7_50, "y_f7_50": y_f7_50, "x_f7_50": x_f7_50,
		"y0_f12_50": y0_f12_50, "x0_f12_50": x0_f12_50, "y_f12_50": y_f12_50, "x_f12_50": x_f12_50,
		"y0_f1_150": y0_f1_150, "x0_f1_150": x0_f1_150, "y_f1_150": y_f1_150, "x_f1_150": x_f1_150,
		"y0_f7_150": y0_f7_150, "x0_f7_150": x0_f7_150, "y_f7_150": y_f7_150, "x_f7_150": x_f7_150,
		"y0_f12_150": y0_f12_150, "x0_f12_150": x0_f12_150, "y_f12_150": y_f12_150, "x_f12_150": x_f12_150}
savemat(name_save+"_videos_a.mat", mdic)


TM_ind_test = np.array([100])
name = name_save+'_TM='+str(TM_ind_test[0]).zfill(2)
y0_f1_100, x0_f1_100, y_f1_100, x_f1_100 = plot_videos(model,TM_ind_test,name,'F',1,'b')
y0_f7_100, x0_f7_100, y_f7_100, x_f7_100 = plot_videos(model,TM_ind_test,name,'F',7,'b')
y0_f12_100, x0_f12_100, y_f12_100, x_f12_100 = plot_videos(model,TM_ind_test,name,'F',12,'b')

TM_ind_test = np.array([50])
name = name_save+'_TM='+str(TM_ind_test[0]).zfill(2)
y0_f1_50, x0_f1_50, y_f1_50, x_f1_50 = plot_videos(model,TM_ind_test,name,'F',1,'b')
y0_f7_50, x0_f7_50, y_f7_50, x_f7_50 = plot_videos(model,TM_ind_test,name,'F',7,'b')
y0_f12_50, x0_f12_50, y_f12_50, x_f12_50 = plot_videos(model,TM_ind_test,name,'F',12,'b')

TM_ind_test = np.array([150])
name = name_save+'_TM='+str(TM_ind_test[0]).zfill(2)
y0_f1_150, x0_f1_150, y_f1_150, x_f1_150 = plot_videos(model,TM_ind_test,name,'F',1,'b')
y0_f7_150, x0_f7_150, y_f7_150, x_f7_150 = plot_videos(model,TM_ind_test,name,'F',7,'b')
y0_f12_150, x0_f12_150, y_f12_150, x_f12_150 = plot_videos(model,TM_ind_test,name,'F',12,'b')

mdic = {"y0_f1_100": y0_f1_100, "x0_f1_100": x0_f1_100, "y_f1_100": y_f1_100, "x_f1_100": x_f1_100,
		"y0_f7_100": y0_f7_100, "x0_f7_100": x0_f7_100, "y_f7_100": y_f7_100, "x_f7_100": x_f7_100,
		"y0_f12_100": y0_f12_100, "x0_f12_100": x0_f12_100, "y_f12_100": y_f12_100, "x_f12_100": x_f12_100,
		"y0_f1_50": y0_f1_50, "x0_f1_50": x0_f1_50, "y_f1_50": y_f1_50, "x_f1_50": x_f1_50,
		"y0_f7_50": y0_f7_50, "x0_f7_50": x0_f7_50, "y_f7_50": y_f7_50, "x_f7_50": x_f7_50,
		"y0_f12_50": y0_f12_50, "x0_f12_50": x0_f12_50, "y_f12_50": y_f12_50, "x_f12_50": x_f12_50,
		"y0_f1_150": y0_f1_150, "x0_f1_150": x0_f1_150, "y_f1_150": y_f1_150, "x_f1_150": x_f1_150,
		"y0_f7_150": y0_f7_150, "x0_f7_150": x0_f7_150, "y_f7_150": y_f7_150, "x_f7_150": x_f7_150,
		"y0_f12_150": y0_f12_150, "x0_f12_150": x0_f12_150, "y_f12_150": y_f12_150, "x_f12_150": x_f12_150}
savemat(name_save+"_videos_b.mat", mdic)


TM_ind_test = np.array([100])
name = name_save+'_TM='+str(TM_ind_test[0]).zfill(2)
y0_f1_100, x0_f1_100, y_f1_100, x_f1_100 = plot_videos(model,TM_ind_test,name,'F',1,'c')
y0_f7_100, x0_f7_100, y_f7_100, x_f7_100 = plot_videos(model,TM_ind_test,name,'F',7,'c')
y0_f12_100, x0_f12_100, y_f12_100, x_f12_100 = plot_videos(model,TM_ind_test,name,'F',12,'c')

TM_ind_test = np.array([50])
name = name_save+'_TM='+str(TM_ind_test[0]).zfill(2)
y0_f1_50, x0_f1_50, y_f1_50, x_f1_50 = plot_videos(model,TM_ind_test,name,'F',1,'c')
y0_f7_50, x0_f7_50, y_f7_50, x_f7_50 = plot_videos(model,TM_ind_test,name,'F',7,'c')
y0_f12_50, x0_f12_50, y_f12_50, x_f12_50 = plot_videos(model,TM_ind_test,name,'F',12,'c')

TM_ind_test = np.array([150])
name = name_save+'_TM='+str(TM_ind_test[0]).zfill(2)
y0_f1_150, x0_f1_150, y_f1_150, x_f1_150 = plot_videos(model,TM_ind_test,name,'F',1,'c')
y0_f7_150, x0_f7_150, y_f7_150, x_f7_150 = plot_videos(model,TM_ind_test,name,'F',7,'c')
y0_f12_150, x0_f12_150, y_f12_150, x_f12_150 = plot_videos(model,TM_ind_test,name,'F',12,'c')

mdic = {"y0_f1_100": y0_f1_100, "x0_f1_100": x0_f1_100, "y_f1_100": y_f1_100, "x_f1_100": x_f1_100,
		"y0_f7_100": y0_f7_100, "x0_f7_100": x0_f7_100, "y_f7_100": y_f7_100, "x_f7_100": x_f7_100,
		"y0_f12_100": y0_f12_100, "x0_f12_100": x0_f12_100, "y_f12_100": y_f12_100, "x_f12_100": x_f12_100,
		"y0_f1_50": y0_f1_50, "x0_f1_50": x0_f1_50, "y_f1_50": y_f1_50, "x_f1_50": x_f1_50,
		"y0_f7_50": y0_f7_50, "x0_f7_50": x0_f7_50, "y_f7_50": y_f7_50, "x_f7_50": x_f7_50,
		"y0_f12_50": y0_f12_50, "x0_f12_50": x0_f12_50, "y_f12_50": y_f12_50, "x_f12_50": x_f12_50,
		"y0_f1_150": y0_f1_150, "x0_f1_150": x0_f1_150, "y_f1_150": y_f1_150, "x_f1_150": x_f1_150,
		"y0_f7_150": y0_f7_150, "x0_f7_150": x0_f7_150, "y_f7_150": y_f7_150, "x_f7_150": x_f7_150,
		"y0_f12_150": y0_f12_150, "x0_f12_150": x0_f12_150, "y_f12_150": y_f12_150, "x_f12_150": x_f12_150}
savemat(name_save+"_videos_c.mat", mdic)


print("Done!")