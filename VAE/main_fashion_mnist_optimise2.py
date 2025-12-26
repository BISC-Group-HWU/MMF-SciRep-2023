# autopep8 -i main_mnist.py
'''

optimise3:
MMF1: kernel_size = 5
MMF2: kernel_size = 2
MMF3: filters = 64
MMF4: remove the last dense layer
MMF5: add one conv before encoder - keep it
MMF6: latent = 512



optimise2:
MMF1 just plain normalised images with noise added after normalisation 0.01, 0.015, 0.02, 0.05, 0.1 - best=0.015
MMF2 just cos images with noise added after normalisation 0, 0.015, 0.01 - best=0.015, cos=0.01
MMF3 just B with noise added after normalisation 0.01, 0.015, 0.02 - best=0.015 , s=10
MMF4 just BW with noise added after normalisation 0.01, 0.015, 0.02 - best=0.015 , s=10
MMF5: BW+COS+NONE
MMF6: BW+COS
MMF8: COS+NONE
MMF9: BW2
MMF7: BW+NONE
MMF71: BW+NONE sig=0.015 (BW), sig=0.02 (NONE)
MMF72: BW+NONE sig=0.02 (BW), sig=0.015 (NONE)

Optimise:
MMF3 just plain normalised images with noise 10k - this is better
MMF4 just plain normalised images with noise 20k
MMF5 just plain normalised images with noise 5k
MMF6 just plain normalised images with noise added after normalisation 0.1
MMF7 just plain normalised images with noise added after normalisation 0.5
MMF8 just plain normalised images with noise added after normalisation 0.01

'''

# %%

import numpy as np

im_size = 64
num_data1 = 6000
num_data2 = 1000
digits_ind = np.array([0, 1, 3, 4, 5, 6, 7, 9])
num_digits = len(digits_ind)

TM_ind = np.array([00])
# TM_ind = np.array([0,10,30,40,60,80,90,100])
# TM_ind = np.array([50])
num_TM = len(TM_ind)
TM_ind_test = np.array([00])

learn_type = 'supervised'
latent_dim = 1024
num_steps = 150000
batch_size = 100
load_model = 0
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
import tkinter
import matplotlib
from scipy.io import loadmat
matplotlib.use('TkAgg')
from metric_loss_ops import *
from sklearn.metrics import accuracy_score
import time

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
parser.add_argument('--training_steps', type=int, nargs='?', default=num_steps)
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

start = time.time()
x_train, y_train, z_train = data2speckles(x_train1, y_train1, im_size, TM_ind,sig,s,norm_type)
print('Training time: {:.2f}'.format(time.time()-start))

# plt.imshow(z_train[1].reshape(64,64))
# plt.colorbar()
# plt.show()

# train_data, train_labels, train_z, val_data, val_labels, val_z = partition_train_val(x_train, y_train, z_train, 0.9, num_digits)

start = time.time()
x_test, y_test, z_test = data2speckles(x_test1, y_test1, im_size, TM_ind_test,sig,s,norm_type)
print('Training time: {:.2f}'.format(time.time()-start))

print(x_train.shape[0])

train_dataset = tf.data.Dataset.from_tensor_slices((x_train, y_train, z_train))
test_dataset = tf.data.Dataset.from_tensor_slices((x_test, y_test, z_test))

config.epoch_step = x_train.shape[0] / batch_size
print(config.epoch_step)

# augmentor = Augmentator(type=config.augmentation, size=config.patch_size)
# x_train, y_train1, z_train, x_test, y_test1, z_test, train_dataset, test_dataset,
#  input_shape = data.get_dataset(dataset=args.dataset, get_label=config.label)
# train_dataset = train_dataset.shuffle(1000).repeat().map(lambda x, y: (augmentor.augment(x), y), num_parallel_calls=8).batch(BATCH_SIZE).prefetch(buffer_size=tf.data.experimental.AUTOTUNE)
# test_dataset = test_dataset.map(lambda x, y: (augmentor.augment(x), y), num_parallel_calls=8).batch(BATCH_SIZE).prefetch(buffer_size=tf.data.experimental.AUTOTUNE)

train_dataset = train_dataset.repeat().batch(BATCH_SIZE).prefetch(buffer_size=tf.data.experimental.AUTOTUNE)
test_dataset = test_dataset.batch(BATCH_SIZE).prefetch(buffer_size=tf.data.experimental.AUTOTUNE)

#=============== test real data ===========================
def readLabview(filepath):
    arraySize = np.fromfile(filepath, dtype='>u4',count=2)
    return(np.fromfile(filepath, dtype='>d', offset=8).reshape(arraySize))

FMNIST_images = loadmat('/home/aa587/codes/VAE/Python/MMF_expirements/compound_bend/GMVAE-MMF-real-conv-2/tensorflow/FMNIST_test_64.mat')
z1 = FMNIST_images['x_FMNIST'].reshape((20, -1)).astype(np.float32)
y1 = y_test2[:20].astype(np.int32)

start = time.time()
test_image_org, y, z = data2speckles(z1, y1, im_size, TM_ind_test,sig,s,norm_type,shuffling=False)
print('Training time: {:.2f}'.format(time.time()-start))

W_test = readLabview('/home/aa587/codes/VAE/Python/MMF_expirements/Data/Compound_Bend_Raster/'+str(TM_ind_test[0]).zfill(2)+'/W.dat').astype("float32")
W_test = np.sum(W_test[:,27:32],axis=1)
B_test = readLabview('/home/aa587/codes/VAE/Python/MMF_expirements/Data/Compound_Bend_Raster/'+str(TM_ind_test[0]).zfill(2)+'/B.dat').astype("float32")
B_test = np.sum(B_test[:,27:32],axis=1)

test_image = np.zeros((20, 4096))
for i in range(20):
    data_ = readLabview('/home/aa587/codes/VAE/Python/MMF_expirements/Data/Compound_Bend_Raster/'+str(TM_ind_test[0]).zfill(2)+'/F'+str(i+1)+'.dat')
    test_image[i] = np.sum(data_[:,27:32],axis=1) #try max
    test_image[i] = (test_image[i] - B_test) / (W_test-B_test)
    # if norm_type=='BW':
    #     test_image[i] = (test_image[i] - B_test) / (W_test-B_test)
    # if norm_type=='B':
    #     test_image[i] = test_image[i] - B_test
    test_image[i] = test_image[i]/np.max(np.abs(test_image[i]))
test_image = test_image.astype(np.float32)

test_image1 = np.zeros((20, 4096))
for i in range(20):
    data_ = readLabview('/home/aa587/codes/VAE/Python/MMF_expirements/Data/Compound_Bend_Raster/'+str(TM_ind_test[0]).zfill(2)+'/F'+str(i+1)+'.dat')
    test_image1[i] = np.sum(data_[:,27:32],axis=1) #try max
    test_image1[i] = test_image1[i]/np.max(np.abs(test_image1[i]))
test_image1 = test_image1.astype(np.float32)

def readLabview_video(filepath):
    arraySize = np.fromfile(filepath, dtype='>u4',count=2)
    return(np.fromfile(filepath, dtype='>i2', offset=8, 
                       count=np.prod(arraySize)).reshape(arraySize))

# # try changing W and B for the videos: like using 0 or 50 or average of B and W for all TMs
# def create_video_data(data_):
#     test_video = np.zeros((len(data_), 4096))
#     for i in range(len(data_)):
#         test_video[i] = data_[i]
#         test_video[i] = (test_video[i] - B_test) / (W_test-B_test)
#         # if norm_type=='BW':
#         #     test_video[i] = (test_video[i] - B_test) / (W_test-B_test)
#         # if norm_type=='B':
#         #     test_video[i] = test_video[i] - B_test
#         test_video[i] = test_video[i]/np.max(np.abs(test_video[i]))
#     test_video = test_video.astype(np.float32)
#     return test_video

# data_ = readLabview_video('/home/aa587/codes/VAE/Python/MMF_expirements/Data/Compound_Bend_Raster/Video/F1a.dat')
# data_ = data_.reshape((-1,4096,36))
# data_ = np.sum(data_[:,:,27:32],axis=2)

# test_video_f5 = create_video_data(data_)
# y_video_f5 = y_test2[:len(data_)]
# y_video_f5 = y_video_f5.astype(np.int32)

# data_ = readLabview_video('/home/aa587/codes/VAE/Python/MMF_expirements/Data/Compound_Bend_Raster/Video/F1b.dat')
# data_ = data_.reshape((-1,4096,36))
# data_ = np.sum(data_[:,:,27:32],axis=2)

# test_video_f6 = create_video_data(data_)
# y_video_f6 = y_test2[:len(data_)]
# y_video_f6 = y_video_f6.astype(np.int32)

# %%
# recon_w = [100]
# kl_w = [1]
# metric_w = [50]
# cat_w = [100]

recon_w = [10,50,100,200]
kl_w = [1,10]
metric_w = [10,50,100,200]
cat_w = [10,50,100,200]

for  ss in range(0,1):
    print(ss)

    for mm, recon_w_i in enumerate(recon_w):
        print (mm,recon_w_i)
        config.w_recon = recon_w_i
        for ll, metric_w_i in enumerate(metric_w):
            print (ll,metric_w_i)
            config.w_metric = metric_w_i       
            for nn, cat_w_i in enumerate(cat_w):
                print (nn,cat_w_i)
                config.w_categ = cat_w_i
                for kk, kl_w_i in enumerate(kl_w):
                    print (kk,kl_w_i)
                    config.w_gauss = kl_w_i
                
                    # if (not((nn==0) & (mm==0) & (kk==0))):

                    name = './optimise4/MMF'+'_w_recon='+str(recon_w_i)+'_w_metric='+str(metric_w_i)+'_w_cat='+str(cat_w_i)+'_w_kl='+str(kl_w_i)+'_im='+str(num_data1)+'_classes='+str(num_digits)+'_TM='+str(num_TM)+'_epoch='+str(config.epoch_step)+'_latent='+str(latent_dim)+'_norm_type='+norm_type+'_s='+str(s)+'_sig='+str(sig)+'_metric='+metric_loss+'_TM='+str(TM_ind_test[0]).zfill(2)+'_TEST'+str(ss)

                    # Train Model
                    # lr_schedule = tf.optimizers.schedules.ExponentialDecay(config.learning_rate,decay_steps=num_steps,decay_rate=0.5,staircase=True)
                    # optimizer = tf.keras.optimizers.Adam(learning_rate=lr_schedule)
                    
                    optimizer = tf.compat.v1.train.AdamOptimizer(config.learning_rate)
                    model = GMVae(global_latent_dims=config.global_latent_dims, y_size=config.y_size)
                    model(tf.zeros([8, x_train.shape[1]]),training=True)  # CHANGE HERE
                    model.summary()
                    if not load_model:
                        trainer.train_local_global_autoencoder(model, optimizer, train_dataset, test_dataset, config=config)
                    else:
                        model.load_weights('models/gmvae_MMF_560.0_acc=86.5.h5')

                    #=============== test real ===========================
                    z_x, z_mean_x, z_sig_x, y, y_logits, z_prior_mean, z_prior_sig = model.encode(test_image_org)
                    # out, reconstructed1 = model.decode(z_x)
                    out, reconstructed2 = model.decode(z_mean_x)
                    # x_recon_np1 = tf.make_ndarray(tf.make_tensor_proto(reconstructed1))
                    x_recon_np2 = tf.make_ndarray(tf.make_tensor_proto(reconstructed2))
                    # ave_psnr1 = plot_reconstruction_realdata(test_image_org,x_recon_np1,z,name+'_Recon_real_org1_SNR=')
                    ave_psnr2 = plot_reconstruction_realdata(test_image_org,x_recon_np2,z,name+'_Recon_real_org2_SNR=')

                    z_x, z_mean_x, z_sig_x, y, y_logits, z_prior_mean, z_prior_sig = model.encode(test_image)
                    # out, reconstructed1 = model.decode(z_x)
                    out, reconstructed2 = model.decode(z_mean_x)
                    # x_recon_np1 = tf.make_ndarray(tf.make_tensor_proto(reconstructed1))
                    x_recon_np2 = tf.make_ndarray(tf.make_tensor_proto(reconstructed2))
                    # ave_psnr1 = plot_reconstruction_realdata(test_image,x_recon_np1,z,name+'_Recon_real1_SNR=')
                    ave_psnr2 = plot_reconstruction_realdata(test_image,x_recon_np2,z,name+'_Recon_real2_SNR=')

                    z_x, z_mean_x, z_sig_x, y, y_logits, z_prior_mean, z_prior_sig = model.encode(test_image1)
                    out, reconstructed2 = model.decode(z_mean_x)
                    x_recon_np2 = tf.make_ndarray(tf.make_tensor_proto(reconstructed2))
                    ave_psnr2 = plot_reconstruction_realdata(test_image,x_recon_np2,z,name+'_Recon_real0_SNR=')
  
                    #=============== test sim ===========================
                    num_img = 1000
                    recon_full = np.empty((0,im_size*im_size))
                    predicted_labels_full = np.empty((0,))
                    for i in range(len(x_test)//num_img):  
                        print(i)                  
                        z_x, z_mean_x, z_sig_x, y, y_logits, z_prior_mean, z_prior_sig = model.encode(x_test[i*num_img:i*num_img+num_img])
                        # out, reconstructed1 = model.decode(z_x)
                        # x_recon_np1 = tf.make_ndarray(tf.make_tensor_proto(reconstructed1))
                        out, reconstructed2 = model.decode(z_mean_x)  
                        x_recon_np2 = tf.make_ndarray(tf.make_tensor_proto(reconstructed2))  
                        recon_full = np.append(recon_full,x_recon_np2,axis=0)

                        predicted_labels = tf.make_ndarray(tf.make_tensor_proto(tf.argmax(y_logits, axis=1)))
                        predicted_labels_full = np.append(predicted_labels_full,predicted_labels)

                    # ave_psnr1 = plot_reconstruction(x_recon_np1, z_test, y_test, num_digits, name+'_Recon1_SNR=')
                    ave_psnr2 = plot_reconstruction(np.vstack(recon_full), z_test, y_test, num_digits, name+'_Recon2_SNR=')              

                    acc = accuracy_score(y_test, predicted_labels_full)
                    plot_confusion_matrix(predicted_labels_full, y_test,name+'_Confusion_acc='+str(round(acc,2))+'.png')

                    #=============== test video ===========================
                    # z_x, z_mean_x, z_sig_x, y, y_logits, z_prior_mean, z_prior_sig = model.encode(test_video_f5)
                    # # out, reconstructed1 = model.decode(z_x)
                    # out, reconstructed2 = model.decode(z_mean_x)
                    # # x_recon_np1 = tf.make_ndarray(tf.make_tensor_proto(reconstructed1))
                    # x_recon_np2 = tf.make_ndarray(tf.make_tensor_proto(reconstructed2))
                    # # ave_psnr1 = plot_reconstruction_realdata(test_video_f5,x_recon_np1,z,name+'_Recon_video1_F5_SNR=')
                    # ave_psnr2 = plot_reconstruction_realdata(test_video_f5,x_recon_np2,z,name+'_Recon_video2_F5_SNR=')
                    # y_f5 = test_video_f5
                    # # x_f5 = x_recon_np1
                    # x_f5_mean = x_recon_np2

                    # z_x, z_mean_x, z_sig_x, y, y_logits, z_prior_mean, z_prior_sig = model.encode(test_video_f6)
                    # # out, reconstructed1 = model.decode(z_x)
                    # out, reconstructed2 = model.decode(z_mean_x)
                    # # x_recon_np1 = tf.make_ndarray(tf.make_tensor_proto(reconstructed1))
                    # x_recon_np2 = tf.make_ndarray(tf.make_tensor_proto(reconstructed2))
                    # # ave_psnr1 = plot_reconstruction_realdata(test_video_f6,x_recon_np1,z,name+'_Recon_video1_F6_SNR=')
                    # ave_psnr2 = plot_reconstruction_realdata(test_video_f6,x_recon_np2,z,name+'_Recon_video2_F6_SNR=')
                    # y_f6 = test_video_f6
                    # # x_f6 = x_recon_np1
                    # x_f6_mean = x_recon_np2

                    # # mdic = {"y_f5": y_f5, "x_f5": x_f5, "x_f5_mean": x_f5_mean, "y_f6": y_f6, "x_f6": x_f6, "x_f6_mean": x_f6_mean}
                    # # savemat(name+"_videos.mat", mdic)


print("Done!")