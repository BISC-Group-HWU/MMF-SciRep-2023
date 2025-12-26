"""
---------------------------------------------------------------------
-- Author: Abdullah Abdulaziz
---------------------------------------------------------------------

Util functions for videos

"""

import numpy as np
import tensorflow as tf
from utils.plots import *
from scipy.io import loadmat, savemat

def readLabview(filepath):
    arraySize = np.fromfile(filepath, dtype='>u4',count=2)
    return(np.fromfile(filepath, dtype='>d', offset=8).reshape(arraySize))

def readLabview_video(filepath):
    arraySize = np.fromfile(filepath, dtype='>u4',count=2)
    return(np.fromfile(filepath, dtype='>i2', offset=8, 
                       count=np.prod(arraySize)).reshape(arraySize))

def create_video_data(data_,TM_ind_test,normalise=False):
    if TM_ind_test[0] == 150.0:
        BW = loadmat('/home/aa587/codes/VAE/Python/MMF_expirements/Data/Compound_Bend_Raster/BW_average.mat')
        W_test_video = BW['W']
        B_test_video = BW['B']
    else:
        W_test_video = readLabview('/home/aa587/codes/VAE/Python/MMF_expirements/Data/Compound_Bend_Raster/'+str(TM_ind_test[0]).zfill(2)+'/W.dat').astype("float32")
        W_test_video = np.sum(W_test_video[:,27:32],axis=1)
        B_test_video = readLabview('/home/aa587/codes/VAE/Python/MMF_expirements/Data/Compound_Bend_Raster/'+str(TM_ind_test[0]).zfill(2)+'/B.dat').astype("float32")
        B_test_video = np.sum(B_test_video[:,27:32],axis=1)
    test_video = np.zeros((len(data_), 4096))
    for i in range(len(data_)):
        test_video[i] = data_[i]
        if normalise:
            test_video[i] = (test_video[i] - B_test_video) / (W_test_video-B_test_video)
        test_video[i] = test_video[i]/np.max(np.abs(test_video[i]))
    test_video = test_video.astype(np.float32)
    return test_video

def get_video_data(name,TM_ind_test,normalise=False):
    data_ = readLabview_video('/home/aa587/codes/VAE/Python/MMF_expirements/Data/Compound_Bend_Raster/Video/'+name+'.dat')
    data_ = data_.reshape((-1,4096,36))
    data_ = np.sum(data_[:,:,27:32],axis=2)
    test_video_f1a = create_video_data(data_,TM_ind_test,normalise)
    return test_video_f1a

def construct_video(model,test_video_f1a,z,name):
    z_x, z_mean_x, z_sig_x, y, y_logits, z_prior_mean, z_prior_sig = model.encode(test_video_f1a)
    out, reconstructed2 = model.decode(z_mean_x)
    x_recon_np2 = tf.make_ndarray(tf.make_tensor_proto(reconstructed2))
    ave_psnr2 = plot_reconstruction_video(test_video_f1a,x_recon_np2,z,name)
    print(ave_psnr2)
    return x_recon_np2

def plot_videos(model,TM_ind_test,name,name_video1,i,name_video2):
    FMNIST_images = loadmat('/home/aa587/codes/VAE/Python/MMF_expirements/compound_bend/GMVAE-MMF-real-conv-2/tensorflow/FMNIST_test_64.mat')
    z = FMNIST_images['x_FMNIST']
    im_orig = z[i-1].reshape((-1))
    name_video = name_video1+str(i)+name_video2
    normalise=False
    test_video0 = get_video_data(name_video,TM_ind_test,normalise)
    name_im_save = name+'_'+name_video+'_normalise='+str(normalise)+'_SNR='
    x_recon_a0 = construct_video(model,test_video0,im_orig,name_im_save)
    normalise=True
    test_video = get_video_data(name_video,TM_ind_test,normalise)
    name_im_save = name+'_'+name_video+'_normalise='+str(normalise)+'_SNR='
    x_recon_a = construct_video(model,test_video,im_orig,name_im_save)
    return test_video0, x_recon_a0, test_video, x_recon_a


def plot_videos_simple(model,TM_ind_test,name,name_video1,i):
    FMNIST_images = loadmat('/home/aa587/codes/VAE/Python/MMF_expirements/compound_bend/GMVAE-MMF-real-conv-2/tensorflow/FMNIST_test_64.mat')
    z = FMNIST_images['x_FMNIST']
    im_orig = z[i-1].reshape((-1))
    name_video = name_video1+str(i)+'a'
    normalise=False
    test_video = get_video_data(name_video,TM_ind_test,normalise)
    name_im_save = name+'_'+name_video+'_normalise='+str(normalise)+'_SNR='
    construct_video(model,test_video,im_orig,name_im_save)
    normalise=True
    test_video = get_video_data(name_video,TM_ind_test,normalise)
    name_im_save = name+'_'+name_video+'_normalise='+str(normalise)+'_SNR='
    construct_video(model,test_video,im_orig,name_im_save)
