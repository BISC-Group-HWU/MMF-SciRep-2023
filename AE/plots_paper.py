"""
---------------------------------------------------------------------
-- Author: Abdullah Abdulaziz
---------------------------------------------------------------------

compound raster bend results - AE

"""

import numpy as np
from skimage.transform import resize
import tkinter
import matplotlib
import matplotlib.pyplot as plt
# matplotlib.use('TkAgg')
from sklearn.metrics import confusion_matrix
import time
from scipy.io.matlab.mio import loadmat, savemat
from sklearn.decomposition import PCA
# from utils.plots import *
from sklearn.manifold import TSNE
import sklearn
import os
import scikitplot as skplt
import hickle as hkl
from partition import *


os.environ["CUDA_VISIBLE_DEVICES"] = "0"

plot_images = 0
plot_confusion_MLP = 1

im_size = 64
num_data1 = 6000
num_data2 = 1000
digits_ind = np.array([0, 1, 3, 4, 5, 6, 7, 9])
num_digits = len(digits_ind)
train_proportion = 0.9
TM_ind = np.array([10,30,50,70,100])
num_TM = len(TM_ind)
num_epoch = 100
batch_size = 100
sig = 0.015 
s = 10
norm_type = 'BW+NONE'
TM_ind_test = 0

name = './FINAL/MMF_im='+str(num_data1)+'_classes='+str(num_digits)+'_TM='+str(num_TM)+'_epoch='+str(num_epoch)+'_norm_type='+norm_type+'_s='+str(s)+'_sig='+str(sig)+'_TM='+str(TM_ind_test).zfill(2)
save_path = './FINAL/plots/'
heat = 0

i_range = np.arange(0,20)

plt.rcParams.update({
  "font.family": "Helvetica"
})
#  "text.usetex": True,
 

# %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
#  Print images
# %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
def im_psnr(img1, img2, max_value=1):
    """"Calculating peak signal-to-noise ratio (PSNR) between two images."""
    mse = np.mean((np.array(img1, dtype=np.float32) -
                   np.array(img2, dtype=np.float32)) ** 2)
    if mse == 0:
        return 100
    return 20 * np.log10(max_value / (np.sqrt(mse)))

if plot_images:

        FMNIST_images = loadmat('FMNIST_test_64.mat')
        z = FMNIST_images['x_FMNIST'].reshape((20, -1)).astype(np.float32)

        test_image_org,recon_test_org,test_image,recon_test,test_image0,recon_test0,x_test,y_test,z_test,recon,x_train, y_train, z_train,recon_train = hkl.load(name)

        recon_test0 = recon_test0.reshape((20, -1)).astype(np.float32)
        recon_test = recon_test.reshape((20, -1)).astype(np.float32)

        ave_psnr0 = []
        ave_psnr = []
        for i, ii in enumerate(i_range):

            plt.figure()
            if heat:
                plt.imshow(z[ii].reshape((64,64)),vmin=0, vmax=1,cmap="gist_heat")
            else:
                plt.imshow(z[ii].reshape((64,64)),vmin=0, vmax=1)
            plt.axis('off')
            # plt.savefig('z.png', dpi=200)
            plt.savefig(save_path+"z_"+str(i+1)+".png", 
                        bbox_inches='tight', 
                        transparent=True,
                        pad_inches=0)

            plt.figure()
            if heat:
                plt.imshow(recon_test0[ii].reshape((64,64)),vmin=0, vmax=1,cmap="gist_heat")
            else:
                plt.imshow(recon_test0[ii].reshape((64,64)),vmin=0, vmax=1)
            plt.axis('off')
            # plt.savefig('z.png', dpi=200)
            plt.savefig(save_path+"recon_test0_TM="+str(TM_ind_test)+"_"+str(i+1)+".png", 
                        bbox_inches='tight', 
                        transparent=True,
                        pad_inches=0)

            plt.figure()
            if heat:
                plt.imshow(test_image0[ii].reshape((64,64)),vmin=0, vmax=1,cmap="gist_heat")
            else:
                plt.imshow(test_image0[ii].reshape((64,64)),vmin=0, vmax=1)
            plt.axis('off')
            # plt.savefig('z.png', dpi=200)
            plt.savefig(save_path+"test_image0_TM="+str(TM_ind_test)+"_"+str(i+1)+".png", 
                        bbox_inches='tight', 
                        transparent=True,
                        pad_inches=0)

            plt.figure()
            if heat:
                plt.imshow(recon_test[ii].reshape((64,64)),vmin=0, vmax=1,cmap="gist_heat")
            else:
                plt.imshow(recon_test[ii].reshape((64,64)),vmin=0, vmax=1)
            plt.axis('off')
            # plt.savefig('z.png', dpi=200)
            plt.savefig(save_path+"recon_test_TM="+str(TM_ind_test)+"_"+str(i+1)+".png", 
                        bbox_inches='tight', 
                        transparent=True,
                        pad_inches=0)

            plt.figure()
            if heat:
                plt.imshow(test_image[ii].reshape((64,64)),vmin=0, vmax=1,cmap="gist_heat")
            else:
                plt.imshow(test_image[ii].reshape((64,64)),vmin=0, vmax=1)
            plt.axis('off')
            # plt.savefig('z.png', dpi=200)
            plt.savefig(save_path+"test_image_TM="+str(TM_ind_test)+"_"+str(i+1)+".png", 
                        bbox_inches='tight', 
                        transparent=True,
                        pad_inches=0)

            ave_psnr0.append(im_psnr(z[ii],recon_test0[ii]))
            ave_psnr.append(im_psnr(z[ii],recon_test[ii]))
        ave_snr0 = round(np.mean(ave_psnr0),2)
        ave_snr = round(np.mean(ave_psnr),2)

        print('ave_snr0:',ave_snr0)
        print('ave_snr:',ave_snr)


#########################################################
## MLP
#########################################################

if plot_confusion_MLP:

    test_image_org,recon_test_org,test_image,recon_test,test_image0,recon_test0,x_test,y_test,z_test,recon,x_train, y_train, z_train,recon_train = hkl.load(name)
    y_test = np.squeeze(y_test)

    accuracy_test,predicted_labels,predicted_labels_real,predicted_labels_real0 = hkl.load(name+'_MLP_results')
    predicted_labels = np.squeeze(predicted_labels)
    print('accuracy_test: ',accuracy_test)

    acc = sklearn.metrics.accuracy_score(y_test, predicted_labels)
    print('acc: ',acc)

    xlabels = ['0', '1','2','3','4','5','6','7']
    class_type = ['T-shirt', 'Trouser','Dress','Coat','Sandal','Shirt','Sneaker','Boot']

    fig = plt.figure(figsize=(15,6))
    ax1 = fig.add_subplot(121)
    colorBarPresent = False
    img = skplt.metrics.plot_confusion_matrix(y_test, predicted_labels,normalize=True,
                                        text_fontsize=16,
                                        cmap="Greens",
                                        ax=ax1)
    plt.yticks(range(8), class_type,fontsize=20)
    plt.xticks(range(8), xlabels,fontsize=20)
    plt.xlabel('Predicted labels', fontsize=24)
    plt.ylabel('True labels', fontsize=24)
    ax1.get_figure().gca().set_title("")
    plt.gcf().axes[-1].remove()
    fig.savefig(save_path+'confusion_MLP_TM='+str(TM_ind_test)+'_acc='+str(round(acc,4))+'.png', format='png', bbox_inches='tight',pad_inches=0)


print('Done!')
