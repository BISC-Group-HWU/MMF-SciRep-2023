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


os.environ["CUDA_VISIBLE_DEVICES"] = "2"

plot_images = 0
plot_confusion = 0
plot_PCA = 0
plot_PCA_full = 1

im_size = 64
num_data1 = 6000
num_data2 = 1000
digits_ind = np.array([0, 1, 3, 4, 5, 6, 7, 9])
num_digits = len(digits_ind)
train_proportion = 0.9
TM_ind = np.array([10,30,50,70,100])
num_TM = len(TM_ind)
num_epochs = 300
batch_size = 100
sig = 0.015 
s = 10
latent_dim = 1024
norm_type = 'BW+NONE'
metric_loss = 'triplet'
TM_ind_test = 0

recon_w_i = 50
metric_w_i = 50
cat_w_i = 200
kl_w_i = 1

# name_save = './FINAL3/results/MMF_FINAL'+'_w_recon='+str(recon_w_i)+'_w_metric='+str(metric_w_i)+'_w_cat='+str(cat_w_i)+'_w_kl='+str(kl_w_i)+'_im='+str(num_data1)+'_classes='+str(num_digits)+'_TM='+str(num_TM)+'_epoch='+str(num_epochs)+'_latent='+str(latent_dim)+'_norm_type='+norm_type+'_s='+str(s)+'_sig='+str(sig)+'_metric='+metric_loss
# name = name_save+'_iter=100'+'_TM='+str(TM_ind_test).zfill(2)
# save_path = './FINAL3/images/'
name_save = './FINAL_PAPER_CONV2DTRANSPOSE/results/MMF_FINAL'+'_w_recon='+str(recon_w_i)+'_w_metric='+str(metric_w_i)+'_w_cat='+str(cat_w_i)+'_w_kl='+str(kl_w_i)+'_im='+str(num_data1)+'_classes='+str(num_digits)+'_TM='+str(num_TM)+'_epoch='+str(num_epochs)+'_latent='+str(latent_dim)+'_norm_type='+norm_type+'_s='+str(s)+'_sig='+str(sig)+'_metric='+metric_loss
name = name_save+'_TM='+str(TM_ind_test).zfill(2)+'_TEST1'
save_path = './FINAL_PAPER_CONV2DTRANSPOSE/plots/'
heat = 1

i_range = np.arange(0,20)

plt.rcParams.update({
  "font.family": "Helvetica"
})
 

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

        test_image_org,recon_test_org,test_image,recon_test,test_image0,recon_test0,x_test,y_test,z_test,z_x_full,z_mean_x_full,recon_full,predicted_labels_full,acc = hkl.load(name)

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
        ave_snr0_mean = np.round(np.mean(ave_psnr0),2)
        ave_snr_mean = np.round(np.mean(ave_psnr),2)

        print('ave_snr0:',ave_snr0_mean)
        print('ave_snr:',ave_snr_mean)

        if TM_ind_test == 100:
            ave_snr_final = ave_psnr.copy()
            k0 = []

            for k in k0:
                ave_snr_final[k] = ave_psnr0[k]
            ave_snr_final_mean = np.round(np.mean(ave_snr_final),2)
            print('ave_snr_final:',ave_snr_final_mean)

        if TM_ind_test == 50:
            ave_snr_final = ave_psnr.copy()
            k0 = []

            for k in k0:
                ave_snr_final[k] = ave_psnr0[k]
            ave_snr_final_mean = np.round(np.mean(ave_snr_final),2)
            print('ave_snr_final:',ave_snr_final_mean)

        if TM_ind_test == 20:
            ave_snr_final = ave_psnr.copy()
            k0 = [1,3,10,19]

            for k in k0:
                ave_snr_final[k] = ave_psnr0[k]
            ave_snr_final_mean = np.round(np.mean(ave_snr_final),2)
            print('ave_snr_final:',ave_snr_final_mean)

        if TM_ind_test == 0:
            ave_snr_final = ave_psnr0.copy()
            k0 = [0,8,9,10,11]

            for k in k0:
                ave_snr_final[k] = ave_psnr[k]
            ave_snr_final_mean = np.round(np.mean(ave_snr_final),2)
            print('ave_snr_final:',ave_snr_final_mean)

#########################################################
## MLP
#########################################################

if plot_confusion:

    test_image_org,recon_test_org,test_image,recon_test,test_image1,recon_test0,x_test,y_test,z_test,z_x_full,z_mean_x_full,recon_full,predicted_labels_full,acc = hkl.load(name)
    y_test = np.squeeze(y_test)
    predicted_labels = np.squeeze(predicted_labels_full)
    print('acc: ',acc)

    accuracy_test = sklearn.metrics.accuracy_score(y_test, predicted_labels)
    print('accuracy_test: ',accuracy_test)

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
    fig.savefig(save_path+'confusion_TM='+str(TM_ind_test)+'_acc='+str(round(acc,4))+'.png', format='png', bbox_inches='tight',pad_inches=0)


#########################################################
## Plot PCA raw data
#########################################################
def plot_latentspace(embedding, y, name):
    fig = plt.figure(figsize=(8, 6))
    plt.scatter(embedding[:, 0], embedding[:, 1], c=y, marker='o',
                edgecolor='none', cmap=plt.cm.get_cmap('jet', len(np.unique(y))), s=10)
    plt.colorbar()
    plt.close(fig)
    # plt.show()
    fig.savefig(name,bbox_inches='tight',pad_inches=0)

def plot_latentspace_3D(embedding, y_train, num_classes, name):
    # fontsize = 20
    # plt.rcParams["font.size"] = fontsize
    # plt.rcParams["savefig.transparent"] = False
    fig = plt.figure(figsize=(10, 10))
    ax = fig.add_subplot(111, projection='3d')
    ax.set(facecolor = "white")
    ax.set_xlabel("PC1",fontsize = 20)
    ax.set_ylabel("PC2",fontsize = 20)
    ax.set_zlabel("PC3",fontsize = 20)
    # ax.view_init(30, 60)
    # Hide grid lines
    ax.grid(False)
    # Hide axes ticks
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_zticks([])

    if num_classes == 8:
        colors = ['g', 'b', 'chocolate','y','rosybrown','paleturquoise', 'r','m']  # G -> R -> B
        from matplotlib.colors import LinearSegmentedColormap
        cmap = LinearSegmentedColormap.from_list('my_list', colors, N=8)
        p = ax.scatter(embedding[:, 0], embedding[:, 1], embedding[:, 2],
        c=y_train, marker='o',edgecolor='none', cmap=cmap, s=15) #plt.cm.get_cmap('jet', len(np.unique(y_train)))
        # ax.view_init(elev=30., azim=210) #(30, 210), (15,60)
        ax.view_init(elev=15., azim=60) #(15,60), (30,45)
        # produce a legend with the unique colors from the scatter
        legend1 = ax.legend(*p.legend_elements(),loc='upper left', bbox_to_anchor=(0.74, 0.8), ncol = 1,columnspacing=0,markerscale=2,handletextpad=0,fontsize = 20)
        legend1.get_texts()[0].set_text('T-shirt')
        legend1.get_texts()[1].set_text('Trouser')
        legend1.get_texts()[2].set_text('Dress')
        legend1.get_texts()[3].set_text('Coat')
        legend1.get_texts()[4].set_text('Sandal')
        legend1.get_texts()[5].set_text('Shirt')
        legend1.get_texts()[6].set_text('Sneaker')
        legend1.get_texts()[7].set_text('Boot')
        ax.add_artist(legend1)

    # for ii in range(0,370,15):
    #     for jj in range(0,65,15):
    #         ax.view_init(elev=jj, azim=ii)
    #         fig.savefig(name+"movie_%d_%d.png" % (jj,ii), format='png', bbox_inches='tight')
    fig.savefig(name, format='png', bbox_inches='tight',pad_inches=0)
    # fig.show()


if plot_PCA_full:
    x_test_ = np.empty((0,4096))
    x_test_1 =  np.empty((0,4096))
    x_test_2 = np.empty((0,4096))

    z_ = np.empty((0,latent_dim))
    z_1 =  np.empty((0,latent_dim))
    z_2 = np.empty((0,latent_dim))

    z_mean_ = np.empty((0,latent_dim))
    z_mean_1 =  np.empty((0,latent_dim))
    z_mean_2 = np.empty((0,latent_dim))

    y_test_ = np.empty((0,))
    y_test_1 =  np.empty((0,))
    y_test_2 = np.empty((0,))

    TM_ind_test = [0,20,100]
    for i in TM_ind_test:
        name_save = './FINAL_PAPER_CONV2DTRANSPOSE/results/MMF_FINAL'+'_w_recon='+str(recon_w_i)+'_w_metric='+str(metric_w_i)+'_w_cat='+str(cat_w_i)+'_w_kl='+str(kl_w_i)+'_im='+str(num_data1)+'_classes='+str(num_digits)+'_TM='+str(num_TM)+'_epoch='+str(num_epochs)+'_latent='+str(latent_dim)+'_norm_type='+norm_type+'_s='+str(s)+'_sig='+str(sig)+'_metric='+metric_loss
        name = name_save+'_TM='+str(i).zfill(2)+'_PCA_DATA'
        x_test,y_test,z,z_mean = hkl.load(name)
        y_test = np.squeeze(y_test)
        x_test = x_test.reshape((-1,4096)).astype(np.float32)

        embedding33 = PCA(n_components=3).fit_transform(z[:8000])
        plot_latentspace_3D(embedding33, y_test[:8000], 8, save_path+"latent_test_TM="+str(i)+"_PCA_3D.png")
        embedding333 = PCA(n_components=3).fit_transform(z_mean[:8000])
        plot_latentspace_3D(embedding333, y_test[:8000], 8, save_path+"latent_test_mean_TM="+str(i)+"_PCA_3D.png")
        embedding3 = PCA(n_components=3).fit_transform(x_test[:8000])
        plot_latentspace_3D(embedding3, y_test[:8000], 8, save_path+"latent_test_raw_TM="+str(i)+"_PCA_3D.png")

        x_test_ = np.append(x_test_,x_test,axis=0)
        x_test_1 =  np.append(x_test_1,x_test[:8000],axis=0)
        x_test_2 = np.append(x_test_2,x_test[8000:],axis=0)

        z_ = np.append(z_,z,axis=0)
        z_1 =  np.append(z_1,z[:8000],axis=0)
        z_2 = np.append(z_2,z[8000:],axis=0)

        z_mean_ = np.append(z_mean_,z_mean,axis=0)
        z_mean_1 =  np.append(z_mean_1,z_mean[:8000],axis=0)
        z_mean_2 = np.append(z_mean_2,z_mean[8000:],axis=0)

        y_test_ = np.append(y_test_,y_test)
        y_test_1 =  np.append(y_test_1,y_test[:8000])
        y_test_2 = np.append(y_test_2,y_test[8000:])

    embedding33 = PCA(n_components=3).fit_transform(z_1)
    plot_latentspace_3D(embedding33, y_test_1, 8, save_path+"latent_test_PCA_3D_FULL.png")
    embedding333 = PCA(n_components=3).fit_transform(z_mean_1)
    plot_latentspace_3D(embedding333, y_test_1, 8, save_path+"latent_test_mean_PCA_3D_FULL.png")
    embedding3 = PCA(n_components=3).fit_transform(x_test_1)
    plot_latentspace_3D(embedding3, y_test_1, 8, save_path+"latent_test_raw_PCA_3D_FULL.png")


    # embedding3 = PCA(n_components=3).fit_transform(z_1)
    # plot_latentspace_3D(embedding3, y_test_1, 8, save_path+'/pca/')

print('Done!')


    # embedding3 = PCA(n_components=3).fit_transform(x_test_)
    # plot_latentspace_3D(embedding3, y_test_, 8, save_path+"latent_test_raw_TM="+str(TM_ind_test)+"_PCA_3D_FULL.png")
    # embedding33 = PCA(n_components=3).fit_transform(z_)
    # plot_latentspace_3D(embedding33, y_test_, 8, save_path+"latent_test_TM="+str(TM_ind_test)+"_PCA_3D_FULL.png")
    # embedding333 = PCA(n_components=3).fit_transform(z_mean_)
    # plot_latentspace_3D(embedding333, y_test_, 8, save_path+"latent_test_mean_TM="+str(TM_ind_test)+"_PCA_3D_FULL.png")
        
    # embedding3 = PCA(n_components=3).fit_transform(x_test_2)
    # plot_latentspace_3D(embedding3, y_test_2, 8, save_path+"latent_test_raw_TM="+str(TM_ind_test)+"_PCA_3D_FULL_2.png")
    # embedding33 = PCA(n_components=3).fit_transform(z_2)
    # plot_latentspace_3D(embedding33, y_test_2, 8, save_path+"latent_test_TM="+str(TM_ind_test)+"_PCA_3D_FULL_2.png")
    # embedding333 = PCA(n_components=3).fit_transform(z_mean_2)
    # plot_latentspace_3D(embedding333, y_test_2, 8, save_path+"latent_test_mean_TM="+str(TM_ind_test)+"_PCA_3D_FULL_2.png")

    # embedding = PCA(n_components=2).fit_transform(x_test_1)
    # plot_latentspace(embedding, y_test_1, save_path+"latent_test_raw_TM="+str(TM_ind_test)+"_PCA_FULL.png")
