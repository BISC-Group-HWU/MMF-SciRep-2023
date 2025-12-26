"""
---------------------------------------------------------------------
-- Author: Abdullah Abdulaziz
---------------------------------------------------------------------

compound raster bend results

results_new_old, x_test=8000 (no new classes) - used for confusion matrix
results_new, x_test=10000 (with new classes) - used for psnr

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
from scikitplot.metrics import *
import matplotlib.pyplot as plt
import matplotlib as mpl
import itertools
import tensorflow as tf


os.environ["CUDA_VISIBLE_DEVICES"] = "2"

psnr_real = 1
psnr_AE_real = 1
psnr_numerical = 1
psnr_AE_numerical = 1
psnr_curve = 0
plot_confusion_unseen = 0
plot_confusion_seen = 0
plot_confusion_AE_seen = 0
plot_confusion_AE_unseen = 0
pca_numerical = 0
plot_confusion_supplementary = 0
plot_confusion_AE_supplementary = 0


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
TM_ind_test = 100

recon_w_i = 50
metric_w_i = 50
cat_w_i = 200
kl_w_i = 1

# name_save = './FINAL3/results/MMF_FINAL'+'_w_recon='+str(recon_w_i)+'_w_metric='+str(metric_w_i)+'_w_cat='+str(cat_w_i)+'_w_kl='+str(kl_w_i)+'_im='+str(num_data1)+'_classes='+str(num_digits)+'_TM='+str(num_TM)+'_epoch='+str(num_epochs)+'_latent='+str(latent_dim)+'_norm_type='+norm_type+'_s='+str(s)+'_sig='+str(sig)+'_metric='+metric_loss
# name = name_save+'_iter=100'+'_TM='+str(TM_ind_test).zfill(2)
# save_path = './FINAL3/images/'

save_path = './FINAL_PAPER_CONV2DTRANSPOSE/plots_new/'
heat = 0

i_range = np.arange(0,20)

plt.rcParams.update({
  "font.family": "Helvetica"
})
 

# %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
#  PSNR images
# %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
def im_psnr(img1, img2, max_value=1):
    """"Calculating peak signal-to-noise ratio (PSNR) between two images."""
    mse = np.mean((np.array(img1, dtype=np.float32) -
                   np.array(img2, dtype=np.float32)) ** 2)
    if mse == 0:
        return 100
    return 20 * np.log10(max_value / (np.sqrt(mse)))

if psnr_real:

        num_epochs = 300
        FMNIST_images = loadmat('FMNIST_test_64.mat')
        z = FMNIST_images['x_FMNIST'].reshape((20, -1)).astype(np.float32)

        ave_snr_full = []
        ave_snr0_mean = []
        gmvae_snr_mean = []
        gmvae_snr_std = []
        TM_ind_test = np.array([0,20,50,70,100])
        for TM_i, TM_ind_test_i in enumerate(TM_ind_test):
                print('TM = ',TM_ind_test_i)
                name_save = './FINAL_PAPER_CONV2DTRANSPOSE/results_new/MMF'+'_w_recon='+str(recon_w_i)+'_w_metric='+str(metric_w_i)+'_w_cat='+str(cat_w_i)+'_w_kl='+str(kl_w_i)+'_im='+str(num_data1)+'_classes='+str(num_digits)+'_TM='+str(num_TM)+'_epoch='+str(num_epochs)+'_latent='+str(latent_dim)+'_norm_type='+norm_type+'_s='+str(s)+'_sig='+str(sig)+'_metric='+metric_loss
                name = name_save+'_TM='+str(TM_ind_test_i).zfill(2)
                test_image_org,recon_test_org,test_image,recon_test,test_image0,recon_test0,x_test,y_test,z_test,z_x_full,z_mean_x_full,recon_full,predicted_labels_full,acc = hkl.load(name)
                recon_test0 = recon_test0.reshape((20, -1)).astype(np.float32)
                recon_test = recon_test.reshape((20, -1)).astype(np.float32)

                # ave_psnr0 = []
                ave_psnr = []
                for i, ii in enumerate(i_range):
                        # ave_psnr0.append(im_psnr(z[ii],recon_test0[ii]))
                        ave_psnr.append(im_psnr(z[ii],recon_test[ii]))


                # ave_snr_full.append(np.round(np.mean(np.hstack((ave_psnr0,ave_psnr))),2))
                # ave_snr0_mean.append(np.round(np.mean(ave_psnr0),2))
                gmvae_snr_mean.append(np.round(np.mean(ave_psnr),2))
                gmvae_snr_std.append(np.round(np.std(ave_psnr),2))

        # print('snr_full:',ave_snr_full)
        # print('snr0:',ave_snr0_mean)
        print('gmvae_snr_mean:', gmvae_snr_mean)
        print('gmvae_snr_std:', gmvae_snr_std)


if psnr_AE_real:

        FMNIST_images = loadmat('FMNIST_test_64.mat')
        z = FMNIST_images['x_FMNIST'].reshape((20, -1)).astype(np.float32)

        num_epochs = 100
        path = '/home/aa587/codes/VAE/Python/MMF_expirements/compound_bend/DEEP_new_2/FINAL/results_new/'
        name_save = path+'MMF_im='+str(num_data1)+'_classes='+str(num_digits)+'_TM='+str(num_TM)+'_epoch='+str(num_epochs)+'_norm_type='+norm_type+'_s='+str(s)+'_sig='+str(sig)

        # ave_snr_full = []
        # ave_snr0_mean = []
        ae_snr_mean = []
        ae_snr_std = []
        TM_ind_test = np.array([0,20,50,70,100])
        for TM_i, TM_ind_test_i in enumerate(TM_ind_test):
                print('TM = ',TM_ind_test_i)
                name = name_save+'_TM='+str(TM_ind_test_i).zfill(2)
                test_image_org,recon_test_org,test_image,recon_test,test_image0,recon_test0,x_test,y_test,z_test,recon_full,acc,predicted_labels_full = hkl.load(name)
                recon_test0 = recon_test0.reshape((20, -1)).astype(np.float32)
                recon_test = recon_test.reshape((20, -1)).astype(np.float32)

                # ave_psnr0 = []
                ave_psnr = []
                for i, ii in enumerate(i_range):
                        # ave_psnr0.append(im_psnr(z[ii],recon_test0[ii]))
                        ave_psnr.append(im_psnr(z[ii],recon_test[ii]))


                # ave_snr_full.append(np.round(np.mean(np.hstack((ave_psnr0,ave_psnr))),2))
                # ave_snr0_mean.append(np.round(np.mean(ave_psnr0),2))
                ae_snr_mean.append(np.round(np.mean(ave_psnr),2))
                ae_snr_std.append(np.round(np.std(ave_psnr),2))

        # print('snr_full:',ave_snr_full)
        # print('snr0:',ave_snr0_mean)
        print('ae_snr_mean:',ae_snr_mean)
        print('ae_snr_std:',ae_snr_std)
        


if psnr_numerical:

        num_epochs = 300
        # ave_snr_full = []
        # ave_snr0_mean = []
        gmvae2_snr_mean = []
        gmvae2_snr_std = []
        TM_ind_test = np.array([0,10,20,30,40,50,60,70,80,90,100])
        for TM_i, TM_ind_test_i in enumerate(TM_ind_test):
                print('TM = ',TM_ind_test_i)
                name_save = './FINAL_PAPER_CONV2DTRANSPOSE/results_new/MMF'+'_w_recon='+str(recon_w_i)+'_w_metric='+str(metric_w_i)+'_w_cat='+str(cat_w_i)+'_w_kl='+str(kl_w_i)+'_im='+str(num_data1)+'_classes='+str(num_digits)+'_TM='+str(num_TM)+'_epoch='+str(num_epochs)+'_latent='+str(latent_dim)+'_norm_type='+norm_type+'_s='+str(s)+'_sig='+str(sig)+'_metric='+metric_loss
                name = name_save+'_TM='+str(TM_ind_test_i).zfill(2)
                if (TM_ind_test_i == 0) | (TM_ind_test_i == 20) | (TM_ind_test_i == 50) | (TM_ind_test_i == 70) | (TM_ind_test_i == 100):
                        _,_,_,_,_,_,x_test,y_test,z_test,z_x_full,z_mean_x_full,recon_full,predicted_labels_full,acc = hkl.load(name)
                else:
                        x_test,y_test,z_test,z_x_full,z_mean_x_full,recon_full,predicted_labels_full,acc = hkl.load(name)

                num_data = 10000
                recon_test0 = recon_full[:num_data]
                recon_test = recon_full[num_data:]
                z0 = z_test[:num_data]
                z = z_test[num_data:]

                # ave_psnr0 = []
                ave_psnr = []
                for ii in range(len(recon_test0)):
                        # ave_psnr.append(im_psnr(z0[ii],recon_test0[ii]))
                        ave_psnr.append(im_psnr(z[ii],recon_test[ii]))


                # ave_snr_full.append(np.round(np.mean(np.hstack((ave_psnr0,ave_psnr))),2))
                # ave_snr0_mean.append(np.round(np.mean(ave_psnr0),2))
                gmvae2_snr_mean.append(np.round(np.mean(ave_psnr),2))
                gmvae2_snr_std.append(np.round(np.std(ave_psnr),2))

        # print('snr_full:',ave_snr_full)
        # print('snr0:',ave_snr0_mean)
        print('gmvae2_snr_mean:',gmvae2_snr_mean)
        print('gmvae2_snr_std:',gmvae2_snr_std)


if psnr_AE_numerical:

        num_epochs = 100
        path = '/home/aa587/codes/VAE/Python/MMF_expirements/compound_bend/DEEP_new_2/FINAL/results_new/'
        name_save = path+'MMF_im='+str(num_data1)+'_classes='+str(num_digits)+'_TM='+str(num_TM)+'_epoch='+str(num_epochs)+'_norm_type='+norm_type+'_s='+str(s)+'_sig='+str(sig)


        # ave_snr_full = []
        # ave_snr0_mean = []
        ae2_snr_mean = []
        ae2_snr_std = []
        TM_ind_test = np.array([0,10,20,30,40,50,60,70,80,90,100])
        for TM_i, TM_ind_test_i in enumerate(TM_ind_test):
                print('TM = ',TM_ind_test_i)
                name = name_save+'_TM='+str(TM_ind_test_i).zfill(2)
                if (TM_ind_test_i == 0) | (TM_ind_test_i == 20) | (TM_ind_test_i == 50) | (TM_ind_test_i == 70) | (TM_ind_test_i == 100):
                        test_image_org,recon_test_org,test_image,recon_test,test_image0,recon_test0,x_test,y_test,z_test,recon_full,acc,predicted_labels_full = hkl.load(name)
                else:
                        x_test,y_test,z_test,recon_full,acc,predicted_labels_full = hkl.load(name)

                num_data = 10000
                recon_test0 = recon_full[:num_data]
                recon_test = recon_full[num_data:]
                z0 = z_test[:num_data]
                z = z_test[num_data:]

                # ave_psnr0 = []
                ave_psnr = []
                for ii in range(len(recon_test0)):
                        # ave_psnr0.append(im_psnr(z[ii],recon_test0[ii]))
                        ave_psnr.append(im_psnr(z[ii],recon_test[ii]))


                # ave_snr_full.append(np.round(np.mean(np.hstack((ave_psnr0,ave_psnr))),2))
                # ave_snr0_mean.append(np.round(np.mean(ave_psnr0),2))
                ae2_snr_mean.append(np.round(np.mean(ave_psnr),2))
                ae2_snr_std.append(np.round(np.std(ave_psnr),2))

        # print('snr_full:',ave_snr_full)
        # print('snr0:',ave_snr0_mean)
        print('ae2_snr_mean:',ae2_snr_mean)
        print('ae2_snr_std:',ae2_snr_std)


# hkl.dump([gmvae_snr_mean, gmvae2_snr_mean, gmvae_snr_std, gmvae2_snr_std, ae_snr_mean ,ae2_snr_mean, ae_snr_std, ae2_snr_std], save_path+'psnr_results')
#########################################################
## Plot psnr results
#########################################################
if psnr_curve:
	gmvae_snr_mean, gmvae2_snr_mean, gmvae_snr_std, gmvae2_snr_std, ae_snr_mean ,ae2_snr_mean, ae_snr_std, ae2_snr_std = hkl.load(save_path+'psnr_results')

	gmvae2_snr_mean = np.asarray(gmvae2_snr_mean)
	gmvae2_snr_std = np.asarray(gmvae2_snr_std)
	ae2_snr_mean = np.asarray(ae2_snr_mean)
	ae2_snr_std = np.asarray(ae2_snr_std)

	gmvae_snr_mean = np.asarray(gmvae_snr_mean)
	gmvae_snr_std = np.asarray(gmvae_snr_std)
	ae_snr_mean = np.asarray(ae_snr_mean)
	ae_snr_std = np.asarray(ae_snr_std)

	classes = ['$C_0$','$C_1$','$C_2$','$C_3$','$C_4$','$C_5$','$C_6$','$C_7$','$C_8$','$C_9$','$C_10$']

	tick_marks = np.arange(len(classes))
	tick_real = np.array([0,2,5,7,10])
	plt.close()
	plt.rcParams['figure.dpi'] = 300
	plt.rcParams['figure.figsize'] = 7, 5
	plt.rcParams['axes.linewidth'] = 1
	plt.rcParams['xtick.major.pad']= 0
	plt.rcParams['ytick.major.pad']= 0
	plt.rcParams['font.size'] = 22
	matplotlib.rc('text', usetex=True) #use latex for text
	# add amsmath to the preamble
	matplotlib.rcParams['text.latex.preamble']=[r"\usepackage{amsmath}"]
	plt.errorbar(tick_real, gmvae_snr_mean, gmvae_snr_std, fmt='o', color='magenta',ecolor='magenta',lw=1.5,capsize=3,capthick=2,alpha=0.8, label='GMVAE - APD data')
	plt.errorbar(tick_real, ae_snr_mean, ae_snr_std, fmt='D', markersize=5, color='turquoise',ecolor='turquoise',lw=1.5,capsize=3,capthick=2,alpha=0.8, label='AE - APD data')

	plt.plot(tick_marks, gmvae2_snr_mean, 'o-', linewidth=2, markersize=5, color="r", label='GMVAE - numerical data')
	plt.fill_between(tick_marks,gmvae2_snr_mean-gmvae2_snr_std,gmvae2_snr_mean+gmvae2_snr_std, color='red',alpha=0.1)

	plt.plot(tick_marks, ae2_snr_mean, 'D-', linewidth=2, markersize=5, color="b", label='AE - numerical data')
	plt.fill_between(tick_marks,ae2_snr_mean-ae2_snr_std,ae2_snr_mean+ae2_snr_std, color='blue',alpha=0.1)

	plt.xticks(tick_marks, classes,fontsize=22, rotation=45) #
	# plt.yticks(tick_marks, classes,fontsize=22)
	plt.ylabel('PSNR (dB)', labelpad=5,fontsize=22)
	plt.xlabel('Fiber configuration', labelpad=5,fontsize=22)
	plt.grid()

	# legend1 = plt.legend(*p.legend_elements(),loc="best", ncol = 3,columnspacing=.1,markerscale=2,handletextpad=0)
	# legend1.get_texts()[0].set_text('Alpha')
	# legend1.get_texts()[1].set_text('Gamma')
	# legend1.get_texts()[2].set_text('Neutron')
	# ax.add_artist(legend1)

	legend = plt.legend(loc="upper left", edgecolor="lightgray", prop={'size':13})
	legend.get_frame().set_alpha(None)
	legend.get_frame().set_facecolor((1, 1, 1, 0.5))


	plt.tight_layout()

	plt.savefig(save_path+'snr_results.png', format='png', bbox_inches='tight',pad_inches=0)

#########################################################
## Plot confusion
#########################################################
def plot_confusion_matrix_(cm, std, classes,classes2,
                          normalize=True,
                          title='Confusion matrix',
                          cmap=plt.cm.Greens):
	"""
	This function prints and plots the confusion matrix.
	Normalization can be applied by setting `normalize=True`.
	"""

	plt.close()
	plt.rcParams['figure.dpi'] = 300
	plt.rcParams['figure.figsize'] = 9, 9
	#   mpl.rcParams['font.family'] = 'Avenir'
	plt.rcParams['font.size'] = 28
	plt.rcParams['axes.linewidth'] = 2
	plt.rcParams['xtick.major.pad']= 10
	plt.rcParams['ytick.major.pad']= 10
	matplotlib.rc('text', usetex=True) #use latex for text

	# add amsmath to the preamble
	matplotlib.rcParams['text.latex.preamble']=[r"\usepackage{amsmath}"]
	plt.imshow(cm, interpolation='nearest', cmap=cmap)
	#   plt.title(title, pad = 25)
	#   plt.colorbar()
	tick_marks = np.arange(len(classes))
	plt.xticks(tick_marks, classes2,fontsize=24, weight='bold') #, rotation=45
	plt.yticks(tick_marks, classes,fontsize=24, weight='bold')
	plt.ylabel('True label', labelpad=10,fontsize=28, weight='bold')
	plt.xlabel('Predicted label', labelpad=10,fontsize=28, weight='bold')

	thresh = cm.max() / 2.
	for i, j in itertools.product(range(cm.shape[0]), range(cm.shape[1])):
		if cm[i,j] == 0:
			plt.text(j, i, cm[i, j],
				horizontalalignment="center",fontsize=20, weight='bold',
				color="white" if cm[i, j] > thresh else "black")
		else:
			plt.text(j, i, 
				r'\[' # every line is a separate raw string...
				r'\begin{split}' # ...but they are all concatenated by the interpreter :-)
				r''+ str(cm[i, j])+r'\\'
				r'    \pm' + str(std[i, j])+''
				r'\end{split}'
				r'\]',
				horizontalalignment="center", verticalalignment="center", fontsize=20, weight='bold',
				color="white" if cm[i, j] > thresh else "black")

	plt.tight_layout()
	# plt.show()

if plot_confusion_seen:

	name_save = './FINAL_PAPER_CONV2DTRANSPOSE/results_new_old/MMF'+'_w_recon='+str(recon_w_i)+'_w_metric='+str(metric_w_i)+'_w_cat='+str(cat_w_i)+'_w_kl='+str(kl_w_i)+'_im='+str(num_data1)+'_classes='+str(num_digits)+'_TM='+str(num_TM)+'_epoch='+str(num_epochs)+'_latent='+str(latent_dim)+'_norm_type='+norm_type+'_s='+str(s)+'_sig='+str(sig)+'_metric='+metric_loss
	xlabels = ['0', '1','2','3','4','5','6','7']
	class_type = ['T-shirt', 'Trouser','Dress','Coat','Sandal','Shirt','Sneaker','Boot']
	accuracy_test_full = []
	TM_ind_test = np.array([10,30,50,70,100])
	cm_full = np.empty((len(xlabels),len(xlabels),len(TM_ind_test)))
	for TM_i, TM_ind_test_i in enumerate(TM_ind_test):
		name = name_save+'_TM='+str(TM_ind_test_i).zfill(2)
		if (TM_ind_test_i == 0) | (TM_ind_test_i == 20) | (TM_ind_test_i == 50) | (TM_ind_test_i == 70) | (TM_ind_test_i == 100):
			test_image_org,recon_test_org,test_image,recon_test,test_image1,recon_test0,x_test,y_test,z_test,z_x_full,z_mean_x_full,recon_full,predicted_labels_full,acc = hkl.load(name)
		else:
			x_test,y_test,z_test,z_x_full,z_mean_x_full,recon_full,predicted_labels_full,acc = hkl.load(name)
	
		num_data = 8000
		y_test = np.squeeze(y_test[num_data:])
		predicted_labels = np.squeeze(predicted_labels_full[num_data:])
		print('acc: ',acc)
		accuracy_test = sklearn.metrics.accuracy_score(y_test, predicted_labels)
		print('accuracy_test: ',accuracy_test)
		accuracy_test_full.append(accuracy_test)

		cm =  confusion_matrix(y_test, predicted_labels, unique_labels(y_test, predicted_labels))
		cm = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]
		cm = np.around(cm, decimals=2)
		cm[np.isnan(cm)] = 0.0
		cm_full[:,:,TM_i] = cm

	cm_mean = np.mean(cm_full,axis=2)
	cm_mean = np.around(cm_mean, decimals=2)
	cm_std = np.std(cm_full,axis=2)
	cm_std = np.around(cm_std, decimals=2)

	acc = np.mean(accuracy_test_full)
	acc = np.around(acc, decimals=2)
	print('acc: ',acc)
	acc_std = np.std(accuracy_test_full)
	acc_std	= np.around(acc_std, decimals=2)
	print('acc_std: ',acc_std)	

	plot_confusion_matrix_(cm_mean,cm_std, class_type,xlabels)
	plt.savefig(save_path+'confusion_gmvae_seen_acc='+str(round(acc,2))+'.png', format='png', bbox_inches='tight',pad_inches=0)

if plot_confusion_unseen:

	name_save = './FINAL_PAPER_CONV2DTRANSPOSE/results_new_old/MMF'+'_w_recon='+str(recon_w_i)+'_w_metric='+str(metric_w_i)+'_w_cat='+str(cat_w_i)+'_w_kl='+str(kl_w_i)+'_im='+str(num_data1)+'_classes='+str(num_digits)+'_TM='+str(num_TM)+'_epoch='+str(num_epochs)+'_latent='+str(latent_dim)+'_norm_type='+norm_type+'_s='+str(s)+'_sig='+str(sig)+'_metric='+metric_loss
	xlabels = ['0', '1','2','3','4','5','6','7']
	class_type = ['T-shirt', 'Trouser','Dress','Coat','Sandal','Shirt','Sneaker','Boot']
	accuracy_test_full = []
	TM_ind_test = np.array([0,20,40,60,80,90])
	cm_full = np.empty((len(xlabels),len(xlabels),len(TM_ind_test)))
	for TM_i, TM_ind_test_i in enumerate(TM_ind_test):
		name = name_save+'_TM='+str(TM_ind_test_i).zfill(2)
		if (TM_ind_test_i == 0) | (TM_ind_test_i == 20) | (TM_ind_test_i == 50) | (TM_ind_test_i == 70) | (TM_ind_test_i == 100):
			test_image_org,recon_test_org,test_image,recon_test,test_image1,recon_test0,x_test,y_test,z_test,z_x_full,z_mean_x_full,recon_full,predicted_labels_full,acc = hkl.load(name)
		else:
			x_test,y_test,z_test,z_x_full,z_mean_x_full,recon_full,predicted_labels_full,acc = hkl.load(name)

		num_data = 8000
		y_test = np.squeeze(y_test[num_data:])
		predicted_labels = np.squeeze(predicted_labels_full[num_data:])
		print('acc: ',acc)
		accuracy_test = sklearn.metrics.accuracy_score(y_test, predicted_labels)
		print('accuracy_test: ',accuracy_test)
		accuracy_test_full.append(accuracy_test)

		cm =  confusion_matrix(y_test, predicted_labels, unique_labels(y_test, predicted_labels))
		cm = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]
		cm = np.around(cm, decimals=2)
		cm[np.isnan(cm)] = 0.0
		cm_full[:,:,TM_i] = cm

	cm_mean = np.mean(cm_full,axis=2)
	cm_mean = np.around(cm_mean, decimals=2)
	cm_std = np.std(cm_full,axis=2)
	cm_std = np.around(cm_std, decimals=2)

	acc = np.mean(accuracy_test_full)
	acc = np.around(acc, decimals=2)
	print('acc: ',acc)
	acc_std = np.std(accuracy_test_full)
	acc_std	= np.around(acc_std, decimals=2)
	print('acc_std: ',acc_std)	

	plot_confusion_matrix_(cm_mean,cm_std, class_type,xlabels)
	plt.savefig(save_path+'confusion_gmvae_unseen_acc='+str(round(acc,2))+'.png', format='png', bbox_inches='tight',pad_inches=0)


#########################################################
## Plot confusion
#########################################################
if plot_confusion_AE_seen:

	num_epochs = 100
	path = '/home/aa587/codes/VAE/Python/MMF_expirements/compound_bend/DEEP_new_2/FINAL/results_new/'
	name_save = path+'MMF_im='+str(num_data1)+'_classes='+str(num_digits)+'_TM='+str(num_TM)+'_epoch='+str(num_epochs)+'_norm_type='+norm_type+'_s='+str(s)+'_sig='+str(sig)+'_classification_results'
	y_test,acc,predicted_labels_full = hkl.load(name_save)
	num_data = 8000
	y_test = np.squeeze(y_test[num_data:])

	xlabels = ['0', '1','2','3','4','5','6','7']
	class_type = ['T-shirt', 'Trouser','Dress','Coat','Sandal','Shirt','Sneaker','Boot']
	accuracy_test_full = []
	TM_ind_test = np.array([0,10,20,30,40,50,60,70,80,90,100])
	counter = 0
	cm_full = np.empty((len(xlabels),len(xlabels),5))
	for TM_i, TM_ind_test_i in enumerate(TM_ind_test):

		if (TM_ind_test_i == 10) | (TM_ind_test_i == 30) | (TM_ind_test_i == 50) | (TM_ind_test_i == 70) | (TM_ind_test_i == 100):

			predicted_labels = np.squeeze(predicted_labels_full[TM_i])
			predicted_labels = predicted_labels[num_data:]
			print('acc: ',acc)
			accuracy_test = sklearn.metrics.accuracy_score(y_test, predicted_labels)
			print('accuracy_test: ',accuracy_test)
			accuracy_test_full.append(accuracy_test)

			cm =  confusion_matrix(y_test, predicted_labels, unique_labels(y_test, predicted_labels))
			cm = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]
			cm = np.around(cm, decimals=2)
			cm[np.isnan(cm)] = 0.0
			cm_full[:,:,counter] = cm
			counter += 1

	cm_mean = np.mean(cm_full,axis=2)
	cm_mean = np.around(cm_mean, decimals=2)
	cm_std = np.std(cm_full,axis=2)
	cm_std = np.around(cm_std, decimals=2)

	acc = np.mean(accuracy_test_full)
	acc = np.around(acc, decimals=2)
	print('acc: ',acc)
	acc_std = np.std(accuracy_test_full)
	acc_std	= np.around(acc_std, decimals=2)
	print('acc_std: ',acc_std)	

	plot_confusion_matrix_(cm_mean,cm_std, class_type,xlabels)
	plt.savefig(save_path+'confusion2_ae_seen_acc='+str(round(acc,2))+'.png', format='png', bbox_inches='tight',pad_inches=0)


if plot_confusion_AE_unseen:

	num_epochs = 100
	path = '/home/aa587/codes/VAE/Python/MMF_expirements/compound_bend/DEEP_new_2/FINAL/results_new/'
	name_save = path+'MMF_im='+str(num_data1)+'_classes='+str(num_digits)+'_TM='+str(num_TM)+'_epoch='+str(num_epochs)+'_norm_type='+norm_type+'_s='+str(s)+'_sig='+str(sig)+'_classification_results'
	y_test,acc,predicted_labels_full = hkl.load(name_save)
	num_data = 8000
	y_test = np.squeeze(y_test[num_data:])
	xlabels = ['0', '1','2','3','4','5','6','7']
	class_type = ['T-shirt', 'Trouser','Dress','Coat','Sandal','Shirt','Sneaker','Boot']
	accuracy_test_full = []
	TM_ind_test = np.array([0,10,20,30,40,50,60,70,80,90,100])
	counter = 0
	cm_full = np.empty((len(xlabels),len(xlabels),6))
	for TM_i, TM_ind_test_i in enumerate(TM_ind_test):

		if (TM_ind_test_i == 0) | (TM_ind_test_i == 20) | (TM_ind_test_i == 40) | (TM_ind_test_i == 60) | (TM_ind_test_i == 80) | (TM_ind_test_i == 90):

			predicted_labels = np.squeeze(predicted_labels_full[TM_i])
			predicted_labels = predicted_labels[num_data:]
			print('acc: ',acc)
			accuracy_test = sklearn.metrics.accuracy_score(y_test, predicted_labels)
			print('accuracy_test: ',accuracy_test)
			accuracy_test_full.append(accuracy_test)

			cm =  confusion_matrix(y_test, predicted_labels, unique_labels(y_test, predicted_labels))
			cm = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]
			cm = np.around(cm, decimals=2)
			cm[np.isnan(cm)] = 0.0
			cm_full[:,:,counter] = cm
			counter += 1

	cm_mean = np.mean(cm_full,axis=2)
	cm_mean = np.around(cm_mean, decimals=2)
	cm_std = np.std(cm_full,axis=2)
	cm_std = np.around(cm_std, decimals=2)

	acc = np.mean(accuracy_test_full)
	acc = np.around(acc, decimals=2)
	print('acc: ',acc)
	acc_std = np.std(accuracy_test_full)
	acc_std	= np.around(acc_std, decimals=2)
	print('acc_std: ',acc_std)	

	plot_confusion_matrix_(cm_mean,cm_std, class_type,xlabels)
	plt.savefig(save_path+'confusion_ae_unseen_acc='+str(round(acc,2))+'.png', format='png', bbox_inches='tight',pad_inches=0)


#########################################################
## Plot confusion
#########################################################
def plot_confusion_matrix_(cm, classes,classes2,cmap=plt.cm.Greens):
	"""
	This function prints and plots the confusion matrix.
	Normalization can be applied by setting `normalize=True`.
	"""

	plt.close()
	plt.rcParams['figure.dpi'] = 300
	plt.rcParams['figure.figsize'] = 9, 9
	#   mpl.rcParams['font.family'] = 'Avenir'
	plt.rcParams['font.size'] = 32
	plt.rcParams['axes.linewidth'] = 2
	plt.rcParams['xtick.major.pad']= 10
	plt.rcParams['ytick.major.pad']= 10
	matplotlib.rc('text', usetex=True) #use latex for text

	# add amsmath to the preamble
	matplotlib.rcParams['text.latex.preamble']=[r"\usepackage{amsmath}"]
	plt.imshow(cm, interpolation='nearest', cmap=cmap)
	#   plt.title(title, pad = 25)
	#   plt.colorbar()
	tick_marks = np.arange(len(classes))
	plt.xticks(tick_marks, classes2,fontsize=24, weight='bold') #, rotation=45
	plt.yticks(tick_marks, classes,fontsize=24, weight='bold')
	plt.ylabel('True label', labelpad=10,fontsize=28, weight='bold')
	plt.xlabel('Predicted label', labelpad=10,fontsize=28, weight='bold')

	thresh = cm.max() / 2.
	for i, j in itertools.product(range(cm.shape[0]), range(cm.shape[1])):
		plt.text(j, i, cm[i, j],
			horizontalalignment="center",verticalalignment="center",fontsize=24, weight='bold',
			color="white" if cm[i, j] > thresh else "black")

	plt.tight_layout()
	# plt.show()

if plot_confusion_supplementary:
	num_epochs = 300
	name_save = './FINAL_PAPER_CONV2DTRANSPOSE/results_new_old/MMF'+'_w_recon='+str(recon_w_i)+'_w_metric='+str(metric_w_i)+'_w_cat='+str(cat_w_i)+'_w_kl='+str(kl_w_i)+'_im='+str(num_data1)+'_classes='+str(num_digits)+'_TM='+str(num_TM)+'_epoch='+str(num_epochs)+'_latent='+str(latent_dim)+'_norm_type='+norm_type+'_s='+str(s)+'_sig='+str(sig)+'_metric='+metric_loss
	xlabels = ['0', '1','2','3','4','5','6','7']
	class_type = ['T-shirt', 'Trouser','Dress','Coat','Sandal','Shirt','Sneaker','Boot']
	TM_ind_test = np.array([0,20,100])
	for TM_i, TM_ind_test_i in enumerate(TM_ind_test):
		name = name_save+'_TM='+str(TM_ind_test_i).zfill(2)
		if (TM_ind_test_i == 0) | (TM_ind_test_i == 20) | (TM_ind_test_i == 50) | (TM_ind_test_i == 70) | (TM_ind_test_i == 100):
			test_image_org,recon_test_org,test_image,recon_test,test_image1,recon_test0,x_test,y_test,z_test,z_x_full,z_mean_x_full,recon_full,predicted_labels_full,acc = hkl.load(name)
		else:
			x_test,y_test,z_test,z_x_full,z_mean_x_full,recon_full,predicted_labels_full,acc = hkl.load(name)
	
		num_data = 8000
		y_test = np.squeeze(y_test[num_data:])
		predicted_labels = np.squeeze(predicted_labels_full[num_data:])
		print('acc: ',acc)
		accuracy_test = sklearn.metrics.accuracy_score(y_test, predicted_labels)
		print('accuracy_test: ',accuracy_test)

		cm =  confusion_matrix(y_test, predicted_labels, unique_labels(y_test, predicted_labels))
		cm = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]
		cm = np.around(cm, decimals=2)
		cm[np.isnan(cm)] = 0.0	

		plot_confusion_matrix_(cm, class_type,xlabels)
		plt.savefig(save_path+'confusion_gmvae_TM='+str(TM_ind_test_i)+'_acc='+str(round(acc,2))+'.png', format='png', bbox_inches='tight',pad_inches=0)


if plot_confusion_AE_supplementary:

	num_epochs = 100
	path = '/home/aa587/codes/VAE/Python/MMF_expirements/compound_bend/DEEP_new_2/FINAL/results_new/'
	name_save = path+'MMF_im='+str(num_data1)+'_classes='+str(num_digits)+'_TM='+str(num_TM)+'_epoch='+str(num_epochs)+'_norm_type='+norm_type+'_s='+str(s)+'_sig='+str(sig)+'_classification_results'
	y_test,acc,predicted_labels_full = hkl.load(name_save)
	num_data = 8000
	y_test = np.squeeze(y_test[num_data:])

	xlabels = ['0', '1','2','3','4','5','6','7']
	class_type = ['T-shirt', 'Trouser','Dress','Coat','Sandal','Shirt','Sneaker','Boot']
	accuracy_test_full = []
	TM_ind_test = np.array([0,10,20,30,40,50,60,70,80,90,100])
	counter = 0
	cm_full = np.empty((len(xlabels),len(xlabels),5))
	for TM_i, TM_ind_test_i in enumerate(TM_ind_test):

		if (TM_ind_test_i == 0) | (TM_ind_test_i == 20) | (TM_ind_test_i == 100):

			predicted_labels = np.squeeze(predicted_labels_full[TM_i])
			predicted_labels = predicted_labels[num_data:]
			accuracy_test = sklearn.metrics.accuracy_score(y_test, predicted_labels)
			print('accuracy_test: ',accuracy_test)

			cm =  confusion_matrix(y_test, predicted_labels, unique_labels(y_test, predicted_labels))
			cm = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]
			cm = np.around(cm, decimals=2)
			cm[np.isnan(cm)] = 0.0	

			plot_confusion_matrix_(cm, class_type,xlabels)
			plt.savefig(save_path+'confusion_ae_TM='+str(TM_ind_test_i)+'_acc='+str(round(accuracy_test,2))+'.png', format='png', bbox_inches='tight',pad_inches=0)

#########################################################
## Plot PCA raw data
#########################################################
# def plot_latentspace(embedding, y, name):
#     fig = plt.figure(figsize=(8, 6))
#     plt.scatter(embedding[:, 0], embedding[:, 1], c=y, marker='o',
#                 edgecolor='none', cmap=plt.cm.get_cmap('jet', len(np.unique(y))), s=10)
#     plt.colorbar()
#     plt.close(fig)
#     # plt.show()
#     fig.savefig(name,bbox_inches='tight',pad_inches=0)

# def plot_latentspace_3D(embedding, y_train, num_classes, name):
#     # fontsize = 20
#     # plt.rcParams["font.size"] = fontsize
#     # plt.rcParams["savefig.transparent"] = False
#     fig = plt.figure(figsize=(10, 10))
#     ax = fig.add_subplot(111, projection='3d')
#     ax.set(facecolor = "white")
#     ax.set_xlabel("PC1",fontsize = 20)
#     ax.set_ylabel("PC2",fontsize = 20)
#     ax.set_zlabel("PC3",fontsize = 20)
#     # ax.view_init(30, 60)
#     # Hide grid lines
#     ax.grid(False)
#     # Hide axes ticks
#     ax.set_xticks([])
#     ax.set_yticks([])
#     ax.set_zticks([])

#     p = ax.scatter(embedding[:, 0], embedding[:, 1], embedding[:, 2],
#         c=y_train, marker='o',edgecolor='none',s=15)

# #     if num_classes == 8:
# #         colors = ['g', 'b','chocolate','y','rosybrown','paleturquoise', 'r','m']  # G -> R -> B
# #         from matplotlib.colors import LinearSegmentedColormap
# #         cmap = LinearSegmentedColormap.from_list('my_list', colors, N=8)
# #         p = ax.scatter(embedding[:, 0], embedding[:, 1], embedding[:, 2],
# #         c=y_train, marker='o',edgecolor='none', cmap=cmap, s=15) #plt.cm.get_cmap('jet', len(np.unique(y_train)))
# #         # ax.view_init(elev=30., azim=210) #(30, 210), (15,60)
# #         ax.view_init(elev=15., azim=60) #(15,60), (30,45)
# #         # produce a legend with the unique colors from the scatter
# #         legend1 = ax.legend(*p.legend_elements(),loc='upper left', bbox_to_anchor=(0.74, 0.8), ncol = 1,columnspacing=0,markerscale=2,handletextpad=0,fontsize = 20)
# #         legend1.get_texts()[0].set_text('T-shirt')
# #         legend1.get_texts()[1].set_text('Trouser')
# #         legend1.get_texts()[2].set_text('Dress')
# #         legend1.get_texts()[3].set_text('Coat')
# #         legend1.get_texts()[4].set_text('Sandal')
# #         legend1.get_texts()[5].set_text('Shirt')
# #         legend1.get_texts()[6].set_text('Sneaker')
# #         legend1.get_texts()[7].set_text('Boot')
# #         ax.add_artist(legend1)

#     # for ii in range(0,370,15):
#     #     for jj in range(0,65,15):
#     #         ax.view_init(elev=jj, azim=ii)
#     #         fig.savefig(name+"movie_%d_%d.png" % (jj,ii), format='png', bbox_inches='tight')
#     fig.savefig(name, format='png', bbox_inches='tight',pad_inches=0)
#     # fig.show()

# if pca_numerical:

#         z0_full = []
#         z_full = []
#         zf_full = []
#         y0_full = []
#         y_full = []
#         yf_full = []
#         ave_snr_mean = []
#         TM_ind_test = np.array([0,10,20,30,40,50,60,70,80,90,100])
#         for TM_i, TM_ind_test_i in enumerate(TM_ind_test):
#                 print('TM = ',TM_ind_test_i)
#                 name_save = './FINAL_PAPER_CONV2DTRANSPOSE/results_new/MMF'+'_w_recon='+str(recon_w_i)+'_w_metric='+str(metric_w_i)+'_w_cat='+str(cat_w_i)+'_w_kl='+str(kl_w_i)+'_im='+str(num_data1)+'_classes='+str(num_digits)+'_TM='+str(num_TM)+'_epoch='+str(num_epochs)+'_latent='+str(latent_dim)+'_norm_type='+norm_type+'_s='+str(s)+'_sig='+str(sig)+'_metric='+metric_loss
#                 name = name_save+'_TM='+str(TM_ind_test_i).zfill(2)
#                 if (TM_ind_test_i == 0) | (TM_ind_test_i == 20) | (TM_ind_test_i == 50) | (TM_ind_test_i == 70) | (TM_ind_test_i == 100):
#                         _,_,_,_,_,_,_,y_test,_,z_x_full,z_mean_x_full,_,_,_ = hkl.load(name)
#                 else:
#                         _,y_test,_,z_x_full,z_mean_x_full,_,_,_ = hkl.load(name)

#                 z_mean_x_full = z_mean_x_full[(y_test != 2) & (y_test != 8)]
#                 y_test = y_test[(y_test != 2) & (y_test != 8)]
#                 z0_full.append(z_mean_x_full[:8000])
#                 z_full.append(z_mean_x_full[8000:])
#                 zf_full.append(z_mean_x_full)

#                 y0_full.append(y_test[:8000])
#                 y_full.append(y_test[8000:])
#                 yf_full.append(y_test)

#                 e0 = PCA(n_components=3).fit_transform(z_mean_x_full[:8000])
#                 plot_latentspace_3D(e0, y_test[:8000], 8, save_path+"latent0_TM="+str(TM_ind_test_i)+".png")

#                 e = PCA(n_components=3).fit_transform(z_mean_x_full[8000:])
#                 plot_latentspace_3D(e, y_test[8000:], 8, save_path+"latent_TM="+str(TM_ind_test_i)+".png")

#                 ef = PCA(n_components=3).fit_transform(z_mean_x_full)
#                 plot_latentspace_3D(ef, y_test, 8, save_path+"latent_f_TM="+str(TM_ind_test_i)+".png")


#         z0_full = np.vstack(z0_full); y0_full = np.hstack(y0_full)
#         z_full = np.vstack(z_full); y_full = np.hstack(y_full)
#         zf_full = np.vstack(zf_full); yf_full = np.hstack(yf_full)

#         e0 = PCA(n_components=3).fit_transform(z0_full)
#         plot_latentspace_3D(e0, y0_full, 8, save_path+"latent0_FULL"+".png")

#         e = PCA(n_components=3).fit_transform(z_full)
#         plot_latentspace_3D(e, y_full, 8, save_path+"latent_FULL"+".png")

#         ef = PCA(n_components=3).fit_transform(zf_full)
#         plot_latentspace_3D(ef, yf_full, 8, save_path+"latent_f_FULL"+".png")


# -----------------------------------------------------------------------------------------------
# -----------------------------------------------------------------------------------------------
# ---------

print('Done!')
