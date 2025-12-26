# autopep8 -i main_mnist.py
'''
MMF
'''

#-*- coding: utf-8 -*-
from __future__ import print_function
import numpy as np
import time
from unetMod import *
import h5py
import os
from matplotlib import pyplot  # plot like matlab
from scipy.io import loadmat, savemat
from skimage.transform import resize
from partition import *
from plots import *
import hickle as hkl
from Classifier_model import Classifier
from Classifier import train_classifier
from sklearn.metrics import accuracy_score

from tensorflow.compat.v1 import ConfigProto
from tensorflow.compat.v1 import InteractiveSession
import warnings
warnings.filterwarnings('ignore')

# os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'
# os.environ['TF_XLA_FLAGS'] = '--tf_xla_enable_xla_devices'
# os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
os.environ["CUDA_VISIBLE_DEVICES"] = "2"

# from tensorflow.python.client import device_lib
# print(device_lib.list_local_devices())

sess = tf.compat.v1.Session(
    config=tf.compat.v1.ConfigProto(log_device_placement=True))
# print("Num GPUs Available: ", len(tf.config.list_physical_devices('GPU')))
print(tf.test.gpu_device_name())
print(tf.test.is_gpu_available())

im_size = 64
num_data1 = 6000
num_data2 = 1000
digits_ind = np.array([0, 1, 3, 4, 5, 6, 7, 9])
num_digits = len(digits_ind)
train_proportion = 0.9
TM_ind = np.array([10,30,50,70,100])
num_TM = len(TM_ind)
TM_ind_test = np.array([100])
num_epoch = 100
batch_size = 100

sig = 0.015 #10000
s = 10
norm_type = 'BW+NONE'


name_save = './FINAL/MMF_im='+str(num_data1)+'_classes='+str(num_digits)+'_TM='+str(num_TM)+'_epoch='+str(num_epoch)+'_norm_type='+norm_type+'_s='+str(s)+'_sig='+str(sig)
name = 	    './FINAL/MMF_im='+str(num_data1)+'_classes='+str(num_digits)+'_TM='+str(num_TM)+'_epoch='+str(num_epoch)+'_norm_type='+norm_type+'_s='+str(s)+'_sig='+str(sig)+'_TM='+str(TM_ind_test[0]).zfill(2)

# Include the epoch in the file name (uses `str.format`)
checkpoint_path = "./FINAL/output/cp-{epoch:04d}.ckpt"
checkpoint_dir = os.path.dirname(checkpoint_path)

# Create a callback that saves the model's weights every 5 epochs
cp_callback = tf.keras.callbacks.ModelCheckpoint(
    filepath=checkpoint_path, 
    verbose=1, 
    save_weights_only=True,
    save_freq=5*batch_size)

train_model = 0
test_model = 0
test_MLP = 1
if train_model:

	x_train_, y_train_, x_test_, y_test_ = read_dataset('fashion-mnist')
	
	x_train1, y_train1, _, _ = split_dataset(x_train_, y_train_, digits_ind, num_data1)
	x_test1, y_test1, x_test2, y_test2 = split_dataset(x_test_, y_test_, digits_ind, num_data2)

	x_train, y_train, z_train = data2speckles(x_train1, y_train1, im_size, TM_ind,sig,s,norm_type)
	x_test, y_test, z_test = data2speckles(x_test1, y_test1, im_size, TM_ind_test,sig,s,norm_type)

	model = get_model_deep_speckle()  # create model 
	model.save_weights(checkpoint_path.format(epoch=0))

	t0 = time.time()
	model.fit(x_train, z_train, validation_data=(x_test, z_test), callbacks=[cp_callback],
              epochs=num_epoch, shuffle=True, batch_size=batch_size)
	t1 = time.time() - t0
	print(int(t1/3600))

	model.save(name_save+'.h5')
	# model.save_weights(name_save+'_weights')

if test_model:
	model = get_model_deep_speckle()  # create model 
	# model.load_weights(name_save+'_model.h5')
	# model.load_weights(name_save+'.h5')

	os.listdir(checkpoint_dir)
	latest = tf.train.latest_checkpoint(checkpoint_dir)
	print(latest)

	model.load_weights(latest)

	# model.load_weights(checkpoint_path.format(epoch=38))

	x_train_, y_train_, x_test_, y_test_ = read_dataset('fashion-mnist')
	x_train1, y_train1, _, _ = split_dataset(x_train_, y_train_, digits_ind, num_data1)
	x_test1, y_test1, x_test2, y_test2 = split_dataset(x_test_, y_test_, digits_ind, num_data2)
	x_train, y_train, z_train = data2speckles(x_train1, y_train1, im_size, TM_ind,sig,s,norm_type)
	x_test, y_test, z_test = data2speckles(x_test1, y_test1, im_size, TM_ind_test,sig,s,norm_type)

	recon_train = model.predict(x_train)
	recon = model.predict(x_test)
	ave_psnr = plot_reconstruction(recon, z_test, y_test, num_digits, name+'_Recon_SNR=')

	#=============== test real ===========================
	def readLabview(filepath):
		arraySize = np.fromfile(filepath, dtype='>u4',count=2)
		return(np.fromfile(filepath, dtype='>d', offset=8).reshape(arraySize))

	FMNIST_images = loadmat('FMNIST_test_64.mat')
	z1 = FMNIST_images['x_FMNIST'].reshape((20, -1)).astype(np.float32)
	y1 = y_test2[:20].astype(np.int32)
	test_image_org, y, z = data2speckles(z1, y1, im_size, TM_ind_test,sig,s,norm_type,shuffling=False)

	W_test = readLabview('/home/aa587/codes/VAE/Python/MMF_expirements/Data/Compound_Bend_Raster/'+str(TM_ind_test[0]).zfill(2)+'/W.dat').astype("float32")
	W_test = np.sum(W_test[:,27:32],axis=1)
	B_test = readLabview('/home/aa587/codes/VAE/Python/MMF_expirements/Data/Compound_Bend_Raster/'+str(TM_ind_test[0]).zfill(2)+'/B.dat').astype("float32")
	B_test = np.sum(B_test[:,27:32],axis=1)

	test_image = np.zeros((20, 4096))
	for i in range(20):
		data_ = readLabview('/home/aa587/codes/VAE/Python/MMF_expirements/Data/Compound_Bend_Raster/'+str(TM_ind_test[0]).zfill(2)+'/F'+str(i+1)+'.dat')
		test_image[i] = np.sum(data_[:,27:32],axis=1) #try max
		test_image[i] = (test_image[i] - B_test) / (W_test-B_test)
		test_image[i] = test_image[i]/np.max(np.abs(test_image[i]))
	test_image = test_image.reshape((20,im_size,im_size,1)).astype("float32")

	test_image1 = np.zeros((20, 4096))
	for i in range(20):
		data_ = readLabview('/home/aa587/codes/VAE/Python/MMF_expirements/Data/Compound_Bend_Raster/'+str(TM_ind_test[0]).zfill(2)+'/F'+str(i+1)+'.dat')
		test_image1[i] = np.sum(data_[:,27:32],axis=1) #try max
		test_image1[i] = test_image1[i]/np.max(np.abs(test_image1[i]))
	test_image1 = test_image1.reshape((20,im_size,im_size,1)).astype("float32")

	recon_test_org = model.predict(test_image_org)
	ave_psnr = plot_reconstruction_realdata(test_image_org,recon_test_org,z,name+'_Recon_real_org_SNR=')
	recon_test = model.predict(test_image)
	ave_psnr = plot_reconstruction_realdata(test_image,recon_test,z,name+'_Recon_real_SNR=')
	recon_test1 = model.predict(test_image1)
	ave_psnr0 = plot_reconstruction_realdata(test_image1,recon_test1,z,name+'_Recon_real0_SNR=')

	hkl.dump([test_image_org,recon_test_org,test_image,recon_test,test_image1,recon_test1,x_test,y_test,z_test,recon,x_train, y_train, z_train,recon_train], name)



if test_MLP:

	# model = get_model_deep_speckle()  # create model 

	# os.listdir(checkpoint_dir)
	# latest = tf.train.latest_checkpoint(checkpoint_dir)
	# print(latest)

	# model.load_weights(latest)

	# x_train_, y_train_, x_test_, y_test_ = read_dataset('fashion-mnist')
	# x_train1, y_train1, _, _ = split_dataset(x_train_, y_train_, digits_ind, num_data1)
	# x_test1, y_test1, x_test2, y_test2 = split_dataset(x_test_, y_test_, digits_ind, num_data2)
	# x_train, y_train, z_train = data2speckles(x_train1, y_train1, im_size, TM_ind,sig,s,norm_type)
	# x_test, y_test, z_test = data2speckles(x_test1, y_test1, im_size, TM_ind_test,sig,s,norm_type)

	# recon_train = model.predict(x_train)
	# recon = model.predict(x_test)

	test_image_org,recon_test_org,test_image,recon_test,test_image0,recon_test0,x_test,y_test,z_test,recon,x_train, y_train, z_train,recon_train = hkl.load(name)

	train_dataset = tf.data.Dataset.from_tensor_slices((recon_train, y_train))
	train_dataset = train_dataset.batch(batch_size).prefetch(buffer_size=tf.data.experimental.AUTOTUNE)

	test_dataset = tf.data.Dataset.from_tensor_slices((recon, y_test))
	test_dataset = test_dataset.batch(batch_size).prefetch(buffer_size=tf.data.experimental.AUTOTUNE)

	model = Classifier(latent_dims=256, target_shape=num_digits)
	optimizer = tf.keras.optimizers.Adam(learning_rate=1e-4, amsgrad=True)
	print('Model output shape:', model(tf.zeros([100, 64, 64, 1])).shape)
	model.summary()

	train_classifier(model, optimizer, train_dataset,test_dataset)
	model.save_weights(name+'_classifier.h5')

	# model.load_weights(name_save+'_classifier.h5')

	# predicted_labels_full = model(recon_train)
	# predicted_labels = tf.argmax(predicted_labels_full, axis=1)
	# accuracy_train = accuracy_score(y_test, predicted_labels)

	predicted_labels_full = model(recon)
	predicted_labels = tf.argmax(predicted_labels_full, axis=1)
	accuracy_test = accuracy_score(y_test, predicted_labels)

	# print("Training set score: %f" % accuracy_train)
	print("Test set score: %f" % accuracy_test)

	predicted_labels_full = model(recon_test0)
	predicted_labels_real0 = tf.argmax(predicted_labels_full, axis=1)

	predicted_labels_full = model(recon_test)
	predicted_labels_real = tf.argmax(predicted_labels_full, axis=1)


	hkl.dump([accuracy_test,predicted_labels,predicted_labels_real,predicted_labels_real0],name+'_MLP_results')



print("Done...")