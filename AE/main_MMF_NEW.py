# autopep8 -i main_mnist.py
'''
MMF
compound raster AE
results_new_old, x_test=8000 (no new classes) - used for confusion matrix
results_new, x_test=10000 (with new classes) - used for psnr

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
# TM_ind_test = np.array([0,10,20,30,40,50,60,70,80,90,100])
TM_ind_test = np.array([10])
num_epoch = 10
batch_size = 100

sig = 0.015 #10000
s = 10
norm_type = 'BW+NONE'

name_save = './FINAL/results_new/MMF_im='+str(num_data1)+'_classes='+str(num_digits)+'_TM='+str(num_TM)+'_epoch='+str(num_epoch)+'_norm_type='+norm_type+'_s='+str(s)+'_sig='+str(sig)

# Include the epoch in the file name (uses `str.format`)
checkpoint_path = "./FINAL/output/cp-{epoch:04d}.ckpt"
checkpoint_dir = os.path.dirname(checkpoint_path)

# Create a callback that saves the model's weights every 5 epochs
cp_callback = tf.keras.callbacks.ModelCheckpoint(
    filepath=checkpoint_path, 
    verbose=1, 
    save_weights_only=True,
    save_freq=5*batch_size)

train_model = 1
test_model = 1
train_classifier_flag = 1
if train_model:

	x_train_, y_train_, x_test_, y_test_ = read_dataset('fashion-mnist')
	
	x_train1, y_train1, _, _ = split_dataset(x_train_, y_train_, digits_ind, num_data1)
	x_test1, y_test1, x_test2, y_test2 = split_dataset(x_test_, y_test_, digits_ind, num_data2)

	x_train, y_train, z_train = data2speckles(x_train1, y_train1, im_size, TM_ind,sig,s,norm_type)
	x_test, y_test, z_test = data2speckles(x_test1, y_test1, im_size, TM_ind_test,sig,s,norm_type)

	model = get_model_deep_speckle()  # create model 
	# model.save_weights(checkpoint_path.format(epoch=0))

	t0 = time.time()
	# model.fit(x_train, z_train, validation_data=(x_test, z_test), callbacks=[cp_callback],
        #       epochs=num_epoch, shuffle=True, batch_size=batch_size)
	model.fit(x_train, z_train, validation_data=(x_test, z_test),
              epochs=num_epoch, shuffle=True, batch_size=batch_size)
	t1 = time.time() - t0
	print(t1)
	print(int(t1/60))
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
	
	model2 = Classifier(latent_dims=256, target_shape=num_digits)
	optimizer = tf.keras.optimizers.Adam(learning_rate=1e-4, amsgrad=True)
	print('Model output shape:', model2(tf.zeros([100, 64, 64, 1])).shape)
	model2.summary()

	if train_classifier_flag:
		x_train, y_train, z_train = data2speckles(x_train1, y_train1, im_size, TM_ind,sig,s,norm_type,shuffling=True)

		recon_train = model.predict(x_train)

		train_dataset = tf.data.Dataset.from_tensor_slices((recon_train, y_train))
		train_dataset = train_dataset.batch(batch_size).prefetch(buffer_size=tf.data.experimental.AUTOTUNE)

		test_dataset = tf.data.Dataset.from_tensor_slices((recon_train[:1000], y_train[:1000]))
		test_dataset = test_dataset.batch(batch_size).prefetch(buffer_size=tf.data.experimental.AUTOTUNE)
		train_classifier(model2, optimizer, train_dataset,test_dataset)
		model2.save_weights(name_save+'_classifier.h5')	
	else:
		model2.load_weights(name_save+'_classifier.h5')



	accuracy_test_full = []
	predicted_labels_full = []
	for TM_i, TM_ind_test_i in enumerate(TM_ind_test):
		print('TM = ',TM_ind_test_i)

		x_test, y_test, z_test = data2speckles(x_test1, y_test1, im_size, [TM_ind_test_i],sig,s,shuffling=False)

		recon = model.predict(x_test)
		predicted_labels1 = model2(recon)
		predicted_labels = tf.argmax(predicted_labels1, axis=1)
		predicted_labels = tf.make_ndarray(tf.make_tensor_proto(predicted_labels)) 
		accuracy_test = accuracy_score(y_test, predicted_labels)
		print(accuracy_test)

		accuracy_test_full.append(accuracy_test)
		predicted_labels_full.append(predicted_labels)


	hkl.dump([y_test,accuracy_test,predicted_labels_full], name_save+'_classification_results')

print("Done...")