from __future__ import print_function
import numpy as np # For support with arrays ../
from matplotlib import pyplot #plot like matlab
import matplotlib

from unetMod import *

import h5py # For easier access to big data

from tensorflow.compat.v1 import ConfigProto
from tensorflow.compat.v1 import InteractiveSession
import warnings
warnings.filterwarnings('ignore')

config = ConfigProto()
config.gpu_options.allow_growth = True
session = InteractiveSession(config=config)

Npoints = 1
Ntrain = 900
Nval = 50
Ntest = 50
'''
MNIST_images = np.load('./data/MNIST_64.npy') 
inverted_MNIST_images = 255- MNIST_images
combined_MNIST = np.append(MNIST_images,inverted_MNIST_images, axis=3)
combined_MNIST = np.repeat(np.repeat(combined_MNIST,4,axis=1),4,axis =2)
combined_norm_MNIST = combined_MNIST/255

# plt.imshow(combined_norm_MNIST[0,:,:,0])
# plt.colorbar()
# plt.show()

msk = combined_norm_MNIST>0.95
# print(msk.shape)
# plt.imshow(msk[0,:,:,0])
# plt.colorbar()
# plt.show()

combined_norm_MNIST = msk.astype(int) #prepare input data
print(combined_norm_MNIST.shape)
# plt.imshow(combined_norm_MNIST[0,:,:,0])
# plt.colorbar()
# plt.show()
'''

MNIST_images = np.load('./data/MNIST_64.npy') # the network requires the image and its negative as the input.
combined_MNIST = MNIST_images
combined_MNIST = np.repeat(np.repeat(combined_MNIST,4,axis=1),4,axis =2)#reshape MNIST to 256x256
combined_norm_MNIST = combined_MNIST/255

Y_train = combined_norm_MNIST[:Ntrain,:,:,:]
Y_val = combined_norm_MNIST[Ntrain:Ntrain+Nval,:,:,:]
Y_test = combined_norm_MNIST[Ntrain+Nval:Ntrain+Nval+Ntest,:,:,:]

model = get_model_deep_speckle()

model.load_weights('testTwoDiff_grayscale1input_noflip_TrueMspeck009.h5') #load model weights
speckle = np.zeros(((Ntrain+Nval+Ntest),256,256))

# mspeckle = np.load('./data/average_speckle.npy')
mspeckle = np.load('./data/average_speckle'+str(9).zfill(3)+'.npy') #average intensity should be subtracted from each output pattern

speckle = np.load('./data/P'+str(00).zfill(2)+'.npy')
speckle = speckle.astype(float)
speckle = speckle - mspeckle
    
for i in range(len(speckle)):
    speckle[i,:,:] = speckle[i,:,:]/np.max(np.abs(speckle[i,:,:])) 

# pyplot.imshow(speckle[10, :, :])
# pyplot.colorbar()
# pyplot.show()

speckle_conv = speckle.reshape(len(speckle),256,256,1)

X_train = speckle_conv[:Ntrain,:,:,:]                       # The set that we train with.
X_val = speckle_conv[Ntrain:Ntrain+Nval,:,:,:]              # The set that we validate with whilst training.
X_test = speckle_conv[Ntrain+Nval:Ntrain+Nval+Ntest,:,:,:]# The set that we test with after training.

Y_pred = model.predict(X_test[:,:,:,:], batch_size=2)
Y_truth = Y_test

print(Y_pred.shape)
print(Y_truth.shape)

# Y_pred = model.predict(X_train[500:550,:,:,:], batch_size=2) #make prediction
# Y_truth = Y_train[500:550,:,:,:]

fig = pyplot.figure(figsize = (20,20))

p=0

n_mon_x = 2
n_mon_y = 20
resz =64
resz1 = np.int(np.round(256/resz))
disp_arr = np.zeros((n_mon_x*resz*2,n_mon_y*resz))
for i in range(n_mon_x):
    for j in range(n_mon_y):
        tmp_truth = Y_truth[p+i*n_mon_y + j,:,:,0]
        tmp_pred = Y_pred[p+i*n_mon_y + j,:,:,0]
        disp_arr[2*i*resz:(2*i+1)*resz,j*resz:(j+1)*resz] = tmp_truth.reshape(resz,resz1,resz,resz1).mean(axis = 1).mean(axis=2)
        disp_arr[(2*i+1)*resz:(2*i+2)*resz,j*resz:(j+1)*resz] = 1*tmp_pred.reshape(resz,resz1,resz,resz1).mean(axis = 1).mean(axis=2)
pyplot.imshow(disp_arr)
pyplot.show()

f, axarr = pyplot.subplots(10, 3) 
for i in range(10):
    axarr[i, 0].imshow(X_test[i, :, :, 0].reshape((256, 256)))
    axarr[i, 1].imshow(Y_pred[i, :, :, 0].reshape((256, 256)))
    axarr[i, 2].imshow(Y_truth[i, :, :, 0].reshape((256, 256)))
pyplot.show()

pyplot.imshow(X_test[0, :, :, 0].reshape((256, 256)))
pyplot.colorbar()
pyplot.show()


