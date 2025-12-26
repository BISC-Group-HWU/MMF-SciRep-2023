#-*- coding: utf-8 -*-
from __future__ import print_function
import numpy as np
import time
from unetMod import *
import h5py 
import os 
from matplotlib import pyplot #plot like matlab

from tensorflow.compat.v1 import ConfigProto
from tensorflow.compat.v1 import InteractiveSession
import warnings

if __name__ == "__main__":
    
    Npoints = 10
    Ntrain = 900
    Nval = 50
    Ntest = 50
   
    MNIST_images = np.load('./data/MNIST_64.npy') # the network requires the image and its negative as the input.
    combined_MNIST = MNIST_images 
    # inverted_MNIST_images = 255 - MNIST_images
    # combined_MNIST = np.append(MNIST_images,inverted_MNIST_images, axis=3) #forming the input array
    combined_MNIST = np.repeat(np.repeat(combined_MNIST,4,axis=1),4,axis =2)#reshape MNIST to 256x256
    combined_norm_MNIST = combined_MNIST/255
    # msk = combined_norm_MNIST>0.95
    # combined_norm_MNIST = msk.astype(int) # binarize
    
    Y_train = combined_norm_MNIST[:Ntrain,:,:,:]
    Y_val = combined_norm_MNIST[Ntrain:Ntrain+Nval,:,:,:]
    Y_test = combined_norm_MNIST[Ntrain+Nval:Ntrain+Nval+Ntest,:,:,:]
    
    model = get_model_deep_speckle() #create model

    mspeck =  np.zeros((256,256))
    mspeck = mspeck.astype(float)
    
    for k in range(Npoints):
        tmpsp = np.load('./data/P'+str(k).zfill(2)+'.npy')
        tmpsp = tmpsp.astype(float)
        mspeck = mspeck + tmpsp.mean(0)
        print(k)

    mspeck = mspeck/Npoints
    pyplot.imshow(mspeck)
    pyplot.colorbar()
    pyplot.show()

    np.save('./data/average_speckle'+str(k).zfill(3)+'.npy',mspeck)
    
    # mspeckle = np.load('./data/average_speckle'+str(k).zfill(3)+'.npy') #average intensity should be subtracted from each output pattern
    
    speckle = np.zeros(((Ntrain+Nval+Ntest),256,256)) 
    speckle = np.load('./data/P'+str(00).zfill(2)+'.npy')
    speckle = speckle.astype(float)
    # speckle = speckle - mspeckle

    for i in range(len(speckle)):
        # speckle[i,:,:] = np.flipud(speckle[i,:,:]/np.max(np.abs(speckle[i,:,:])))
        speckle[i,:,:] = speckle[i,:,:]/np.max(np.abs(speckle[i,:,:])) #try to normalize between [0 1]
    
    speckle_conv = speckle.reshape(len(speckle),256,256,1)

    X_train = speckle_conv[:Ntrain,:,:,:]                
    X_val = speckle_conv[Ntrain:Ntrain+Nval,:,:,:]        
    X_test = speckle_conv[Ntrain+Nval:Ntrain+Nval+Ntest,:,:,:]
    print(X_train.shape)
        
    #load the output data
    for k in range(1,Npoints):
        print(k)
        speckle = np.load('./data/P'+str(k).zfill(2)+'.npy')
        speckle = speckle.astype(float)
        # speckle = speckle - mspeckle
        
        for i in range(len(speckle)):
            # speckle[i,:,:] = np.flipud(speckle[i,:,:]/np.max(np.abs(speckle[i,:,:])))
            speckle[i,:,:] = speckle[i,:,:]/np.max(np.abs(speckle[i,:,:]))
    
        speckle_conv = speckle.reshape(len(speckle),256,256,1)

        X_train = np.append(X_train,speckle_conv[:Ntrain,:,:,:], axis=0)
        X_val = np.append(X_val,speckle_conv[Ntrain:Ntrain+Nval,:,:,:], axis=0)
        X_test = np.append(X_test,speckle_conv[Ntrain+Nval:Ntrain+Nval+Ntest,:,:,:], axis=0)

        Y_train = np.append(Y_train,combined_norm_MNIST[:Ntrain,:,:,:], axis=0)
        Y_val = np.append(Y_val,combined_norm_MNIST[Ntrain:Ntrain+Nval,:,:,:], axis=0)
        Y_test = np.append(Y_test,combined_norm_MNIST[Ntrain+Nval:Ntrain+Nval+Ntest,:,:,:], axis=0)

        print(X_train.shape)
        print(Y_train.shape)
        
    t0 = time.time()
    model.fit(X_train, Y_train, validation_data=(X_val, Y_val), epochs=50, shuffle = True, batch_size=10)
    t1 = time.time()
    
    print('Elapsed time: ', t1-t0, 's')
    model.save('testTwoDiff_grayscale1input_noflip_NoMspeck_test2float_'+str(k).zfill(3)+'.h5')
    
    print(k)
    
    
