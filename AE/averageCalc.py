# -*- coding: utf-8 -*-
"""
Created on Tue Nov 26 11:17:08 2019

@author: is113n
"""
import numpy as np

Npoints = 96


mspeck =  np.zeros((256,256))

for k in range(Npoints):
    tmpsp = np.float(np.load('P'+str(k).zfill(2)+'.npy'))
    mspeck = mspeck + tmpsp.mean(0)
    print(k)

np.save('average_speckle.npy',mspeck/Npoints)