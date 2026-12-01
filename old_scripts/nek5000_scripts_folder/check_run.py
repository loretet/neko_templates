# -*- coding: utf-8 -*-

"""
Created on 2024-01-18
Author: Lorenzo Donati 

Plot quantities useful for diagnostics of the simulation

"""

#%%
import numpy as np
import os
# abspath = os.path.abspath(__file__)
# dname = os.path.dirname(abspath)
# os.chdir(dname)
# if os.path.basename(os.path.normpath(os.getcwd()))=='scripts':
# 	os.chdir('..')
#import matplotlib
#matplotlib.use('TkAgg') # X11 backend
import matplotlib.pyplot as plt
plt.rcParams['figure.dpi'] = 600

#############################################################################################################################

file_path = 'diagnostics.dat'
t_final = 15000.0
finished = 1

#############################################################################################################################

# initial plot setup
fig, axs = plt.subplots(3, 1, sharex=True, figsize=(8, 10))
axs[0].set_ylabel('Friction velocity',   color='blue')
axs[1].set_ylabel('Adaptive time step',  color='red')
axs[2].set_ylabel('CFL number',          color='orange')
axs[2].set_xlabel('Timestep')

# real time plotting
flag = True
while flag==True:
    # extract data
    data = np.loadtxt(file_path, delimiter=',')
    timestep = data[:, 0]
    u_tau = data[:, 1]
    dt = data[:, 2]
    CFL = data[:, 3]
    # update plots
    axs[0].clear()
    axs[1].clear()
    axs[2].clear()
    axs[0].plot(timestep,  u_tau, label='Friction velocity',   color='blue')
    axs[1].plot(timestep,  dt,    label='Adaptive time step',  color='red')
    axs[2].plot(timestep,  CFL,   label='CFL number',          color='orange')
    axs[2].set_xlabel('Timestep')
    axs[0].legend()
    axs[1].legend()
    axs[2].legend()
    fig.show()

    plt.savefig("diagnostics.png") #somehow the X server doesn't plot the results realtime. This is a workaround

    # interrupt the plotting
    if data[-1,0]==t_final or finished==1:
        flag = False
        
print('Simulation is over')

# %%
