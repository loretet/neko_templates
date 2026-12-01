#%% why is subsidence crashing? Maybe too strong? Reduce dt?

import matplotlib.pyplot as plt
import xarray as xr
import numpy as np

def find_recent_run(dat_file,column=0):
    start_idx = np.where(dat_file[::-1, column] == 0.0000000000000000)[0][0] # find beginning of last run from the bottom up
    start_idx = len(dat_file) - start_idx - 1  # convert index back to normal orientation
    return dat_file[start_idx:] # select only the most recent run

path = "/cfs/klemming/projects/supr/abl-les-ldl/coriolis/subsidence/mixed_20_UVCor_EW"

wmles = find_recent_run(np.loadtxt(path + "/wmles.dat",delimiter=","),column=5)

fig,axs = plt.subplots(5,1,sharex=True,figsize=(9, 12))
axs = axs.flatten()
fig.suptitle("WMLES diagnostics")
time = np.linspace(0,len(wmles[:82912,1]),len(wmles[:82912,1]))

axs[0].plot(time,wmles[:82912,1], color='k')
axs[0].set_title(r"$u_{\tau}$ (ms-1)")

axs[1].plot(time,wmles[:82912,2], color='b',label=r"$u$")
axs[1].set_title("$u, v, w$ (ms-1)")
axs[1].plot(time,wmles[:82912,3], color='r',label=r"$v$")
axs[1].plot(time,wmles[:82912,4], color='g',label=r"$w$")

axs[2].plot(time,wmles[:82912,6], color='k',label=r"$L$")
axs[2].set_title("$L,L_{min},L_{max}$ (m)")              
axs[2].plot(time,wmles[:82912,7], color='k',ls="dotted",label=r"$L_{min}$")
axs[2].plot(time,wmles[:82912,8], color='k',ls="dashed",label=r"$L_{max}$")

axs[3].plot(time,wmles[:82912,9], color='k',ls="dashed",label=r"$\theta$")
axs[3].set_title(r"$\theta, \theta_s$ (K)")
axs[3].plot(time,wmles[:82912,10], color='k',label=r"$\theta_s$")

axs[4].plot(time,wmles[:82912,11], color='k')
axs[4].set_title("$Ri$ (-)")
axs[4].set_xlabel("$Timesteps$ (-)")
[ax.legend() for ax in axs]
plt.tight_layout()


# %%
