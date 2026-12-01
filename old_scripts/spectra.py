#%%
import sys
sys.path.append('/cfs/klemming/home/l/ldl/Public/nektsrs/')  #tsrs not working with four scalars???
import os
import xarray as xr
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
plt.rcParams['image.cmap'] = 'magma' 
plt.rcParams['figure.dpi'] = 600
plt.rcParams.update({'figure.max_open_warning':0})

# preliminary data
# mother_folder = os.path.dirname(os.path.abspath(__file__))+"/"
mother_folder = "/cfs/klemming/projects/supr/kthmech/ldl/coriolis/"

img_dir = mother_folder + f"img_spectral_analysis_n60" #name of dir with pictures
img_dir ="/cfs/klemming/projects/snic/abl-les-ldl/coriolis/img_spectral_analysis_n60/" #name of dir with pictures

os.makedirs(f'{img_dir}/', exist_ok=True)

vars_i = [
    ["u","w","Umag","v","theta","phi2","phi3","phi4"],
    ["u","w","theta","phi2","phi3","phi4"] 
]
names_i = [
    ["u","v","$\sqrt{u^2 + v^2}$","w","$\\theta$","s","g","f"], 
    ["u","v","$\\theta$","s","g","f"]
]
lats = ["20"]
Lx = 5000
res = 60
T_I = 11000
T_F = 17000


cases = [mother_folder + case for case in [
            f"mixed_20_ref_WE_n60",
            f"mixed_20_UVCor_WE_n60",
            f"mixed_20_ref_EW_n60",
            f"mixed_20_UVCor_EW_n60",
        ]]


ds_p_list = []
zi_list = [620,620,620,620]
for c,case in enumerate(cases):
    ds_p_list.append( 
        xr.open_dataset(f"{case}/data/point_data_serial.nc")
        )
    # zi_list.append( 
    #     xr.open_dataset(case+"/z_i.nc").z_i.sel(time=slice(T_I, T_F)).mean(dim="time").values
    #     )

custom_lines = [ [Line2D([0], [0], color="black"),
                  Line2D([0], [0], color="red")],
                 [Line2D([0], [0], color="blue"),
                  Line2D([0], [0], color="green")]
]

# %% functions

def spectral_energy_density_2d(data, dx: float, dy: float):
    """
    Compute the two-dimensional spectral energy density of a signal, scaled such that
    the integral over the spectrum equals the variance of the signal

    Parameters:
        data (array):       2D array containing the signal
        dx (float):         spacing of the values in the data in the x-direction
        dy (float):         spacing of the values in the data in the y-direction

    Returns:
        S (array):          spectral energy density
        kx (array):         wavenumbers corresponding to S in the x-direction
        ky (array):         wavenumbers corresponding to S in the y-direction

    The spectral energy density S is defined as by equation 8.6.2b in Stull 1988,
    generalised to two dimensions.

    This function assumes that the signal has no trend, so no detrending is performed
    other than removing the mean. Furthermore, the signal is assumed to be periodic,
    and therefore the function does not perform any tapering at the ends of the data
    array.
    """

    import numpy as np

    Nx, Ny = data.shape
    detrended = data - data.mean()

    fft = np.fft.fft2(detrended)

    kx = np.fft.fftfreq(Nx, d=dx) * 2 * np.pi
    ky = np.fft.fftfreq(Ny, d=dy) * 2 * np.pi

    dkx = 2 * np.pi / (Nx * dx)
    dky = 2 * np.pi / (Ny * dy)

    S = 1*(1 / (Nx*Ny)**2) * (abs(fft)**2 / (dkx * dky))

    return S, kx, ky


def radial_average(S, kx, ky, bins=100, rfft=False): #bandwidth=1.0
    """
    Compute a radial average of a spectral energy density by binning over the wavenumber
    vector k and averaging over the bins

    Parameters:
        S (array):          array containing a spectral energy density
        kx (array):         wavenumbers corresponding to S in the x-direction
        ky (array):         wavenumbers corresponding to S in the y-direction

    Returns:
        average_power_spectrum (array):     radially averaged power spectrum
        bin_centers (array):                k value a the center of each bin
    """
    import numpy as np
    
    KX, KY = np.meshgrid(kx, ky, indexing="ij")
    kh = np.sqrt(KX**2 + KY**2).flatten()

    S_flat = S.flatten()

    k_bins = np.linspace(0, np.max(kh), bins + 1)
    bin_centers = 0.5 * (k_bins[:-1] + k_bins[1:])
    # kde = gaussian_kde(kh, bw_method=bandwidth)
    # k_values = np.linspace(np.min(kh), np.max(kh), 1000)
    # kde_values = kde(k_values)

    S_kh = np.zeros(len(bin_centers))
    for i in range(len(bin_centers)):
        in_bin = (kh >= k_bins[i]) & (kh < k_bins[i + 1])
        if np.any(in_bin):
            S_kh[i] = (
                2 * np.pi * np.mean(S_flat[in_bin] * kh[in_bin]) # try take k out of this?
            )  # Include kh factor
    # S_kh = np.zeros_like(k_values)
    # for i, k in enumerate(k_values):
    #     # Find points close to this k value using KDE and calculate the weighted average
    #     weights = kde(kh)  # KDE weight for each data point
    #     weighted_S = np.sum(S_flat * weights) / np.sum(weights)
    #     S_kh[i] = 2 * np.pi * weighted_S * k  # Include kh factor

    return S_kh, bin_centers # k_values

def compute_acf(data,axis=0):
    """
    Compute the 1D autocorrelation function along a direction.

    Parameters:
    - data: 1D numpy array of data values (e.g., u or w).
    - axis: computes along x-axis (0) or z-axis (1)

    Returns:
    - acf: 1D array of ACF values for lags from 0 to Lx.
    """
    lag_max = data.shape[axis]
    acf = np.zeros(lag_max + 1)
    data_centered = data - np.mean(data)
    # Compute the ACF for each lag
    for lag in range(lag_max + 1):
        # np.roll  shift the data and compute the dot product
        shifted_data = np.roll(a=data_centered, shift=-lag, axis=axis)
        if axis==0:
            acf[lag] = np.sum(data_centered[:lag_max - lag,:] * shifted_data[:lag_max - lag,:])
        elif axis==1:
            acf[lag] = np.sum(data_centered[:,:lag_max - lag] * shifted_data[:,:lag_max - lag])
    # Normalize by the zero-lag value
    acf /= acf[0]
    return acf

def compute_length_scale(acf, dx, method="full_integral", threshold=0.05):
    """
    Compute the characteristic length scale from the autocorrelation function.

    Parameters:
    - acf: 1D array of ACF values.
    - dx: Grid spacing in the direction of computation.
    - method: Method to compute the length scale. Options are:
        "first_zero"  -> Use first zero-crossing as the cutoff.
        "threshold"   -> Sum ACF up to a small threshold.
        "full_integral" -> Compute the full integral under the ACF curve.
    - threshold: Threshold value for the "threshold" method (default: 0.05).

    Returns:
    - length_scale: Computed characteristic length scale.
    """
    if method == "first_zero":
        for lag, value in enumerate(acf):
            if value <= 0:
                return lag * dx  # Return distance at first zero-crossing
    
    elif method == "threshold":
        for lag, value in enumerate(acf):
            if abs(value) < threshold:
                return lag * dx  # Return distance at threshold
    
    elif method == "full_integral":
        # Sum all ACF values (positive and negative), weighted by dx
        return np.sum(acf) * dx
    
    else:
        raise ValueError(f"Unknown method: {method}")

##########################################################################################
##########################################################################################

#%% 2D spectra

vars = vars_i[0]
names = names_i[0]
rows,cols = 2,3
for v,var in enumerate(vars):
    fig,axs = plt.subplots(rows,cols,sharex=True,sharey=True,figsize=(10,12))
    for row in range(rows):
        axs[row, 0].annotate(f'{["WE","EW"][row]}', xy=(0, 0.5), xytext=(-axs[row, 0].yaxis.labelpad - 5, 0),
                             xycoords=axs[row, 0].yaxis.label, textcoords='offset points',
                             size='large', ha='right', va='center', rotation=90)
    fig.suptitle(fr"2D {names[v]} spectra at $\bar z = (0.1, 0.5, 0.9)\cdot z_i$"+"\n"+f"Different latitudes")
    for d,ds in enumerate(ds_p_list):

        if "WE" in cases[d]:
            rid = 0
        elif "EW" in cases[d]:
            rid = 1
        if "ref" in cases[d]:
            color = "black" if "WE" in cases[d] else "blue"
        elif "UVCor" in cases[d]:
            color = "red" if "WE" in cases[d] else "green"
        if "20" in cases[d]:
            cid = 0
        elif "45" in cases[d]:
            cid = 1
        elif "70" in cases[d]:
            cid = 2

        dx = ds.x.diff("x")[0].values
        zi = zi_list[d]
        for j,yj in enumerate([i*zi for i in [.1,.5,.9]]):
            S_tot = []
            for time in range(T_I,T_F,500):
                if var == "Umag":
                    data_u = (
                        ds["u"]
                        .sel(y=yj, method="nearest")
                        .sel(time=time, method="nearest")
                        .values
                    )    
                    data_w = (
                        ds["w"]
                        .sel(y=yj, method="nearest")
                        .sel(time=time, method="nearest")
                        .values
                    )
                    data = np.sqrt(data_u**2 + data_w**2)
                else:
                    data = (
                        ds[var]
                        .sel(y=yj, method="nearest")
                        .sel(time=time, method="nearest")
                        .values
                    )
                St, kt,_ = spectral_energy_density_2d(data, dx, dx)
                S,k2d = radial_average(St, kt, kt, bins=len(ds.x))
                S = np.where((k2d >= (2*np.pi/(Lx-dx))) & (k2d <= (np.pi/dx)), 
                                S, np.nan)
                S_tot.append(S)
            axs[rid,cid].loglog(
                k2d, [1,1e2,1e4][j]*np.mean(S_tot, axis=0), 
                color=color  
            )
    axs[0,0].legend(custom_lines[0], ["Ref","UVCor"])
    axs[1,0].legend(custom_lines[1], ["Ref","UVCor"])
    for n,ax in enumerate(axs.flatten()):
        ax.grid(which="both",alpha=0.35)
        if v <= 3:
            ax.plot(k2d[10:-4],k2d[10:-4]**(-5/3),color="k",linewidth=0.7)  
            # ax.plot(k2d[10:-4],k2d[10:-4]**(-3),color="k",linewidth=0.7)  
        else:
            ax.plot(k2d[10:-4],1e-5*k2d[10:-4]**(-5/3),color="k",linewidth=0.7)  
            # ax.plot(k2d[10:-4],1e-3*k2d[10:-4]**(-3),color="k",linewidth=0.7)  
        if n>=3:
            ax.set_xlabel(r"$k_h$ [m-1]")
        if n<3:
            ax.set_title(fr"$\phi={[20,45,70][n]}$°")
        if n%3==0:
            ax.set_ylabel(r"$PSD$ [m3 s-2]")
    plt.tight_layout()
    plt.gcf().savefig(f'{img_dir}/spectra_{var}_diff_ref_UVC.png')

#### try performing on rotated fields -----------


################################################################################################
#%% autocorrelation functions

vars = vars_i[1]
names = names_i[1]
rows,cols = 3,4
for lat in lats:
    new_cases = [case for case in cases if lat in case]
    ds_p_list,zi_list = [],[620,620,620,620]
    for c,case in enumerate(new_cases):
        ds_p_list.append( 
            xr.open_dataset(f"{case}/data/point_data_serial.nc")
            )
        # zi_list.append( 
        #     xr.open_dataset(case+"/z_i.nc").z_i.sel(time=slice(T_I, T_F)).mean(dim="time").values
        #     )
    for v,var in enumerate(vars):
        fig,axs = plt.subplots(rows,cols,figsize=(20,12),sharex=True,sharey=True)
        for r,ds in enumerate(ds_p_list):
            yi = zi_list[r]
            for l,yy in enumerate([.9*yi, .5*yi, .1*yi,]):
                if "WE" in new_cases[r]:
                    ncols = [0,2]
                elif "EW" in new_cases[r]:
                    ncols = [1,3]
                for dir,c in enumerate(ncols):
                    acf_v = []
                    for time in range(T_I,T_F,500):
                        in_data = (
                            ds[var]
                            .sel(time=time,method="nearest")
                            .sel(y=yy,method="nearest")
                        )
                        acf_v.append(compute_acf(in_data,dir))
                    acf,dx = np.mean(acf_v,axis=0), ds.x.diff("x")[0].values
                    if c%2==0:
                        axs[l,c].plot(range(len(in_data)+1)*dx,acf,label=var,
                                color = "black" if "ref" in new_cases[r] else "red")
                        axs[l,c].text(x=3700,y=.6 if "ref" in new_cases[r] else 0.4,
                                s=fr"$L_c = {int(compute_length_scale(acf, dx, method='full_integral', threshold=0.05))}$ m",
                                color="black" if "ref" in new_cases[r] else "red")
                    else:
                        axs[l,c].plot(range(len(in_data)+1)*dx,acf,label=var,
                                color = "blue" if "ref" in new_cases[r] else "green")
                        axs[l,c].text(x=3700,y=.6 if "ref" in new_cases[r] else 0.4,
                                s=fr"$L_c = {int(compute_length_scale(acf, dx, method='full_integral', threshold=0.05))}$ m",
                                color="blue" if "ref" in new_cases[r] else "green")
                    if l!=0:
                        axs[l,c].set_title(fr"${[0.9,0.5,0.1][l]}\cdot z_i$")
                    else:
                        axs[l,c].set_title((["WE","EW"]*2)[c]+"\n"+fr"${[0.9,0.5,0.1][l]}\cdot z_i$")
        for i in range(3):
            axs[i,0].set_ylabel(r"$R(x_i)$")
        axs[0,0].legend(custom_lines[0], ["Ref","UVCor"])
        axs[0,1].legend(custom_lines[1], ["Ref","UVCor"])
        axs = axs.flatten()
        for i,ax in enumerate(axs[-4:]):
            ax.set_xlabel(r"$x$") if i%2==0 else ax.set_xlabel(r"$y$")   
        for ax in axs:
            ax.grid(True)   
            ax.plot(range(len(in_data)+1)*dx,1*np.exp(-0.003*(range(len(in_data)+1)*dx)),
                          color="darkslategrey",linestyle="dashed",linewidth=0.75)
            ax.axhline(y=0,color="darkslategrey",linestyle="dashed",linewidth=0.9)
            ax.axvline(x=0,color="darkslategrey",linestyle="dashed",linewidth=0.9)
       
        # Add titles above the first two columns and the other two columns
        fig.text(0.25, 0.95, '$x$-direction', ha='center', fontsize=14)
        fig.text(0.75, 0.95, '$y$-direction', ha='center', fontsize=14)
        
        plt.tight_layout(rect=[0, 0, 1, 0.95])
        plt.suptitle(fr"ACFs for {names[v]}"+"\n"+fr"$\phi = {lat}$°")
        plt.gcf().savefig(f'{img_dir}/acf_{var}_{lat}.png')




#%%

# """ original ACF script (single figure): """

# for r,ds in enumerate(ds_p_list):
#     fig,axs = plt.subplots(3,2,figsize=(10,12),sharex=True,sharey=True)  
#     yi = zi_list[r]
#     for l,yy in enumerate([.9*yi, .5*yi, .1*yi,]):
#         for c,dir in enumerate([0,1]):
#             for v,var in enumerate(["u","w"]):
#                 acf_v=[]
#                 for time in range(T_I,T_F,500):
#                     in_data = (
#                         ds[var]
#                         .sel(time=time,method="nearest")
#                         .sel(y=yy,method="nearest")
#                     )
#                     acf_v.append(compute_acf(in_data,dir))

#                 acf,dx = np.mean(acf_v,axis=0), ds.x.diff("x")[0].values
#                 axs[l,c].plot(range(len(in_data)+1)*dx, 
#                             acf,
#                             label=var, color = ["tab:blue","tab:orange"][v])
#                 axs[l,c].text(x=3700,y=[.6,0.4][v],
#                             s=fr"$L_c = {int(compute_length_scale(acf, dx, method='full_integral', threshold=0.05))}$ m",
#                             color=["tab:blue","tab:orange"][v])
#                 axs[l,c].plot(range(len(in_data)+1)*dx,1*np.exp(-0.003*(range(len(in_data)+1)*dx)),color="darkslategrey",linestyle="dashed",linewidth=0.75)
#             if l != 0:
#                 axs[l,c].set_title(fr"${[0.9,0.5,0.1][l]}\cdot z_i$")
#             else:
#                 axs[l,c].set_title(["Streamwise direction","Spanwise direction"][c]+"\n"+fr"${[0.9,0.5,0.1][l]}\cdot z_i$")
#             axs[l,c].axhline(y=0,color="darkslategrey",linestyle="dashed",linewidth=0.9)
#             axs[l,c].axvline(y=0,color="darkslategrey",linestyle="dashed",linewidth=0.9)
#             axs[l,c].grid(True)
#     axs[-1,-2].set_xlabel(r"$x$")
#     axs[-1,-1].set_xlabel(r"$y$")
#     axs[0,0].legend(ncols=2)
#     for i in range(3):
#         axs[i,0].set_ylabel(r"$R(x_i)$")
#     plt.suptitle(fr"ACFs for {names[r]}")
#     plt.tight_layout()
#     # plt.gcf().savefig(f'{img_dir}/acf_{r}.png')





# ################################################################################################
#%%  

# """ original spectra script (single figure): """

# for d,ds in enumerate(ds_p_list):
#     fig,axs = plt.subplots(1,1,figsize=(5,8),sharey=True)
#     # axs = axs.flatten()
#     ax = axs#[d]
#     dx = ds.x.diff("x")[0].values
#     zi = zi_list[d]
#     for j,yj in enumerate( [i*zi for i in [.1,.5,.9]] ):
#         for v,var in enumerate(vars):
#             S_tot = []
#             for time in range(T_I,T_F,500):
#                 if var != "u":
#                     data = (
#                         ds[var]
#                         .sel(y=yj, method="nearest")
#                         .sel(time=time, method="nearest")
#                         .values
#                     )
#                 else:
#                     data_u = (
#                         ds[var]
#                         .sel(y=yj, method="nearest")
#                         .sel(time=time, method="nearest")
#                         .values
#                     ) 
#                     data_w = (
#                         ds["w"]
#                         .sel(y=yj, method="nearest")
#                         .sel(time=time, method="nearest")
#                         .values
#                     )
#                     data = np.sqrt(data_u**2 + data_w**2)
#                 St, kt,_ = spectral_energy_density_2d(data, dx, dx)
#                 S,k2d = radial_average(St, kt, kt, bins=len(ds.x))
#                 S = np.where((k2d >= (2*np.pi/(Lx-dx))) & (k2d <= (np.pi/dx)), S, np.nan)
#                 S_tot.append(S)
#                 # k2d = np.array([k*np.sqrt(2) for k in k2d])
#             label = ["$\sqrt{u^2 + v^2}$","$w$"][v]
#             ax.loglog(
#                 k2d, [1,1e2,1e5][j]*np.mean(S_tot, axis=0)*k2d, color=["tab:green","tab:orange"][v],label=fr"{label}" 
#             ) if j==0 else ax.loglog(k2d, [1,1e2,1e5][j]*np.mean(S_tot, axis=0)*k2d, color=["tab:green","tab:orange"][v])
#     ax.grid(which="both",alpha=0.35)
#     ax.axvline(x=(2*np.pi/zi),linestyle="--",color="darkslategrey",label=r"$z_i$",alpha=0.7)
#     ax.plot(k2d[7:-4],5e-3*k2d[7:-4]**(-5/3),color="k",linewidth=0.7)  
#     ax.axvline(x=(np.pi/dx),linestyle="dotted",color="darkslategrey",alpha=0.7,label="Domain size")  #### only resolves up to pi/dx (Nyquist) 
#     ax.axvline(x=(2*np.pi/Lx),linestyle="dotted",color="darkslategrey",alpha=0.7)  #### only resolves up to pi/dx (Nyquist) 
#     ax.set_xlabel(r"$k_h$ [m-1]")
#     ax.set_title(names[d])
#     if d == 0:
#         ax.set_ylabel(r"$k \cdot PSD$ [m4 s-2]")
#         ax.legend(ncols=2)
#     ax.set_xlim(left=8e-4)
#     plt.suptitle(fr"2D velocity spectra at $\bar z = (0.1, 0.5, 0.9)\cdot z_i$"+"\n"+f"{names[d]}")
#     plt.tight_layout()
#     plt.gcf().savefig(f'{img_dir}/spectra_{d}.png')

