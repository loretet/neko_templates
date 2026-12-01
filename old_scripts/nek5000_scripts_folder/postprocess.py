# -*- coding: utf-8 -*-i
"""
Created on 2024-01-17
Author: Lorenzo Donati 

Postprocessing script version 2.0 (March 2024):
    - removed vertical spectra and latex report
    - fixed horizontal spectra normalisation over knorm
    - normalised relevant variables
    - added passive_scals flag
    - minor fixes and code cleansing

To do:
    - add units
    - add PDF computation
    - add large-eddy Re computation
    - create script to plot/compare slices
"""

#%%
import pymech,scipy,os,math
abspath = os.path.abspath(__file__)
dname = os.path.dirname(abspath)
os.chdir(dname)
if os.path.basename(os.path.normpath(os.getcwd()))=='scripts':
	os.chdir('..')
cwd = os.getcwd()
import numpy as np
import xarray as xr
import matplotlib.pyplot as plt
from mpl_toolkits.axes_grid1 import make_axes_locatable
plt.rcParams['figure.dpi'] = 600
plt.rcParams.update({'figure.max_open_warning':0})
# plt.rcParams['text.usetex'] = True
# plt.rcParams['font.family'] = 'serif' 
# plt.rcParams['font.serif'] = 'Computer Modern Roman'
plt.rcParams['image.cmap'] = 'magma' 
plt.rcParams['axes.prop_cycle'] = plt.cycler(color=["blue","red","green","m",'darkblue','blue','darkred','red',
                                                    'darkgreen','darkslategray','indigo','darkslateblue','darkgrey'])  

#### toggle post processing steps

passive_scals     =  1

diagnose          =  0
oned_analysis     =  1
scalar_comp       =  0
comparison        =  0
spectrum          =  1
time_evolution    =  0
slice_plot        =  1

#####################################
#######  U S E R   I N P U T  #######
#####################################

vars2study = ['u','v','w','t',
			  'uu','vv','ww','tt',
              'uv','uw','vw',     
              'tu',     
              'tv',
              'tw',
              'uuu','vvv','www',#'ttt',  
              'uuuu','vvvv','wwww',#'tttt',
              'dtdy'
             ]             

if passive_scals:
    vars2study = ['u','v','w','t','c','s',
			  'uu','vv','ww','tt','cc','ss',
              'uv','uw','vw',     ## IMPORTANT: do not change the order of t, s and c statistics in vars2study. Every t statistics
              'tu','cu','su',     ##            should be followed by the corresponding c and s statistic
              'tv','cv','sv',
              'tw','cw','sw',
              'uuu','vvv','www','ttt','ccc','sss',  
              'uuuu','vvvv','wwww','tttt','cccc','ssss',
              'dtdy','dcdy','dsdy'
             ]
    
case_name = next((file.split('0.')[0] 
                  for file in os.listdir("output/") #######################
                  if file.endswith('0.f00001') and file.startswith('n_')),None)        

# comparison case name for "comparison" routine
comp_case = ''
# endTime from .par file
final_time = 16000.0 
# number of case_name+0.f0* files
final_f = max( int(file[-3:]) 
               for file in os.listdir("output/")         
               if file.startswith(case_name+"0.f0") and "nek5000" not in file)
# final number appearing in the sts files
sts_time = max( int(file[-3:]) 
               for file in os.listdir("output/")         
               if file.startswith("sts"+case_name) )
# number of snapshots to inlude in time_average function
Nt = 8 #10T
# domain size
Z,Y,X= 5000,2000,5000
# rhoCp for Temperature, from .par
rhoCp = 1.0
# initial top-down scalar concentration
C = 1.0
# initial bottomp-up scalar concentration
S = 1.0
# geostrophic wind speed
Ug = 10
# tempertaure at the ground at time 0
theta_0 = 300
# number of x,y,z elements     
nz,ny,nx = xr.open_dataset("output/"+case_name+"0.f00001").temperature.values.shape
# grid spacing
dz,dy,dx = Z/nz,Y/ny,X/nx
# heat flux in BC [W/m2]
q = 0.05 
# roughness length
y0 = 0.1
# initial inversion height (of the noScal simulation) -- it is arguable whether to use this value or the scal simulation value
y0_inv = 500
# only consider data below:
y_cut = 2*y0_inv
# compute final yi (scal)
yi_data = xr.open_dataset("output/sts"+case_name+"0.f000"+str(sts_time))
yi_data = yi_data.where(yi_data['y'] <= y_cut, drop=True)
tt = yi_data.s56 - yi_data.s55**2
tt = tt.mean(dim=['x'])
max_tt = max(tt[0].values)
_,max_idx = np.where(tt == max_tt)
yi_final = yi_data.y.values[max_idx][0]
yi_S_f = yi_final/y0_inv
# compute initial inversion height (from noScal simulations)
sts_time = max( int(file[-3:]) 
               for file in os.listdir("../03_mixed_noScalars_n"+case_name[-2:]+"/output/")         
               if file.startswith("sts"+case_name) )
yi_data = xr.open_dataset("../03_mixed_noScalars_n"+case_name[-2:]+"/output/sts"+case_name+"0.f000"+str(sts_time)) if len(str(sts_time))<3 else  xr.open_dataset("../03_mixed_noScalars_n"+case_name[-2:]+"/output0/sts"+case_name+"0.f00"+str(sts_time))
yi_data = yi_data.where(yi_data['y'] <= y_cut, drop=True)
tt = yi_data.s56 - yi_data.s55**2
tt = tt.mean(dim=['x'])
max_tt = max(tt[0].values)
_,max_idx = np.where(tt == max_tt)
yi_final_noS = yi_data.y.values[max_idx][0]
yi_noS_f = yi_final_noS/y0_inv


##########################################################################################################################################

def nearest_idx(vector,values):
    out = []
    for val in values:
        dif_v = []
        [dif_v.append(abs(vector[i]-val)) for i in range(len(vector))]
        out.append(vector.index(vector[ dif_v.index(min(dif_v)) ]))
    return out

def find_zi_idx(name):
    stat = xr.open_dataset(os.getcwd() + "/data/" + name + ".nc")
    stat = stat.where(stat['y']<=y_cut, drop=True)
    tt = list(stat.tt.values)
    return tt.index(max(tt))
# average yi
y_i = xr.open_dataset("data/"+case_name+".nc").y.values[find_zi_idx(case_name)]

def numeric_sort(file_name):
    file_name = "sts"+file_name
    return int(file_name.split('.')[1][1:]) 

def analyse_points(data,data_idx,n_p):
    h_mor_data = []  
    for i in range(0,n_p):
        h_son_data = []  
        h_idx = np.arange(i,len(data),n_p) 
        for idx in h_idx:
            h_son_data.append(data[idx,data_idx])
        h_mor_data.append(h_son_data - np.mean(h_son_data)) 
    return h_mor_data

def compute_diagnostics(diagnostics):
    N = 500
    sum_u,sum_dt,sum_CFL = 0,0,0
    file = np.loadtxt(diagnostics,delimiter=',')
    for i in range(1,N+1):
        sum_u += file[-i, 1]
        sum_dt += file[-i, 2]
        sum_CFL += file[-i, 3]
    return sum_u/N,sum_dt/N,sum_CFL/N

def movingaverage(interval, window_size):
    window= np.ones(int(window_size))/float(window_size)
    return np.convolve(interval, window, 'same')

def compute_spectrum(ds,name_var,y_idx,n_smooth,is_data):
    u = getattr(ds,name_var).values if is_data != 1 else ds
    nz,_,nx = u.shape
    nt= nz*nx
    n,L = max(nz,nx),max(Z,Y,X) 
    uh = np.fft.fft2(u[:,y_idx,:] - np.mean(u[:,y_idx,:]))/nt
    eh = np.zeros((nz,nx))
    eh = 0.5*(uh*np.conj(uh)).real
    knorm = 2.0*np.pi/L
    kzmax,kxmax = nz/2,nx/2
    kvec = knorm*np.arange(0,n)
    e_spectrum = np.zeros(len(kvec))
    for kx in range(nx):
        rkx = kx
        if (kx > kxmax):
            rkx = rkx-(nx)
        for kz in range(nz):        
            rkz = kz
            if (kz>kzmax):
                rkz = rkz-(nz)
            rk = np.sqrt(rkx**2+rkz**2)
            k = int(np.round(rk))
            e_spectrum[k] = e_spectrum[k] + eh[kx,kz]
    e_spectrum = e_spectrum/(knorm)
    if n_smooth != 0:
        e_spec_smooth = movingaverage(e_spectrum, n_smooth)
        e_spec_smooth[0:n_smooth-1] = e_spectrum[0:n_smooth-1] 
        e_spectrum = e_spec_smooth
    knyquist = knorm*min(nx,nz)/2 
    return e_spectrum,kvec,knyquist

def time_avg(Nt,case_name,final_f,nz,ny,nx,var):
    spst = int(final_f)
    sum_data = np.zeros((nz,int(ny/2+1),nx))
    for i in range(Nt):
        for file in os.listdir("output/"):
                if file.startswith(case_name) and file.endswith(str(spst-i)):
                    temp_ds = xr.open_dataset("output/"+file)
                    temp_ds = temp_ds.where(temp_ds['y'] <= y_cut, drop=True)
                    temp_data = getattr(temp_ds,var).values
                    sum_data += temp_data
    return sum_data/Nt

##########################################################################################################################################

#%% Compute relevant quantities 

if diagnose:
    print("Computing relevant quantities...")
    u_star,delta_t,CFL = compute_diagnostics("diagnostics.dat")  
    Delta_f = ((dx*dy*dz) / (8**3))**(1/3)  # approx. value when N=7 
    Q = q/rhoCp   # from O.Themel et al., 2021, Atm. Res. Units K*m/s (while q is W/m2)
    g = 9.81
    kappa = 0.41
    if y_i < 500:
        print("WARNING: y_i < 500!")
    v_star = (g/theta_0 * Q * y_i)**(1/3)
    L_obukhov = - (u_star**3 * theta_0) / (kappa * g * Q) 
    eddy_turnover_t = y_i / v_star
    stab_par = y_i/L_obukhov
    y_d = y0_inv/(Delta_f)  
    us_vs = u_star/v_star
    yi_y0 = yi_final/y0

    param_dict = {
        "n": case_name[-2:],
        "Final inversion height zi" : y_i,
        "Convective velocity w*": v_star,
        "Friction velocity u*": u_star,
        "Eddy turnover time t_e": eddy_turnover_t,
        "Obukhov length L": L_obukhov,
        "Stability parameter zi/L": stab_par,
        "Mesh resolution ratio zi/delta": y_d,
        "Characteristic velocities ratio u*/w*": us_vs,
        "Inversion-roughness length ratio zi/z0": yi_y0,
        "Final and initial inversion height ratio yi/yi0" : yi_final/y0_inv,
        "Average CFL number": CFL,
        "Average Δt": delta_t
    }

    for key, value in param_dict.items():
        print(f"{key}    =    {value}")

    with open("sim_par.txt", "w+") as file:
        for key, value in param_dict.items():
            file.write(f"{key}  =  {value}   ,   \n")
    file.close()
    
    # diagnostics plotting
    fig, axs = plt.subplots(3, 1, sharex=True, figsize=(8, 10))
    axs[0].set_ylabel('Friction velocity',   color='blue')
    axs[1].set_ylabel('Adaptive time step',  color='red')
    axs[2].set_ylabel('CFL number',          color='orange')
    axs[2].set_xlabel('Timestep')
    data = np.loadtxt("diagnostics.dat", delimiter=',')
    timestep = data[:, 0]
    u_tau = data[:, 1]
    dt = data[:, 2]
    CFL = data[:, 3]
    # update plots
    axs[0].clear()
    axs[1].clear()
    axs[2].clear()
    axs[0].plot(timestep,  u_tau, color='blue')
    axs[0].set_title(r"Friction velocity")
    axs[0].set_ylabel(r'$u^*$ [m/s]')
    axs[1].plot(timestep,  dt,    color='red')
    axs[1].set_title(r"Adaptive time step")
    axs[1].set_ylabel(r'$dt$ [s]')
    axs[2].plot(timestep,  CFL,   color='orange')
    axs[2].set_title(r"CFL number")
    axs[2].set_ylabel(r'CFL')
    axs[2].set_xlabel(r'Timestep $t$ [s]')
    plt.gcf().savefig(os.path.join("postprocess", "diagnostics.png"))


##########################################################################################################################################

#%% 1D data analysis (averaged in time and plotted over y)

## modify to include window averaging (or run shorter sims on Nek)

if oned_analysis:       
    print('Time-averaged data analysis...')
    # visualise statistics generated with scripts/time_average.py in output/ - they are generated from 6 eddy turnover time onwards
    ds_y = xr.open_dataset('data/'+case_name+'.nc')
    ds_y = ds_y.where(ds_y['y'] <= y_cut, drop=True)
    Q,g = q/rhoCp,9.81
    y_i = xr.open_dataset("data/"+case_name+".nc")
    y_i = y_i.where(y_i['y'] <= y_cut, drop=True)
    y_i = y_i.y.values[find_zi_idx(case_name)]
    v_star = (g/theta_0 * Q * y_i)**(1/3)
    over_y_folder = 'postprocess/variables_over_y/'
    os.makedirs(over_y_folder, exist_ok=True)
    for var in vars2study: 
        if var == "u":
            plt.figure(num=999,figsize=(7,8))
            plt.plot(ds_y[var]/Ug, ds_y["y"]/y0_inv,label=fr"$\langle U \rangle /U_g$")
        elif var == "w":
            plt.figure(num=999,figsize=(7,8))
            plt.plot(ds_y[var]/Ug, ds_y["y"]/y0_inv,label=fr"$\langle W \rangle / U_g$")
            plt.title(fr"Time- and horizontally averaged $U$ and $W$ variation over $y$-axis, $n = {case_name[-2:]}^3$")
            plt.xlabel(fr"$\langle U \rangle / U_g$, $\langle W \rangle /U_g$")
            plt.ylabel(r"$y/{y_i^0}$")
            plt.axhspan(yi_noS_f, yi_S_f, color='blue',alpha = 0.25)
            plt.axhline(y=y_i, color='k',linestyle='-.',alpha=0.8)
            plt.ylim(top = 2.0,bottom=0)
            plt.legend()
            plt.axvline(x=0, color='k',linestyle='dotted',alpha=0.8)
            plt.grid(True)
            plt.gcf().savefig(os.path.join(over_y_folder, f'u_{var}_over_y.png'))
        elif var == "t":
            y_t = np.linspace(0, Y, ny)  
            temp = np.where(y_t <= 500, 300,
                 np.where(y_t <= 550, (300 + (y_t - 500)* 0.08),
                          (303.96 + (y_t - 550) * 0.003))) 
            plt.figure(figsize=(7,8))
            plt.plot(ds_y[var]/theta_0, ds_y["y"]/y0_inv,label=fr"$\langle T \rangle / T_0$")
            # plt.plot(temp/theta_0, [y/y0_inv for y in y_t], 'k--', label=fr'$T$ initial condition',alpha=0.7)
            plt.title(fr"Time- and horizontally averaged $T$ variation over $y$-axis, $n = {case_name[-2:]}^3$")
            plt.xlabel(fr"$\langle T \rangle / T_0$")
            plt.axhspan(yi_noS_f, yi_S_f, color='blue',alpha = 0.25)
            plt.axhline(y=y_i, color='k',linestyle='-.',alpha=0.8)
            plt.ylabel(r"$y/{y_i^0}$")
            plt.ylim(top = 2.0,bottom=0)
            plt.xlim(right=1.020)
            plt.grid(True)
            # plt.legend()
            plt.gcf().savefig(os.path.join(over_y_folder, f'{var}_over_y.png'))
        elif var == "c":
            y_t = np.linspace(0, Y, ny)  
            c_t = np.where((y_t >= 475) & (y_t <= 525), 1.0,
                np.where((y_t < 475) & (y_t >= 470), 1.0 - (475 - y_t) * 0.2,
                         np.where((y_t > 525) & (y_t <= 530), 1.0 - (y_t - 525) * 0.2, 0.0)))
            plt.figure(figsize=(7,8))
            plt.plot(ds_y[var]/C, ds_y["y"]/y0_inv,label=fr"$\langle C \rangle / C_0$")
            # plt.plot(c_t/C, [y/y0_inv for y in y_t], 'k--', label=f'$C$ initial condition',alpha=0.7)
            plt.axhspan(475 / y0_inv, 525 / y0_inv, color='grey',alpha = 0.4)
            plt.ylim(top = 2.0,bottom=0)
            plt.title(fr"Time- and horizontally averaged $C$ variation over $y$-axis, $n = {case_name[-2:]}^3$")
            plt.xlabel(fr"$\langle C \rangle / C_0$")
            plt.ylabel(r"$y/{y_i^0}$")
            plt.axvline(x=0, color='k', linestyle='dotted', alpha=0.8)
            plt.axhspan(yi_noS_f, yi_S_f, color='blue',alpha = 0.25)
            plt.axhline(y=y_i, color='k',linestyle='-.',alpha=0.8)
            plt.grid(True)
            plt.gcf().savefig(os.path.join(over_y_folder, f'{var}_over_y.png'))
        elif var == "s":
            y_t = np.linspace(0, Y, ny)  
            s_t = np.where(y_t <= 50, 1.0,
                np.where((y_t > 50) & (y_t <= 55), 1.0 - (y_t - 50) * 0.2, 0.0))
            plt.figure(figsize=(7,8))
            plt.plot(ds_y[var]/S, ds_y["y"]/y0_inv,label=fr"$\langle S \rangle / C_0$")
            # plt.plot(s_t/S, [y/y0_inv for y in y_t], 'k--', label=f'$S$ initial condition',alpha=0.7)
            plt.axhspan(0, 50 / y0_inv, color='grey',alpha = 0.4)
            plt.title(fr"Time- and horizontally averaged $S$ variation over $y$-axis, $n = {case_name[-2:]}^3$")
            plt.xlabel(fr"$\langle S \rangle / S_0$")
            plt.axhspan(yi_noS_f, yi_S_f, color='blue',alpha = 0.25)
            plt.axhline(y=y_i, color='k',linestyle='-.',alpha=0.8)
            plt.ylabel(r"$y/{y_i^0}$")
            plt.ylim(top = 2.0,bottom=0)
            plt.axvline(x=0, color='k', linestyle='dotted',  alpha=0.8)
            plt.grid(True)
            plt.gcf().savefig(os.path.join(over_y_folder, f'{var}_over_y.png'))
        elif var == "tt":
            plt.figure(figsize=(7,8))
            plt.plot(ds_y[var]/theta_0**2, ds_y["y"]/y0_inv,label=fr"$\langle {var} \rangle / Q_0$")
            plt.title(fr"Time- and horizontally averaged ${var}$ variation over $y$-axis, $n = {case_name[-2:]}^3$")
            plt.xlabel(fr"$\langle {var} \rangle / T_0^2$")
            plt.ylabel(r"$y/{y_i^0}$")
            plt.axhspan(yi_noS_f, yi_S_f, color='blue',alpha = 0.25)
            plt.axhline(y=y_i, color='k',linestyle='-.',alpha=0.8)
            plt.ylim(top = 2.0,bottom=0)
            plt.axvline(x=0, color='k', linestyle='dotted',  alpha=0.8)
            plt.grid(True)
            plt.gcf().savefig(os.path.join(over_y_folder, f'{var}_over_y.png'))
        elif var in ("tu","tv","tw"):
            plt.figure(figsize=(7,8))
            if var == "tu":
                plt.plot((ds_y[var]-ds_y["xitotdtdx"])/(theta_0*Ug), ds_y["y"]/y0_inv,label=fr"$\langle {var} \rangle / T_0 U_G$",color="blue")
                plt.plot(-ds_y["xitotdtdx"]/(theta_0*Ug), ds_y["y"]/y0_inv,label=fr"SGS component",linestyle="--",color="blue")
            elif var == "tv":
                plt.plot((ds_y[var]-ds_y["xitotdtdy"])/(theta_0*v_star), ds_y["y"]/y0_inv,label=fr"$\langle {var} \rangle / T_0 U_G$",color="blue")
                plt.plot(-ds_y["xitotdtdy"]/(theta_0*Ug), ds_y["y"]/y0_inv,label=fr"SGS component",linestyle="--",color="blue")
                plt.legend(prop={'size': 8})
            elif var == "tw":
                plt.plot((ds_y[var]-ds_y["xitotdtdz"])/(theta_0*Ug), ds_y["y"]/y0_inv,label=fr"$\langle {var} \rangle / T_0 U_G$",color="blue")
                plt.plot(-ds_y["xitotdtdz"]/(theta_0*Ug), ds_y["y"]/y0_inv,label=fr"SGS component",linestyle="--",color="blue")
            plt.title(fr"Time- and horizontally averaged ${var}$ variation over $y$-axis, $n = {case_name[-2:]}^3$")
            # plt.legend(prop={'size': 8})
            plt.xlabel(fr"$\langle {var} \rangle / T_0 U_G$") if "v" not in var else plt.xlabel(fr"$\langle {var} \rangle / T_0 v_*$")
            plt.axhspan(yi_noS_f, yi_S_f, color='blue',alpha = 0.25)
            plt.axhline(y=y_i, color='k',linestyle='-.',alpha=0.8)
            plt.ylabel(r"$y/{y_i^0}$")
            plt.ylim(top = 2.0,bottom=0)
            plt.axvline(x=0, color='k', linestyle='dotted',  alpha=0.8)
            plt.grid(True)
            plt.gcf().savefig(os.path.join(over_y_folder, f'{var}_over_y.png'))
        elif var == "cc":
            plt.figure(figsize=(7,8))
            plt.plot(ds_y[var]/(C**2), ds_y["y"]/y0_inv,label=fr"$\langle {var} \rangle / C_0$")
            plt.axhspan(475 / y0_inv, 525 / y0_inv, color='grey',alpha = 0.4)
            plt.title(fr"Time- and horizontally averaged ${var}$ variation over $y$-axis, $n = {case_name[-2:]}^3$")
            plt.xlabel(fr"$\langle {var} \rangle / C_0^2$")
            plt.ylabel(r"$y/{y_i^0}$")
            plt.axhspan(yi_noS_f, yi_S_f, color='blue',alpha = 0.25)
            plt.axhline(y=y_i, color='k',linestyle='-.',alpha=0.8)
            plt.ylim(top = 2.0,bottom=0)
            plt.axvline(x=0, color='k', linestyle='dotted',  alpha=0.8)
            plt.grid(True)
            plt.gcf().savefig(os.path.join(over_y_folder, f'{var}_over_y.png'))
        elif var in ("cu","cv","cw"):
            plt.figure(figsize=(7,8))
            if var == "cu":
                plt.plot((ds_y[var]-ds_y["xitotdcdx"])/(C*Ug), ds_y["y"]/y0_inv,label=fr"$\langle {var} \rangle / C_0 U_G$",color="blue")
                plt.plot(-ds_y["xitotdcdx"]/(C*Ug), ds_y["y"]/y0_inv,label=fr"SGS component",linestyle="--",color="blue")
            elif var == "cv":
                plt.plot((ds_y[var]-ds_y["xitotdcdy"])/(C*v_star), ds_y["y"]/y0_inv,label=fr"$\langle {var} \rangle / C_0 U_G$",color="blue")
                plt.plot(-ds_y["xitotdcdy"]/(C*Ug), ds_y["y"]/y0_inv,label=fr"SGS component",linestyle="--",color="blue")
                plt.legend(prop={'size': 8})
            elif var == "cw":
                plt.plot((ds_y[var]-ds_y["xitotdcdz"])/(C*Ug), ds_y["y"]/y0_inv,label=fr"$\langle {var} \rangle / C_0 U_G$",color="blue")
                plt.plot(-ds_y["xitotdcdz"]/(C*Ug), ds_y["y"]/y0_inv,label=fr"SGS component",linestyle="--",color="blue")
            # plt.legend(prop={'size': 8})
            plt.axhspan(475 / y0_inv, 525 / y0_inv, color='grey',alpha = 0.4)
            plt.title(fr"Time- and horizontally averaged ${var}$ variation over $y$-axis, $n = {case_name[-2:]}^3$")
            plt.xlabel(fr"$\langle {var} \rangle / C_0 U_G$") if "v" not in var else plt.xlabel(fr"$\langle {var} \rangle / C_0 v_*$")
            plt.axhspan(yi_noS_f, yi_S_f, color='blue',alpha = 0.25)
            plt.axhline(y=y_i, color='k',linestyle='-.',alpha=0.8)
            plt.ylabel(r"$y/{y_i^0}$")
            plt.ylim(top = 2.0,bottom=0)
            plt.axvline(x=0, color='k', linestyle='dotted',  alpha=0.8)
            plt.grid(True)
            plt.gcf().savefig(os.path.join(over_y_folder, f'{var}_over_y.png'))
        elif var == "ss":
            plt.figure(figsize=(7,8))
            plt.plot(ds_y[var]/S**2, ds_y["y"]/y0_inv,label=fr"$\langle {var} \rangle / S_0$")
            plt.axhspan(0, 50 / y0_inv, color='grey',alpha = 0.4)
            plt.title(fr"Time- and horizontally averaged ${var}$ variation over $y$-axis, $n = {case_name[-2:]}^3$")
            plt.xlabel(fr"$\langle {var} \rangle / S_0^2$")
            plt.axhspan(yi_noS_f, yi_S_f, color='blue',alpha = 0.25)
            plt.axhline(y=y_i, color='k',linestyle='-.',alpha=0.8)
            plt.ylabel(r"$y/{y_i^0}$")
            plt.ylim(top = 2.0,bottom=0)
            plt.axvline(x=0, color='k', linestyle='dotted',  alpha=0.8)
            plt.grid(True)
            plt.gcf().savefig(os.path.join(over_y_folder, f'{var}_over_y.png'))
        elif var in ("su","sv","sw"):
            plt.figure(figsize=(7,8))
            if var == "su":
                plt.plot((ds_y[var]-ds_y["xitotdsdx"])/(S*Ug), ds_y["y"]/y0_inv,label=fr"$\langle {var} \rangle / S_0 U_G$",color="blue")
                plt.plot(-ds_y["xitotdsdx"]/(S*Ug), ds_y["y"]/y0_inv,label=fr"SGS component",linestyle="--",color="blue")
            elif var == "sv":
                plt.plot((ds_y[var]-ds_y["xitotdsdy"])/(S*v_star), ds_y["y"]/y0_inv,label=fr"$\langle {var} \rangle / S_0 U_G$",color="blue")
                plt.plot(-ds_y["xitotdsdy"]/(S*Ug), ds_y["y"]/y0_inv,label=fr"SGS component",linestyle="--",color="blue")
                plt.legend(prop={'size': 8})
            elif var == "sw":
                plt.plot((ds_y[var]-ds_y["xitotdsdz"])/(S*Ug), ds_y["y"]/y0_inv,label=fr"$\langle {var} \rangle / S_0 U_G$",color="blue")
                plt.plot(-ds_y["xitotdsdz"]/(S*Ug), ds_y["y"]/y0_inv,label=fr"SGS component",linestyle="--",color="blue")
            # plt.legend(prop={'size': 8})
            plt.axhspan(0, 50 / y0_inv, color='grey',alpha = 0.4)
            plt.title(fr"Time- and horizontally averaged ${var}$ variation over $y$-axis, $n = {case_name[-2:]}^3$")
            plt.xlabel(fr"$\langle {var} \rangle / S_0 U_G$") if "v" not in var else plt.xlabel(fr"$\langle {var} \rangle / S_0 v_*$")
            plt.axhspan(yi_noS_f, yi_S_f, color='blue',alpha = 0.25)
            plt.axhline(y=y_i, color='k',linestyle='-.',alpha=0.8)
            plt.ylabel(r"$y/{y_i^0}$")
            plt.ylim(top = 2.0,bottom=0)
            plt.axvline(x=0, color='k', linestyle='dotted',  alpha=0.8)
            plt.grid(True)
            plt.gcf().savefig(os.path.join(over_y_folder, f'{var}_over_y.png'))
        elif var == "ccc":
            plt.figure(figsize=(7,8))
            plt.plot(ds_y[var]/(ds_y["cc"]**(3/2)), ds_y["y"]/y0_inv, label=fr"$\langle {var} \rangle$")
            plt.axhspan(475 / y0_inv, 525 / y0_inv, color='grey',alpha = 0.4)
            plt.title(fr"Time- and horizontally averaged $Sk(C)$ variation over $y$-axis, $n = {case_name[-2:]}^3$")
            plt.xlabel(fr"$\langle {var} \rangle / \langle cc \rangle ^{{3/2}}$")
            plt.axhspan(yi_noS_f, yi_S_f, color='blue',alpha = 0.25)
            plt.axhline(y=y_i, color='k',linestyle='-.',alpha=0.8)
            plt.ylabel(r"$y/{y_i^0}$")
            plt.ylim(top = 2.0,bottom=0)
            plt.axvline(x=0, color='k', linestyle='dotted',  alpha=0.8)
            plt.grid(True)
            plt.gcf().savefig(os.path.join(over_y_folder, f'{var}_over_y.png'))
        elif var == "sss":
            plt.figure(figsize=(7,8))
            plt.plot(ds_y[var]/(ds_y["ss"]**(3/2)), ds_y["y"]/y0_inv, label=fr"$\langle {var} \rangle$")
            plt.axhspan(0, 50 / y0_inv, color='grey',alpha = 0.4)
            plt.title(fr"Time- and horizontally averaged $Sk(S)$ variation over $y$-axis, $n = {case_name[-2:]}^3$")
            plt.xlabel(fr"$\langle {var} \rangle / \langle ss \rangle ^{{3/2}}$")
            plt.axhspan(yi_noS_f, yi_S_f, color='blue',alpha = 0.25)
            plt.axhline(y=y_i, color='k',linestyle='-.',alpha=0.8)
            plt.ylabel(r"$y/{y_i^0}$")
            plt.ylim(top = 2.0,bottom=0)
            plt.axvline(x=0, color='k', linestyle='dotted',  alpha=0.8)
            plt.grid(True)
            plt.gcf().savefig(os.path.join(over_y_folder, f'{var}_over_y.png'))
        # elif var == "cccc":  
        #     plt.figure(figsize=(8,6))
        #     plt.plot(ds_y[var]/(ds_y["ccc"]**(4/3)), ds_y["y"]/y0_inv, label=fr"$\langle {var} \rangle$")
        #     plt.title(fr"Time- and horizontally averaged $Ku(C)$ variation over $y$-axis, $n = {case_name[-2:]}^3$")
        #     plt.xlabel(fr"$\langle {var} \rangle / \langle ccc \rangle ^{{4/3}}$")
        #     plt.ylabel(r"$y/{y_i^0}$")
        #     plt.axvline(x=0, color='k', linestyle='dotted',  alpha=0.8)
        #     plt.grid(True)
        #     plt.gcf().savefig(os.path.join(over_y_folder, f'{var}_over_y.png'))
        # elif var == "ssss":
        #     plt.figure(figsize=(8,6))
        #     plt.plot(ds_y[var]/(ds_y["sss"]**(4/3)), ds_y["y"]/y0_inv, label=fr"$\langle {var} \rangle$")
        #     plt.title(fr"Time- and horizontally averaged $Ku(S)$ variation over $y$-axis, $n = {case_name[-2:]}^3$")
        #     plt.xlabel(fr"$\langle {var} \rangle / \langle sss \rangle ^{{4/3}}$")
        #     plt.ylabel(r"$y/{y_i^0}$")
        #     plt.axvline(x=0, color='k', linestyle='dotted',  alpha=0.8)
        #     plt.grid(True)
        #     plt.gcf().savefig(os.path.join(over_y_folder, f'{var}_over_y.png'))
        elif var == "ttt":
            plt.figure(figsize=(7,8))
            plt.plot(ds_y[var]/(ds_y["tt"]**(3/2)), ds_y["y"]/y0_inv, label=fr"$\langle {var} \rangle$")
            plt.title(fr"Time- and horizontally averaged $Sk(T)$ variation over $y$-axis, $n = {case_name[-2:]}^3$")
            plt.xlabel(fr"$\langle {var} \rangle / \langle tt \rangle ^{{3/2}}$")
            plt.axhspan(yi_noS_f, yi_S_f, color='blue',alpha = 0.25)
            plt.axhline(y=y_i, color='k',linestyle='-.',alpha=0.8)
            plt.ylabel(r"$y/{y_i^0}$")
            plt.ylim(top = 2.0,bottom=0)
            plt.xlim(right=25000)
            plt.axvline(x=0, color='k', linestyle='dotted',  alpha=0.8)
            plt.grid(True)
            plt.gcf().savefig(os.path.join(over_y_folder, f'{var}_over_y.png'))
        # elif var == "tttt":
        #     plt.figure(figsize=(8,6))
        #     plt.plot(ds_y[var]/(ds_y["ttt"]**(4/3)), ds_y["y"]/y0_inv, label=fr"$\langle {var} \rangle$")
        #     plt.title(fr"Time- and horizontally averaged $Ku(T)$ variation over $y$-axis, $n = {case_name[-2:]}^3$")
        #     plt.xlabel(fr"$\langle {var} \rangle / \langle ttt \rangle ^{{4/3}}$")
        #     plt.ylabel(r"$y/{y_i^0}$")
        #     plt.axvline(x=0, color='k', linestyle='dotted',  alpha=0.8)
        #     plt.grid(True)
        #     plt.gcf().savefig(os.path.join(over_y_folder, f'{var}_over_y.png'))
        elif var == "vv":
            plt.figure(figsize=(7,8))
            plt.plot((ds_y[var]-ds_y["nutotdvdy"])/v_star**2, ds_y["y"]/y0_inv,label=fr"$\langle {var} \rangle / v_*^2$",color="blue")
            plt.plot(-ds_y["nutotdvdy"]/v_star**2, ds_y["y"]/y0_inv,label=fr"$SGS component$",color="blue",linestyle="--")
            plt.title(fr"Time- and horizontally averaged ${var}$ variation over $y$-axis, $n = {case_name[-2:]}^3$")
            plt.xlabel(fr"$\langle {var} \rangle / v_*^2$")
            plt.ylabel(r"$y/{y_i^0}$")
            plt.axhspan(yi_noS_f, yi_S_f, color='blue',alpha = 0.25)
            plt.axhline(y=y_i, color='k',linestyle='-.',alpha=0.8)
            plt.ylim(top = 2.0,bottom=0)
            plt.axvline(x=0, color='k', linestyle='dotted',  alpha=0.8)
            plt.grid(True)
            plt.gcf().savefig(os.path.join(over_y_folder, f'{var}_over_y.png'))
        elif var == "uv":
            plt.figure(figsize=(7,8))
            plt.plot((ds_y[var]-ds_y["nutotdudy"])/v_star*Ug, ds_y["y"]/y0_inv,label=fr"$\langle {var} \rangle / v_*^2$",color="blue")
            plt.plot(-ds_y["nutotdudy"]/v_star*Ug, ds_y["y"]/y0_inv,label=fr"$SGS component$",color="blue",linestyle="--")
            plt.title(fr"Time- and horizontally averaged ${var}$ variation over $y$-axis, $n = {case_name[-2:]}^3$")
            plt.xlabel(fr"$\langle {var} \rangle / v_*U_g$")
            plt.ylabel(r"$y/{y_i^0}$")
            plt.axhspan(yi_noS_f, yi_S_f, color='blue',alpha = 0.25)
            plt.axhline(y=y_i, color='k',linestyle='-.',alpha=0.8)
            plt.ylim(top = 2.0,bottom=0)
            plt.axvline(x=0, color='k', linestyle='dotted',  alpha=0.8)
            plt.grid(True)
            plt.gcf().savefig(os.path.join(over_y_folder, f'{var}_over_y.png'))
        elif var == "vvv":
            plt.figure(figsize=(7,8))
            plt.plot(ds_y[var]/(ds_y["vv"]**(3/2)), ds_y["y"]/y0_inv, label=fr"$\langle {var} \rangle$")
            plt.title(fr"Time- and horizontally averaged $Sk(v)$ variation over $y$-axis, $n = {case_name[-2:]}^3$")
            plt.xlabel(fr"$\langle {var} \rangle / \langle vv \rangle ^{{3/2}}$")
            plt.ylabel(r"$y/{y_i^0}$")
            plt.axhspan(yi_noS_f, yi_S_f, color='blue',alpha = 0.25)
            plt.axhline(y=y_i, color='k',linestyle='-.',alpha=0.8)
            plt.ylim(top = 2.0,bottom=0)
            plt.axvline(x=0, color='k', linestyle='dotted',  alpha=0.8)
            plt.grid(True)
            plt.gcf().savefig(os.path.join(over_y_folder, f'{var}_over_y.png'))
        elif var == "dtdy":
            plt.figure(figsize=(7,8))
            plt.plot(ds_y[var],ds_y["y"]/y0_inv, label=fr"$\langle \frac{{dT}}{{dy}} \rangle$")
            plt.title(fr"Time- and horizontally averaged $\langle \frac{{dT}}{{dy}} \rangle$ variation over $y$-axis, $n = {case_name[-2:]}^3$")
            plt.axhspan(yi_noS_f, yi_S_f, color='blue',alpha = 0.25)
            plt.ylabel(r"$y/{y_i^0}$")
            plt.ylim(top = 2.0,bottom=0)
            plt.axvline(x=0, color='k', linestyle='dotted',  alpha=0.8)
            plt.grid(True)
            plt.gcf().savefig(os.path.join(over_y_folder, f'{var}_over_y.png'))
        # elif var == "vvvv":
        #     plt.figure(figsize=(7,8))
        #     plt.plot(ds_y[var]/(ds_y["vvv"]**(4/3)), ds_y["y"]/y0_inv, label=fr"$\langle {var} \rangle$")
        #     plt.title(fr"Time- and horizontally averaged $Ku(v)$ variation over $y$-axis, $n = {case_name[-2:]}^3$")
        #     plt.xlabel(fr"$\langle {var} \rangle / \langle vvv \rangle ^{{4/3}}$")
        #     plt.ylabel(r"$y/{y_i^0}$")
        #     plt.axhspan(yi_noS_f, yi_S_f, color='blue',alpha = 0.25)
        #     plt.ylim(top = 2.0,bottom=0)
        #     plt.axvline(x=0, color='k', linestyle='dotted',  alpha=0.8)
        #     plt.grid(True)
        #     plt.gcf().savefig(os.path.join(over_y_folder, f'{var}_over_y.png'))
        # else:
            # plt.figure(figsize=(7,8))
            # plt.plot(ds_y[var],ds_y["y"]/y0_inv, label=fr"$\langle {var} \rangle$")
            # plt.title(fr"Time- and horizontally averaged $\langle {var} \rangle$ variation over $y$-axis, $n = {case_name[-2:]}^3$")
            # plt.xlabel(fr"$ \langle {var}\rangle$")
            # plt.axhspan(yi_noS_f, yi_S_f, color='blue',alpha = 0.25)
            # plt.ylabel(r"$y/{y_i^0}$")
            # plt.ylim(top = 2.0,bottom=0)
            # plt.axvline(x=0, color='k', linestyle='dotted',  alpha=0.8)
            # plt.grid(True)
            # plt.gcf().savefig(os.path.join(over_y_folder, f'{var}_over_y.png'))


##########################################################################################################################################

#%% Comparison of scalar statistics
        
if not passive_scals:
    scalar_comp = 0

if scalar_comp:

    ## NOTE: normalisation by C and S not included (I'm lazy). If C or S != 1 it must be edited
    if C != 1 or S != 1:
        print("WARNING: C or S != 1: include normalisation in scalar_comp routine.")
        print("")

    print('Scalars comparison...')
    ds = xr.open_dataset('data/'+case_name+'.nc')
    ds = ds.where(ds['y'] <= y_cut, drop=True)
    cscomp_folder = f'postprocess/comparison__scalars/'
    os.makedirs(cscomp_folder, exist_ok=True)

    Q,g = q/rhoCp,9.81
    y_i = ds.y.values[find_zi_idx(case_name)]
    v_star = (g/theta_0 * Q * y_i)**(1/3)

    for var in ["c","cc","ccc","cccc"]:
        idxc = vars2study.index(var)
        idxs = idxc+1
        plt.figure(figsize=(7,8))
        if var == "c":
            plt.title(fr"Comparison of $\langle C \rangle /C_0 $ and $\langle S \rangle /S_0$ over y-axis")
            plt.plot(ds[vars2study[idxc]]/C, ds["y"]/y0_inv, label=fr'Top-down passive scalar $C$',color="blue")
            plt.plot(ds[vars2study[idxs]]/S, ds["y"]/y0_inv, label=fr'Bottom-up passive scalar $S$',color="red")
            plt.xlabel(fr"$\langle C \rangle /C_0, \langle S \rangle /S_0$")
        elif var == "cc":
            plt.title(fr"Comparison of $\langle {vars2study[idxc]} \rangle$ and $\langle {vars2study[idxs]} \rangle$ over y-axis")
            plt.plot(ds[vars2study[idxc]]/C**2, ds["y"]/y0_inv, label=fr'Top-down passive scalar $C$',color="blue")
            plt.plot(ds[vars2study[idxs]]/S**2, ds["y"]/y0_inv, label=fr'Bottom-up passive scalar $S$',color="red")
            plt.xlabel(fr"$\langle {vars2study[idxc]} \rangle /C_0^2, \langle {vars2study[idxs]} \rangle /S_0^2$")
        elif var == "ccc":
            plt.title(fr"Comparison of $\langle Sk(C) \rangle$ and $\langle Sk(S) \rangle$ over y-axis")
            plt.plot(ds[vars2study[idxc]]/(ds["cc"]**(3/2)), ds["y"]/y0_inv, label=fr'Top-down passive scalar $C$',color="blue")
            plt.plot(ds[vars2study[idxs]]/(ds["ss"]**(3/2)), ds["y"]/y0_inv, label=fr'Bottom-up passive scalar $S$',color="red")
            plt.xlabel(fr"$\langle {vars2study[idxc]} \rangle / \langle cc \rangle ^{{3/2}}, \langle {vars2study[idxs]} \rangle / \langle ss \rangle ^{{3/2}}$")
        else:
            pass
        # elif var == "cccc":
        #     plt.title(fr"Comparison of $\langle Ku(C) \rangle$ and $\langle Ku(S) \rangle$ over y-axis")
        #     plt.plot(ds[vars2study[idxc]]/(ds["ccc"]**(4/3)), ds["y"]/y0_inv, label=fr'Top-down passive scalar $C$')
        #     plt.plot(ds[vars2study[idxs]]/(ds["sss"]**(4/3)), ds["y"]/y0_inv, label=fr'Bottom-up passive scalar $S$')
        #     plt.xlabel(fr"$\langle {vars2study[idxc]} \rangle / \langle ccc \rangle ^{{4/3}}, \langle {vars2study[idxs]} \rangle / \langle sss \rangle ^{{4/3}}$")
        plt.axhspan(yi_noS_f, yi_S_f, color='grey',alpha = 0.35)
        plt.axhspan(475 / y0_inv, 525 / y0_inv, color='blue',alpha = 0.25)
        plt.axhspan(0, 50 / y0_inv, color='red',alpha = 0.25)
        plt.axvline(x=0, color='k', linestyle='dotted', alpha=0.3,linewidth=0.4)
        plt.legend(prop={'size': 8})
        plt.ylim(top = y_cut/y0_inv)
        plt.grid()
        plt.ylabel(r"$y/{y_i^0}$")
        plt.gcf().savefig(os.path.join(cscomp_folder, f'{vars2study[idxc]}_{vars2study[idxs]}_comparison.png'))
    for var in ["cu","cv","cw"]:
        idxc = vars2study.index(var)
        idxs = idxc+1
        plt.figure()
        plt.title(fr"Comparison of $\langle {vars2study[idxc]} \rangle$ and $\langle {vars2study[idxs]} \rangle$ over y-axis")
        if var == "cu":
            plt.plot((ds[vars2study[idxc]]-ds["xitotdcdx"])/(C*Ug), ds["y"]/y0_inv,label=fr"Top-down passive scalar $C$",color="blue")
            plt.plot(-ds["xitotdcdx"]/(C*Ug), ds["y"]/y0_inv,linestyle="--",color="blue")
            plt.plot((ds[vars2study[idxs]]-ds["xitotdsdx"])/(S*Ug), ds["y"]/y0_inv,label=fr"Bottom-up passive scalar $S$",color="red")
            plt.plot(-ds["xitotdsdx"]/(S*Ug), ds["y"]/y0_inv,linestyle="--",color="red")
        elif var == "cv":
            plt.plot((ds[vars2study[idxc]]-ds["xitotdcdy"])/(C*v_star), ds["y"]/y0_inv,label=fr"Top-down passive scalar $C$",color="blue")
            plt.plot(-ds["xitotdcdy"]/(C*v_star), ds["y"]/y0_inv,linestyle="--",color="blue")
            plt.plot((ds[vars2study[idxs]]-ds["xitotdsdy"])/(S*v_star), ds["y"]/y0_inv,label=fr"Bottom-up passive scalar $S$",color="red")
            plt.plot(-ds["xitotdsdy"]/(S*v_star), ds["y"]/y0_inv,linestyle="--",color="red")
        elif var == "cw":
            plt.plot((ds[vars2study[idxc]]-ds["xitotdcdz"])/(C*v_star), ds["y"]/y0_inv,label=fr"Top-down passive scalar $C$",color="blue")
            plt.plot(-ds["xitotdcdz"]/(C*Ug), ds["y"]/y0_inv,linestyle="--",color="blue")
            plt.plot((ds[vars2study[idxs]]-ds["xitotdsdz"])/(S*v_star), ds["y"]/y0_inv,label=fr"Bottom-up passive scalar $S$",color="red")
            plt.plot(-ds["xitotdsdz"]/(S*Ug), ds["y"]/y0_inv,linestyle="--",color="red")
        plt.axvline(x=0, color='k', linestyle='dotted', alpha=0.3,linewidth=0.4)
        plt.axhspan(yi_noS_f, yi_S_f, color='grey',alpha = 0.35)
        plt.axhspan(475 / y0_inv, 525 / y0_inv, color='blue',alpha = 0.25)
        plt.axhspan(0, 50 / y0_inv, color='red',alpha = 0.25)
        plt.ylim(top = y_cut/y0_inv)
        plt.legend(prop={'size': 8})
        plt.grid()
        plt.ylabel(r"$y/{y_i^0}$")
        plt.xlabel(fr"$\langle {vars2study[idxc]} \rangle / C_0 U_g, \langle {vars2study[idxs]} \rangle / S_0 U_g$") if "v" not in var else plt.xlabel(fr"$\langle {vars2study[idxc]} \rangle / C_0 v_*, \langle {vars2study[idxs]} \rangle / S_0 v_*$")
        plt.gcf().savefig(os.path.join(cscomp_folder, f'{vars2study[idxc]}_{vars2study[idxs]}_comparison.png'))
    # for var in ["dcdy"]:
    #     idxc = vars2study.index(var)
    #     idxs = idxc+1
    #     plt.figure()
    #     plt.title(fr"Comparison of $\langle dC/dy \rangle$ and $\langle dS/dy \rangle$ over y-axis")
    #     plt.plot(ds[vars2study[idxc]], ds["y"]/y0_inv, label=fr'Top-down passive scalar $C$')
    #     plt.plot(ds[vars2study[idxs]], ds["y"]/y0_inv, label=fr'Bottom-up passive scalar $S$')
    #     plt.axvline(x=0, color='k', linestyle='dotted', alpha=0.3,linewidth=0.4)
    #     plt.legend()
    #     plt.grid()
    #     plt.ylabel(r"$y/{y_i^0}$")
    #     plt.xlabel(fr"$\langle dC/dy \rangle, \langle dS/dy \rangle$")
    #     plt.gcf().savefig(os.path.join(cscomp_folder, f'{vars2study[idxc]}_{vars2study[idxs]}_comparison.png'))

##########################################################################################################################################

#%% comparison with other simulation 
            
## use this routine for a quick comparison ONLY. For the fancy comparison use ../../compare_res.py

if comparison:
    print('Data comparison...')
    
    # find file to compare and create folder to store data
    ds = xr.open_dataset('data/'+case_name+'.nc')
    ds = ds.where(ds['y'] <= y_cut, drop=True)
    for dir in os.listdir('..'):
        if dir.startswith(comp_case):
                home = os.path.join("..",dir,"output") 
                comp_file = next((file.split('0.')[0] 
                                for file in os.listdir(home) 
                                if file.endswith('0001') and file.startswith('n_')),None) 
    ds_other = xr.open_dataset('../'+comp_case+'/data/'+comp_file+'.nc')
    ds_other = ds_other.where(ds_other['y'] <= y_cut, drop=True)
    comp_folder = f'postprocess/comparison__{comp_file}/'
    os.makedirs(comp_folder, exist_ok=True)
    
    for var in vars2study:
        # plot variables from different simulations together 
        plt.figure(figsize=(8, 6))
        ds[var].plot.line(y='y',label=f'{var}_{case_name}')
        ds_other[var].plot.line(y='y',label=f'{var}_{comp_file}')
        plt.axvline(x=0, color='k', linestyle='dotted', alpha=0.5)
        plt.title(rf'Comparison of {var} over y-axis')
        plt.legend(prop={'size': 8})
        plt.grid()
        plt.gcf().savefig(os.path.join(comp_folder, f'{var}_comparison.png'))
        
        # compute and plot RMS error over y (probably remove it if you want to include more than two sim)
        plt.figure(figsize=(8, 6))
        rms_err = np.array([])
        for i in range(len(ds['y'])):
            rms_err = np.append(rms_err,np.sqrt(np.mean((ds[var][i] - ds_other[var][i])**2)))
        plt.plot(rms_err,ds['y'],color='red')
        plt.xlabel(rf'{var} RMS error')
        plt.ylabel(r'$y$')
        plt.axvline(x=0, color='k', linestyle='dotted', alpha=0.5)
        plt.grid()
        plt.title(rf'RMS for ${var}$ in the compared simulations')
        plt.gcf().savefig(os.path.join(comp_folder, f'{var}_RMS_err.png'))


##########################################################################################################################################


#%% Temperature and scalar horizontal spectrum computation
        
# adapted from https://github.com/gummif/SpESO/tree/master

if spectrum:
    print("Horizontal spectra computation...")
    spec_folder = f'postprocess/spectra/'
    os.makedirs(spec_folder, exist_ok=True)
    temperature_data = time_avg(Nt,case_name,final_f,nz,ny,nx,"temperature")   
    if passive_scals:
        scalar_c_data = time_avg(Nt,case_name,final_f,nz,ny,nx,"s01")   
        scalar_s_data = time_avg(Nt,case_name,final_f,nz,ny,nx,"s02") 
        data_list = np.array([scalar_c_data,scalar_s_data,temperature_data])
    else:
        data_list = np.array([temperature_data])

    ### preliminary operations
    N = temperature_data.shape[0]
    ds_tmp = xr.open_dataset("data/"+case_name+".nc")
    ds_tmp = ds_tmp.where(ds_tmp['y'] <= y_cut, drop=True)
    y_i = ds_tmp.y.values[find_zi_idx(case_name)]
    y_perc = [0.1,0.5,1,2]
    y_heights = [el*y_i for el in y_perc]   # surface, middle, inversion, free
    y_idx = nearest_idx(list(ds_tmp.y.values), y_heights)

    ### separate temperature, scalar c and scalar s spectrum computation
    d_idx = 0
    for m,data in enumerate(data_list):
        fig,ax = plt.subplots()
        for i,idx in enumerate(y_idx):
            # compute and plot spectrum
            E,kvec,_ = compute_spectrum(data,"none",idx,4,1)
            E_norm = E*(X*Z/theta_0**2)
            k_norm = kvec*y_i
            plt.loglog(k_norm,E_norm,label=fr'$y = {y_perc[i]} \cdot y_i$') 
            plt.xlabel(r"$k \cdot y_i$")
            if passive_scals:
                if d_idx == 0:
                    st = "top-down passive scalar ($C$)"
                    ss = "c"
                    e  = "E_\mathrm{c}"
                elif d_idx == 1:
                    st = "bottom-up passive scalar ($S$)" 
                    ss = "s"
                    e = "E_\mathrm{s}"
                elif d_idx > 1:
                    st = "temperature ($T$)"
                    ss = "temp"
                    e = "E_\mathrm{T}"
            else:
                st = "temperature ($T$)"
                ss = "temp"
                e = "E_\mathrm{T}"
            plt.ylabel(fr"${e} \cdot N^2/T_0^2$")
            plt.suptitle(fr'Time-averaged horizontal {st} spectrum'+'\n'+'at different heights $y$')
            x_line = np.linspace(4e-1, 100, E.shape[0]) 
            if i == 2:
                max_plot = np.log(max(E)) 
        if m == 2 or passive_scals == 0:
            plt.ylim(bottom=1e-8, top=np.log(max(E))*10)
            plt.xlim(left=4e-1)
            plt.loglog(x_line, 1e1*x_line**(-3),linestyle='-.',color='black',linewidth='0.8',alpha=0.6,label=r'$k^{-3}$')
            plt.loglog(x_line, 5e1*x_line**(-5/3),linestyle='--',color='black',linewidth='0.8',alpha=0.6,label=r'$k^{-5/3}$')
        else:
            plt.ylim(bottom=2e-12,top=max_plot*10)
            plt.xlim(left=4e-1)
            plt.loglog(x_line, 5e-1*x_line**(-5/3),linestyle='--',color='black',linewidth='0.8',alpha=0.6,label=r'$k^{-5/3}$')
        plt.grid()
        plt.legend(prop={'size': 8},loc='lower left',ncol=2)
        plt.gcf().savefig(os.path.join(spec_folder, f'{case_name}_{ss}_spectrum.png'))
        d_idx += 1

    # scalar spectrum computation (c and s together)
    if passive_scals:
        # compute 2D fft of the variable
        fig,ax = plt.subplots()
        cmap = plt.get_cmap('tab20')
        c = 0
        for i,idx in enumerate(y_idx):
            Ec,_,_ = compute_spectrum(scalar_c_data,"none",idx,4,1)
            Es,kvec,_ = compute_spectrum(scalar_s_data,"none",idx,4,1)

            # create correct colormap
            color_ec = cmap(c)
            color_es = cmap(c+1)
            c += 2

            # plot spectrum and -5/3 line
            plt.loglog(kvec*y_i,Ec*(X*Z/theta_0**2),label=fr'$E_c \cdot N^2/T_0^2, y = {y_perc[i]} \cdot y_i$',color=color_ec)
            plt.loglog(kvec*y_i,Es*(X*Z/theta_0**2),label=fr'$E_s \cdot N^2/T_0^2, y = {y_perc[i]} \cdot y_i$',color=color_es)
            plt.xlabel(r"$k \cdot y_i$")
            plt.ylabel(r"$E_c, E_s \cdot N^2/T_0^2$")
            plt.suptitle(fr'Time-averaged horizontal passive scalars spectra at different heights $y$')        
            x_line = np.linspace(4e-1, 100, E.shape[0]) 
            if i == 2:
                max_plot = np.log(max(Ec))
        plt.loglog(x_line, 1e-2*x_line**(-5/3),linestyle='--',color='black',linewidth='0.8',alpha=0.6,label=r'$k^{-5/3}$')
        # plt.loglog(x_line, 1e-3*x_line**(-3),linestyle='-.',color='black',linewidth='0.8',alpha=0.6,label=r'$k^{-3}$')
        plt.grid()
        plt.legend(prop={'size': 8},loc='lower left',ncol=2)
        plt.ylim(bottom=2e-12,top=max_plot*10)
        plt.xlim(left=4e-1)
        plt.gcf().savefig(os.path.join(spec_folder, f'scal_spectrum.png'))


##########################################################################################################################################

#%% Temporal evolution 

##  NOTE: I must have done some mistake in the Fortran implementation on plane_average for the 
##        passive scalars. Each time appears twice (taken care at lines ¤) and the maximum scalar
##        value is higher than expected (taken care at lines %)

if time_evolution:

    print("Computing the temporal evolution...")

    os.system("mkdir postprocess/time_evol/")

    vars = ["t","c","s"] if passive_scals else ["t"]
    norm_vars = [theta_0,C,S]
    titles = [ r"temperature $\langle T \rangle$ over y",
               r"passive scalar $\langle C \rangle$ over y",
               r"passive scalar $\langle S \rangle$ over y" ] if passive_scals else [
                                            r"temperature $\langle T \rangle$ over y"
                                            ]
    labels = [ r"$\langle T \rangle / T_0$",
               r"$\langle C \rangle / C_0$",
               r"$\langle S \rangle / S_0$" ] if passive_scals else [
                                            r"$\langle T \rangle / T_0$"
                                            ]

    for v,var in enumerate(vars):
        ds = np.loadtxt(f"output/plane_average_{var}.dat")
        time = ds[:,0] if v == 0 else ds[::2,0]          # ¤
        profile = ds[:,1:] if v == 0 else ds[::2,1:]    # ¤
        y_norm = np.linspace(0,Y/y0_inv,len(profile[1]))
        plt.rcParams["axes.prop_cycle"] = plt.cycler("color", plt.cm.jet(np.linspace(0,1,len(time))))
        plt.figure()
        for i in range(len(time)):
            if i == 1 or i == len(time)-1: 
                plt.plot(profile[i]/norm_vars[v],y_norm,label=fr"t = {round(time[i]/3600,2)} h")  # %
            else:
                plt.plot(profile[i]/norm_vars[v],y_norm,label="_noLegend_")  # %
        plt.title(fr"Time evolution of the x-y averaged {titles[v]}")
        plt.grid()
        plt.legend()
        plt.xlabel(fr"{labels[v]}")
        plt.ylabel(r"$y/y_i^0$")
        plt.gcf().savefig(os.path.join("postprocess/time_evol", f'temp_evol_{var}.png'))
    
    ## To have a clearer representation of the first instants, look at the end of the script

    print("Computing the temporal evolution of the inversion height...")
    zi_data_list = []
    sorted_file_names = sorted([file for file in os.listdir("output/") 
                        if file.startswith("sts")], 
                        key=numeric_sort)
    y_vect = []
    Q,g,kappa = q/rhoCp,9.81,0.41 
    y_i = xr.open_dataset("data/"+case_name+".nc")
    y_i = y_i.where(y_i['y'] <= y_cut, drop=True)
    y_i = y_i.y.values[find_zi_idx(case_name)]
    eddy_turnover_t = y_i / (g/theta_0 * Q * y_i)**(1/3) # average yi
    # iterate through file and find the maximum of tt, corresponding to zi
    for file in sorted_file_names:
        zi_data = xr.open_dataset("output/"+file)
        zi_data = zi_data.where(zi_data['y'] <= y_cut, drop=True)
        tt = zi_data.s56 - zi_data.s55**2
        tt = tt.mean(dim=['x'])
        max_tt = max(tt[0].values)
        _,max_idx = np.where(tt == max_tt)
        if max_idx > 1:
            y_vect.append(zi_data.y.values[max_idx]/y0_inv) 
    t_vect = np.linspace(0,int(final_time)/eddy_turnover_t,len(y_vect))
    plt.figure()
    plt.plot(t_vect, y_vect)
    plt.plot(t_vect, y_vect, marker='x', linestyle='None', color='k', markersize=4)
    plt.title(r"Time evolution of the inversion height $y_i$")
    plt.grid()
    plt.xlabel(r"$t/T$")
    plt.ylabel(r"$y_i/y_i^0$")
    plt.gcf().savefig(os.path.join("postprocess/time_evol/", f'invers_y.png'))

    print("Computing the time perturbations at different points...")
    data = np.loadtxt(case_name+".his",skiprows=5)
    n_p = 4

    if passive_scals:
        data = [analyse_points(data,5,n_p),    # T
                analyse_points(data,-2,n_p),   # c
                analyse_points(data,-1,n_p),   # s
                analyse_points(data,2,n_p),    # v
                analyse_points(data,1,n_p)     # u 
            ]
        titles = [r"temperature $T'$", r"top-down scalar $c$", 
                r"top-down scalar from ic $s$", r"vertical velocity $w$", r"horizontal velocity $u$"]
        labels= [r"$T [K]$", r"$c/C_0$", 
                r"$s/S_0$", r"$v [m/s]$", r"$u [m/s]$"]
        heights = [r"$y = 100 m$", r"$y = 250 m$", 
                r"$y = 450 m$", r"$y = 600 m$"]
    else:
        data = [analyse_points(data,5,n_p),    # T
                analyse_points(data,3,n_p),    # w
                analyse_points(data,2,n_p),    # v
                analyse_points(data,1,n_p)     # u 
            ]
        titles = [r"temperature $T$", r"spanwise velocity $w$", 
                  r"vertical velocity $v$", r"streamwise velocity $u$"]
        labels= [r"$T' [K]$", r"$w [m/s]$", 
                 r"$v [m/s]$", r"$u [m/s]$"]
        heights = [r"$y = 100 m$", r"$y = 250 m$", 
                   r"$y = 450 m$", r"$y = 600 m$"]

    t_vect = np.linspace(0,int(final_time),len(data[0][0]))

    for j in range(len(data)):
        fig,axs = plt.subplots(2,2, figsize=(8.27,11.69*0.75))
        plt.suptitle(r"Temporal fluctuations of " +titles[j]+ r" at four different heights")
        for i, ax in enumerate(axs.flat):
            ax.plot(t_vect,data[j][i],linewidth=0.8)
            ax.set_title(heights[i])
            ax.set_xlabel(r"t [s]")  # X label for bottom two plots
            ax.set_ylabel(labels[j])  # Y label based on subfigure
            if i // 2 == 0:
                ax.set_xticklabels([])
            ax.grid(True)
            ax.axhline(y=0, color='k', linestyle='dotted', linewidth=0.8)
        plt.tight_layout()
        plt.gcf().savefig(os.path.join("postprocess/time_evol/", f'point_variation_{labels[j][-2]}.png'))

#########################################################################################################################################

#%% slice plotting
        
## TO DO: put time in hours

if slice_plot:

    os.system("mkdir postprocess/slices/")
    if passive_scals:
        titles=["Temperature [K]","Top-down scalar $C$","Bottom-up scalar $S$"]
        variables = ["temperature","s01","s02"]
    else:
        titles=["Temperature [K]"]
        variables = ["temperature"]

    # take 4 slices from the 10th snapshot (should correspond to ~5T)
    ds = xr.open_dataset( "output/"+sorted([file for file in os.listdir("output/") 
                                    if file.startswith("sts"+case_name)], 
                                    key=numeric_sort)[2] )
    time = ds.time.values
    ds = ds.where(ds['y'] <= y_cut, drop=True)
    tt = ds.s56 - ds.s55**2
    tt = tt.mean(dim=['x'])
    max_tt = max(tt[0].values)
    _,max_idx = np.where(tt == max_tt)
    y_i = ds.y.values[ max_idx ] 
    y_perc = [0.1,0.5,1,1.3]
    y_heights = [el*y_i for el in y_perc]   # surface, middle, inversion, free
    ds = xr.open_dataset( "output/"+sorted([file for file in os.listdir("output/") 
                                    if file.startswith(case_name) and "nek5000" not in file], 
                                    key=numeric_sort)[1] )  # should be around 3T
    ds = ds.where(ds['y'] <= y_cut, drop=True)
    y_idx = nearest_idx(list(ds.y.values), y_heights)

    for v,var in enumerate(variables):
        fig, axs = plt.subplots(2, 2,figsize=(13,12))
        plt.suptitle(fr"{titles[v]} at different heights and t = {time} s") 

        for i, ax in enumerate(axs.flat):
            surf = ax.imshow(ds[var].isel(y=y_idx[i]),cmap="RdBu_r",
                             origin="lower",extent=[0,1,0,1])  # to set same colorscale: vmin=301, vmax=305
            ax.set_title(fr"${y_perc[i]} \cdot y_i$")  
            divider = make_axes_locatable(ax)
            cax = divider.append_axes('right', size='5%', pad=0.05)
            cbar = fig.colorbar(surf, cax=cax, orientation='vertical')
            if i == 0 or i == 1:
                ax.set_xticklabels([])
            if i == 1 or i == 3:
                ax.set_yticklabels([])
                # cax.set_ylabel(fr'{titles[v]}', rotation=270)
            if i == 0 or i == 2:
                ax.set_ylabel(r"$z/Z$")
            if i == 2 or i == 3:
                ax.set_xlabel(r"$x/X$")  
        plt.tight_layout()
        plt.gcf().savefig(os.path.join("postprocess/slices/", f'{var}_hor_slices_{case_name}.png'))

    print("Plotting vertical scalar slices at different times... ")
    
    times = [1500, 3000, 6000, 10500, 13500]
    # take 4 slices from different times
    data_list = []
    for j in [1,2,4,7,9]:  # t = 1500, 3000, 6000, 10500, 13500 s
        for file in os.listdir("output/"):
            if file.startswith(case_name) and file.endswith("0"+str(j)):
                ds = xr.open_dataset("output/"+file)
                ds = ds.where(ds['y'] <= y_cut, drop=True)
                data_list.append(ds)

    for v,var in enumerate(variables):
        fig, axs = plt.subplots(5,1,figsize=(16,10))
        plt.suptitle(fr"{titles[v]} at different times and $0.5 \cdot Z$")  

        for i, ax in enumerate(axs.flat):
            if var == "temperature":
                surf = ax.imshow(data_list[i][var].isel(z=80),cmap="RdBu_r",
                                 origin="lower",extent=[0,5000,0,2000])  # to set same colorscale: vmin=301, vmax=305
            elif var == "s01":
                surf = ax.imshow(data_list[i][var].isel(z=80),cmap="RdBu_r",
                                 origin="lower", extent=[0,5000,0,2000])
            else:
                surf = ax.imshow(data_list[i][var].isel(z=80),cmap="RdBu_r",
                                 origin="lower", extent=[0,5000,0,2000])
            ax.set_title(fr"${times[i]} s$")  
            if i < len(axs.flat)-1:
                ax.set_xlabel("")
                ax.set_xticklabels([])
            else:
                ax.set_xlabel(r"$x$")
            ax.set_ylabel(r"$y$")
            # ax.axhline(y=500, color='k', linestyle='dotted')
            divider = make_axes_locatable(ax)
            cax = divider.append_axes('right', size='5%', pad=0.05)
            fig.colorbar(surf, cax=cax, orientation='vertical')
            ax.set_ylim(bottom=0,top=y_cut)  #Zoom
            ax.set_xlim(left=0,right=5000)
        plt.tight_layout()
        plt.gcf().savefig(os.path.join("postprocess/slices/", f'{var}_ver_slices_{case_name}.png'))

#########################################################################################################################################

print("Done.")

# %% ARCHIVE: snippets or functions which could be useful

## snippet to have a clearer representation of the time evolution in the first instants (<3000s):
# for v,var in enumerate(vars):
#         ds = np.loadtxt(f"output/plane_average_{var}.dat")
#         time = ds[:,0] if v == 0 else ds[::2,0]          # ¤
#         profile = ds[:,1:] if v == 0 else ds[::2,1:]    # ¤
#         y_norm = np.linspace(0,Y/y0_inv,len(profile[1]))
#         plt.figure()
#         plt.rcParams["axes.prop_cycle"] = plt.cycler("color", plt.cm.jet(np.linspace(0,1,350)))

#         for i in range(len(time)):
#             if i == 1 or time[i]>=2000: 
#                 plt.plot(profile[i]/norm_vars[v],y_norm,label=fr"t = {round(time[i]/3600,2)} h")  # %
#             else:
#                 plt.plot(profile[i]/norm_vars[v],y_norm,label="_noLegend_")  # %
#             if time[i] >= 2000:
#                 break
#         plt.title(fr"Time evolution of the x-y averaged {titles[v]}")
#         plt.grid()
#         plt.legend()
#         plt.xlabel(fr"{labels[v]}")
#         plt.ylabel(r"$y/y_i^0$")
#         plt.gcf().savefig(os.path.join("postprocess/time_evol", f'temp_evol_{var}.png'))
