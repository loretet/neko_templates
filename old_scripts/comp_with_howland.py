
""" 
Compare simulations in a pseudo-steady state.
Optimized for analysis of Coriolis simulations.

Created on February 12, 2025.
Updated in March 2025.

It's a copy of comp_orig.py, but optimised for analysis on each 
separate latitude, comparing EW and WE. The two scripts will be joint.

Lorenzo Donati
"""

#%%
import sys
sys.path.append('/cfs/klemming/home/l/ldl/Public/nektsrs/')  #tsrs not working with four scalars???
import os
import xarray as xr
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.colors import BoundaryNorm
from matplotlib.gridspec import GridSpec
import numpy as np
plt.rcParams['image.cmap'] = 'magma' 
plt.rcParams['figure.dpi'] = 1000
plt.rcParams.update({'figure.max_open_warning':0})

# user input
mother_folder = os.path.dirname(os.path.abspath(__file__))+"/"

wndir = "both"  # "EW", "WE", "both"
lats = [20]
res = 60


cases = [
"/cfs/klemming/projects/snic/kthmech/ldl/coriolis/mixed_20_ref_WE_n60",
"/cfs/klemming/projects/snic/kthmech/ldl/coriolis/mixed_20_UVCor_WE_n60",
# "/cfs/klemming/projects/snic/kthmech/ldl/coriolis/mixed_20_ref_EW_n60",
"/cfs/klemming/projects/snic/kthmech/ldl/coriolis/mixed_20_UVCor_EW_n60",
]


names = [
f"Classic WE",
f"Full WE",
# f"Classic EW",
f"Full EW"
]

img_dir = mother_folder  #name of dir with pictures

if wndir=="WE" or wndir=="both":
    Ug = +10
elif wndir=="EW":
    Ug = -10
theta_0 = 300
h = 15
ny = res*8
T_I = 12000
T_F = 18000
y0_inv = 500 
Ly = 2000
Lx = 5000
y_cut = 1000 ######################################## !
rhoCp = 1
q = 0.05
Q,g = q/rhoCp,9.81    # q = W/m2 ; Q = Km/s  (note: the actual physical heat flux is q = 1.225 * 1004 * Q)
T_E = 600 # (from Linnea's paper)
C,S,G,F = 1,1,1,1
c_i = 0  # TKE scalar :: in TKE sim this is the scalar slot used for TKE equation. In vreman it's the first scalar
c_f = 0
s_i = 225  # passive scalar 1  (cloud in the mixed layer)
s_f = 275
g_i = 510  # passive scalar 2  (cloud above inversion)
g_f = 560
f_i = 0  # passive scalar 3  (constant influx from below)
f_f = 10

# parameters

vars2study = ["u", "uv"]


# get data
T_E_list,  v_star_list,  zi_list  =  [],[],[]
ds_y_list, u_star_list,  vm_list  =  [],[],[]
for c,case in enumerate(cases):
    try:
        ds = xr.open_dataset(f"{case}/data/n_40_17k.nc") ####################################
    except FileNotFoundError:
        try:
            ds = xr.open_dataset(f"{case}/data/n_40.nc") ####################################
        except FileNotFoundError:
            try:
                ds = xr.open_dataset(f"{case}/data/n_60.nc")
            except FileNotFoundError:
                ds = xr.open_dataset(f"{case}/data/n_80.nc")
    ds_y_list.append(ds)
    zi_list.append( 
        xr.open_dataset(case+"/data/z_i.nc").z_i.sel(time=slice(T_I, T_F)).mean(dim="time").values
        )
    T_E_list.append( 
        zi_list[c]/ ((g/theta_0 * q * zi_list[c])**(1/3)) 
        )
    v_star_list.append(
        zi_list[c]/T_E_list[c]
        )
    diagnostics_data = np.loadtxt(cases[c]+"/diagnostics.dat", delimiter=',')[::-1] # loaded bottom up (most recent run)
    start_idx = np.where(diagnostics_data[:, 0] < T_I)[0][0] # find the index of the first time step after the initialisation
    u_star_list.append(
        np.mean(diagnostics_data[:start_idx, 1])
        )
    vm_list.append(
        (u_star_list[c]**3 + 0.25*v_star_list[c]**3)**(1/3)
        )  # Brown et al. 2006

# if len(lats)>1:
#     colors=["firebrick","salmon","black","gray",
#             "darkgreen","limegreen",'blue',"cornflowerblue"]
# else:
#     if lats[0]==20:
#         colors=["black",'gray','darkviolet',"deeppink"]
#     elif lats[0]==45:
#         colors=["blue","cornflowerblue","chocolate","darkorange"]
#     else:
#         colors= ["darkgreen","limegreen","darkred", "lightcoral"]

colors = ["black","gray",#"darkviolet","deeppink",
        #   "green","limegreen","darkred","lightcoral",
          "blue","cornflowerblue","chocolate","darkorange",]
# colors = ["black","red","blue","green","deeppink","orange","chocolate","darkviolet"]


plt.rcParams['axes.prop_cycle'] = plt.cycler(color=colors)
os.makedirs(f'{img_dir}/', exist_ok=True)

#%% postprocessing of vertical variables
from scipy.optimize import fsolve
from scipy.interpolate import interp1d

print('Time-averaged data analysis...')
ncols = len(cases) if len(cases)%2!=0 else len(cases)/2

for v,var in enumerate(vars2study): 
    fig, ax = plt.subplots(1,1)
    for r, ds in enumerate(ds_y_list):       
        ds_y = ds.where(ds['y'] <= y_cut, drop=True)
        y_i = zi_list[r]
        y_t = np.linspace(0, y_cut, ny)  
        if "UVCor_WE" in cases[r]:
            ls = "-"
        elif "UVCor_EW" in cases[r]:
            ls = "--"
        elif  "ref_WE" in cases[r]:
            ls = "dashdot"        
        if var == "u":
            if "WE" in cases[r]:
                # ax.plot(ds_y[var], ds_y["y"],label=fr"$\langle U \rangle$" if r==0 else "_noLegend_",color="tab:blue",ls =ls)
                ax.plot(ds_y["w"], ds_y["y"],label=fr"$\langle V \rangle$" if r==0 else "_noLegend_",color="tab:orange",ls =ls)
            else:
                # ax.plot(-ds_y[var], ds_y["y"],color="tab:blue",ls =ls)
                ax.plot(-ds_y["w"], ds_y["y"],color="tab:orange",ls =ls)
            tmp = xr.open_dataset("/cfs/klemming/projects/snic/kthmech/ldl/coriolis/mixed_20_ref_EW_n60/data/n_60.nc")
            ax.plot(-ds_y["w"], ds_y["y"],color="tab:green",ls ="dotted")
            ax.set_xlabel(fr"$\langle U,V \rangle / U_g$")
            if wndir=="EW" or wndir=="WE":
                ax.axvline(x=Ug,linestyle="dashdot",color="k",linewidth=0.75,alpha=0.85)
            elif wndir=="both":
                # ax.axvline(x=Ug,linestyle="dashdot",color="k",linewidth=0.75,alpha=0.85)
                # ax.axvline(x=-Ug,linestyle="dashdot",color="k",linewidth=0.75,alpha=0.85)
                ax.axvline(x=0, color='k',linestyle='--',alpha=0.75,linewidth=0.85)  
        elif var == "w":
            ax.plot(ds_y[var], ds_y["y"],label=fr"{names[r]}",color=colors[r])
            ax.set_xlabel(fr"$\langle V \rangle$",fontsize=13)
            ax.annotate("$m/s$", xy=(0.9, -0.01), xycoords=('axes fraction', 'axes fraction'),
                        xytext=(5, -20), textcoords='offset points',
                        ha='left', va='top', fontsize=10)
            # countergradient zone:
            vw_func = interp1d(ds_y.y.values, ds_y.vw.values, kind='linear')
            nutotdwdy_func = interp1d(ds_y.y.values, ds_y.nutotdwdy.values, kind='linear')
            vw_zero = fsolve(func=(lambda y: vw_func(y) - nutotdwdy_func(y)), x0=y0_inv*0.8)[0]
            if "WE" in cases[r]:
                bias = 0.1*(1+r)
            else:
                bias = -0.1*(r-1)
            ax.plot([bias,bias],
                    [ds_y.y[np.argmax(np.abs(ds_y.w.values))], vw_zero],
                    color=colors[r],linewidth=0.8)
            ax.scatter([bias,bias],
                    [ds_y.y[np.argmax(np.abs(ds_y.w.values))], vw_zero],
                    color=colors[r], marker='_',linewidth=0.8)
        elif var == "t":
            temp = np.where(y_t <= 500, 300,
                            np.where(y_t <= 550, (300 + (y_t - 500)* 0.08),
                                    (303.96 + (y_t - 550) * 0.003))) 
            # temp[y_t <= 550] = np.nan # for correct plotting of reference line
            ax.plot(temp/theta_0, y_t, linestyle="dashdot",color="k",linewidth=0.75,alpha=0.85)  
            temp = np.where(y_t <= 500, 300,
                            np.where(y_t <= 550, (300 + (y_t - 500)* 0.02),
                                    (301 + (y_t - 550) * 0.003))) 
            ax.plot(temp/theta_0, y_t, linestyle="dashdot",color="k",linewidth=0.75,alpha=0.85)  
            # temp[y_t <= 550] = np.nan # for correct plotting of reference line
            ax.plot(ds_y[var]/theta_0, ds_y["y"],label=fr"{names[r]}",color=colors[r])
            ax.set_xlabel(fr"$\langle T \rangle / T_0$")
        elif var == "c":
            ax.plot(ds_y[var]/C, ds_y["y"],label=fr"{names[r]}",color=colors[r])
            ax.set_xlabel(fr"$\langle C \rangle / C_0$")
        elif var == "s":
            ax.plot(ds_y[var]/S, ds_y["y"],label=fr"{names[r]}",color=colors[r])
            ax.set_xlabel(fr"$\langle S \rangle / S_0$")
        elif var == "g":
            ax.plot(ds_y[var]/G, ds_y["y"],label=fr"{names[r]}",color=colors[r])
            ax.set_xlabel(fr"$\langle G \rangle / G_0$")
        elif var == "f":
            ax.plot(ds_y[var]/F, ds_y["y"],label=fr"{names[r]}",color=colors[r])
            ax.set_xlabel(fr"$\langle F \rangle / F_0$")
        elif var == "tt":
            ax.plot(ds_y[var]/theta_0**2, ds_y["y"],label=fr"{names[r]}",color=colors[r])
            ax.set_xlabel(fr"$\langle {var} \rangle / T_0^2$")
        elif var in ("tu","tv","tw"):
            if var == "tu":  
                ax.plot((ds_y[var]-ds_y["xitotdtdx"]), ds_y["y"],label=fr"{names[r]}",color=colors[r])
                ax.plot(-ds_y["xitotdtdx"], ds_y["y"],linestyle="dashed",color=colors[r])
                ax.set_xlabel(fr"Total $\langle {var} \rangle $")
            elif var == "tv":
                ax.plot((ds_y[var]-ds_y["xitotdtdy"]), ds_y["y"],label=fr"{names[r]}",color=colors[r])
                ax.plot(-ds_y["xitotdtdy"], ds_y["y"],linestyle="dashed",color=colors[r])
                ax.set_xlabel(fr"Total $\langle tw \rangle $")
            elif var == "tw":
                ax.plot((ds_y[var]-ds_y["xitotdtdz"]), ds_y["y"],label=fr"{names[r]}",color=colors[r])
                ax.plot(-ds_y["xitotdtdz"], ds_y["y"],linestyle="dashed",color=colors[r])       
                ax.set_xlabel(fr"Total $\langle tv \rangle$")
        elif var == "cc":
            ax.plot(ds_y[var], ds_y["y"],label=fr"{names[r]}",color=colors[r])
            ax.set_xlabel(fr"$\langle {var} \rangle $")
        elif var in ("cu","cv","cw"):
            if var == "cu":
                ax.plot((ds_y[var]-ds_y["xitotdcdx"]), ds_y["y"],label=fr"{names[r]}",color=colors[r])
                ax.plot(-ds_y["xitotdcdx"], ds_y["y"],linestyle="--",color=colors[r])
                ax.set_xlabel(fr"Total $\langle {var} \rangle$")
            elif var == "cv":
                ax.plot((ds_y[var]-ds_y["xitotdcdy"]), ds_y["y"],label=fr"{names[r]}",color=colors[r])
                ax.plot(-ds_y["xitotdcdy"], ds_y["y"],linestyle="--",color=colors[r])
                ax.set_xlabel(fr"Total $\langle cw \rangle$")
            elif var == "cw":
                ax.plot((ds_y[var]-ds_y["xitotdcdz"]), ds_y["y"],label=fr"{names[r]}",color=colors[r])
                ax.plot(-ds_y["xitotdcdz"], ds_y["y"],linestyle="--",color=colors[r])
                ax.set_xlabel(fr"Total $\langle cv \rangle$")
        elif var == "ss":
            ax.plot(ds_y[var], ds_y["y"],label=fr"{names[r]}",color=colors[r])
            ax.set_xlabel(fr"$\langle {var} \rangle$")
        elif var in ("su","sv","sw"):
            if var == "su":
                ax.plot((ds_y[var]-ds_y["xitotdsdx"]), ds_y["y"],label=fr"{names[r]}",color=colors[r])
                ax.plot(-ds_y["xitotdsdx"], ds_y["y"],linestyle="--",color=colors[r])
                ax.set_xlabel(fr"Total $\langle {var} \rangle$")
            elif var == "sv":
                ax.plot((ds_y[var]-ds_y["xitotdsdy"]), ds_y["y"],label=fr"{names[r]}",color=colors[r])
                ax.plot(-ds_y["xitotdsdy"], ds_y["y"],linestyle="--",color=colors[r])
                ax.set_xlabel(fr"Total $\langle sw \rangle$")
            elif var == "sw":
                ax.plot((ds_y[var]-ds_y["xitotdsdz"]), ds_y["y"],label=fr"{names[r]}",color=colors[r])
                ax.plot(-ds_y["xitotdsdz"], ds_y["y"],linestyle="--",color=colors[r])
                ax.set_xlabel(fr"Total $\langle sv \rangle$")
            ax.annotate(r"$c\cdot m/s$", xy=(0.8, -0.01), xycoords=('axes fraction', 'axes fraction'),
                        xytext=(5, -20), textcoords='offset points',
                        ha='left', va='top', fontsize=10)
        elif var == "gg":
            ax.plot(ds_y[var], ds_y["y"],label=fr"{names[r]}",color=colors[r])
            ax.set_xlabel(fr"$\langle {var} \rangle $")
        elif var in ("gu","gv","gw"):
            if var == "gu":
                ax.plot((ds_y[var]-ds_y["xitotdgdx"]), ds_y["y"],label=fr"{names[r]}",color=colors[r])
                ax.plot(-ds_y["xitotdgdx"], ds_y["y"],linestyle="--",color=colors[r])
                ax.set_xlabel(fr"Total $\langle {var} \rangle$")
            elif var == "gv":
                ax.plot((ds_y[var]-ds_y["xitotdgdy"]), ds_y["y"],label=fr"{names[r]}",color=colors[r])
                ax.plot(-ds_y["xitotdgdy"], ds_y["y"],linestyle="--",color=colors[r])
                ax.set_xlabel(fr"Total $\langle gw \rangle$")
            elif var == "gw":
                ax.plot((ds_y[var]-ds_y["xitotdgdz"])*1000, ds_y["y"],label=fr"{names[r]}",color=colors[r])
                # ax.plot(-ds_y["xitotdgdz"], ds_y["y"],linestyle="--",color=colors[r])
                ax.set_xlabel(fr"Total $\langle gv \rangle$",fontsize=13)
            ax.annotate(r"1e-3 $c\cdot m/s$", xy=(0.8, -0.01), xycoords=('axes fraction', 'axes fraction'),
                        xytext=(5, -20), textcoords='offset points',
                        ha='left', va='top', fontsize=10)
        elif var == "ff":
            ax.plot(ds_y[var], ds_y["y"],label=fr"{names[r]}",color=colors[r])
            ax.set_xlabel(fr"$\langle {var} \rangle $")
        elif var in ("fu","fv","fw"):
            if var == "fu":
                ax.plot((ds_y[var]-ds_y["xitotdfdx"]), ds_y["y"],label=fr"{names[r]}",color=colors[r])
                ax.plot(-ds_y["xitotdfdx"], ds_y["y"],linestyle="--",color=colors[r])
                ax.set_xlabel(fr"Total $\langle {var} \rangle$")
            elif var == "fv":
                ax.plot((ds_y[var]-ds_y["xitotdfdy"]), ds_y["y"],label=fr"{names[r]}",color=colors[r])
                ax.plot(-ds_y["xitotdfdy"], ds_y["y"],linestyle="--",color=colors[r])
                ax.set_xlabel(fr"Total $\langle fw \rangle$")
            elif var == "fw":
                ax.plot((ds_y[var]-ds_y["xitotdfdz"])*100, ds_y["y"],label=fr"{names[r]}",color=colors[r])
                # ax.plot(-ds_y["xitotdfdz"], ds_y["y"],linestyle="--",color=colors[r])
                ax.set_xlabel(fr"Total $\langle fv \rangle$",fontsize=13)
            ax.annotate(r"1e-2 $c\cdot m/s$", xy=(0.8, -0.01), xycoords=('axes fraction', 'axes fraction'),
                        xytext=(5, -20), textcoords='offset points',
                        ha='left', va='top', fontsize=10)
        elif var == "ccc":
            ax.plot(ds_y[var]/(ds_y["cc"]**(3/2)), ds_y["y"], label=fr"{names[r]}",color=colors[r])
            ax.set_xlabel(fr"$\langle {var} \rangle / \langle cc \rangle ^{{3/2}}$")
        elif var == "sss":
            ax.plot(ds_y[var]/(ds_y["ss"]**(3/2)), ds_y["y"], label=fr"{names[r]}",color=colors[r])
            ax.set_xlabel(fr"$\langle {var} \rangle / \langle ss \rangle ^{{3/2}}$")
        elif var == "ggg":
            ax.plot(ds_y[var]/(ds_y["gg"]**(3/2)), ds_y["y"], label=fr"{names[r]}",color=colors[r])
            ax.set_xlabel(fr"$\langle {var} \rangle / \langle gg \rangle ^{{3/2}}$")
        elif var == "fff":
            ax.plot(ds_y[var]/(ds_y["ff"]**(3/2)), ds_y["y"], label=fr"{names[r]}",color=colors[r])
            ax.set_xlabel(fr"$\langle {var} \rangle / \langle ff \rangle ^{{3/2}}$")
        elif var == "ttt":
            ax.plot(ds_y[var]/(ds_y["tt"]**(3/2)), ds_y["y"], label=fr"{names[r]}",color=colors[r])
            ax.set_xlabel(fr"$\langle {var} \rangle / \langle tt \rangle ^{{3/2}}$")
        elif var == "vv":
            ax.plot((ds_y[var]-ds_y["nutotdvdy"]), ds_y["y"],label=fr"{names[r]}",color=colors[r])
            ax.plot(-ds_y["nutotdvdy"], ds_y["y"],color=colors[r],linestyle="dashed")
            ax.set_xlabel(fr"Total $\langle ww \rangle$")
        elif var == "ww":
            ax.plot((ds_y[var]-ds_y["nutotdwdz"]), ds_y["y"],label=fr"{names[r]}",color=colors[r])
            ax.plot(-ds_y["nutotdwdz"], ds_y["y"],color=colors[r],linestyle="dashed")
            ax.set_xlabel(fr"Total $\langle vv \rangle$")
        elif var == "vvv":
            ax.plot(ds_y[var]/(ds_y["vv"]**(3/2)), ds_y["y"], label=fr"{names[r]}",color=colors[r])
            ax.set_xlabel(fr"$\langle www \rangle / \langle ww \rangle ^{{3/2}}$")
        elif var == "uv":
            if "WE" in cases[r]:
                ax.plot((ds_y[var]-ds_y["nutotdudy"]), ds_y["y"],label=fr"$\langle uw \rangle$" if r==0 else "_noLegend_",color="tab:blue",ls =ls)
            else:
                ax.plot(-(ds_y[var]-ds_y["nutotdudy"]), ds_y["y"],label=fr"$\langle uw \rangle$" if r==0 else "_noLegend_",color="tab:blue",ls =ls)
            ax.plot((ds_y["vv"]-ds_y["nutotdvdy"]), ds_y["y"],label=fr"$\langle ww \rangle$" if r==0 else "_noLegend_",color="tab:orange",ls =ls)
            ax.plot(-(tmp[var]-tmp["nutotdudy"]), tmp["y"],color="tab:green",ls ="dotted")
            ax.plot(-(tmp["vv"]-tmp["nutotdvdy"]), tmp["y"],color="tab:green",ls ="dotted")
            # ax.plot(-ds_y["nutotdudy"], ds_y["y"],color=colors[r],linestyle="dashed")
            ax.set_xlabel(fr"Total $\langle uw,ww \rangle $")
        elif var == "uw":
            ax.plot((ds_y[var]-ds_y["nutotdudz"])*10, ds_y["y"],label=fr"{names[r]}",color=colors[r])
            # ax.plot(-ds_y["nutotdudz"], ds_y["y"],color=colors[r],linestyle="dashed")
            ax.annotate(r"1e-1 $m^2/s^2$", xy=(0.8, -0.01), xycoords=('axes fraction', 'axes fraction'),
                        xytext=(5, -20), textcoords='offset points',
                        ha='left', va='top', fontsize=10)
            ax.set_xlabel(fr"Total $\langle uv \rangle$",fontsize=13)
        elif var == "vw": 
            ax.plot((ds_y[var]-ds_y["nutotdwdy"]), ds_y["y"],label=fr"{names[r]}",color=colors[r])
            ax.plot(-ds_y["nutotdwdy"], ds_y["y"],color=colors[r],linestyle="dashed")
            ax.set_xlabel(fr"Total $\langle vw \rangle$")
        elif var == "uu":
            ax.plot((ds_y[var]-ds_y["nutotdudx"]), ds_y["y"],label=fr"{names[r]}",color=colors[r])
            ax.plot(-ds_y["nutotdudx"], ds_y["y"],color=colors[r],linestyle="dashed")
            ax.set_xlabel(fr"Total $\langle uu \rangle$")
        elif var == "dtdy":
            ax.plot(ds_y[var], ds_y["y"],label=fr"{names[r]}",color=colors[r])
            ax.set_xlabel(fr"$\langle dT/dz \rangle$")
        elif var == "dsdy":
            ax.plot(ds_y[var], ds_y["y"],label=fr"{names[r]}",color=colors[r])
            ax.set_xlabel(fr"$\langle dS/dz \rangle$")
        elif var == "dgdy":
            ax.plot(ds_y[var], ds_y["y"],label=fr"{names[r]}",color=colors[r])
            ax.set_xlabel(fr"$\langle dG/dz \rangle$")
        elif var == "dfdy":
            ax.plot(ds_y[var], ds_y["y"],label=fr"{names[r]}",color=colors[r])
            ax.set_xlabel(fr"$\langle dF/dz \rangle$")
        ax.set_ylabel(r"$z$",fontsize=13)
        ax.axhline(y=y_i, color="black",linestyle='dotted',alpha=0.75,linewidth=0.85) 
        ax.axhline(y=y0_inv,color="k",linestyle='dotted',alpha=0.65,linewidth=0.75)
        if var!="t" and var!="u":
            ax.axvline(x=0, color='k',linestyle='--',alpha=0.75,linewidth=0.85)  
        ax.set_ylim(top = y_cut,bottom=0)
        ax.ticklabel_format(axis="x",style="scientific",scilimits=(0,0))
        ax.grid(True)
        ax.annotate(r"$m$", xy=(0, .95), xycoords=('axes fraction', 'axes fraction'),
            xytext=(-40, 5), textcoords='offset points',
            ha='right', va='bottom', fontsize=10)
        if var in ["t","uv","cu","su","tw"]:
            ax.legend(prop={'size': 10},ncol=ncols,loc="upper left") 
        elif var == "tt":
            ax.legend(prop={'size': 10},ncol=ncols,loc="lower left") 
        elif var == "u":
            ax.legend(prop={'size': 10},ncols=2,loc="upper left")
        else:
            ax.legend(prop={'size': 10},ncol=ncols,loc="upper left") 
        if "c" in var:
            ax.axhspan(c_i, c_f, color='grey',alpha = 0.13)
        if "s" in var:
            ax.axhspan(s_i, s_f, color='grey',alpha = 0.13)
        if "f" in var:
            ax.axhspan(f_i, f_f, color='grey',alpha = 0.13)
        if "g" in var:
            ax.axhspan(g_i, g_f, color='grey',alpha = 0.13)
        if len(lats)>1:
            plt.suptitle(fr"$z$-variation for {T_I}-{T_F} s ({wndir})",fontsize=15)
        else:
            plt.suptitle(fr"$z$-variation for {T_I}-{T_F} s ($\phi = {lats[0]}$) WE vs EW",fontsize=15)
    plt.gcf().savefig(f'{img_dir}/{var}_avg_y.pdf')  # NEK CONVENTION (i.e. "v" is vertical velocity)
                                                       # Be careful because the plot legends are instead 
                                                       # with meteorology convention (i.e. "w" is vertical)


# %% wind turning
omega = 7.27e-5

fig,ax = plt.subplots(1,1)
if len(lats)>1:
    fig.suptitle(f"Wind turning ({wndir})",fontsize=15)
else:
    fig.suptitle(f"Normalised wind turning  ($\phi = {lats[0]}$) WE vs EW",fontsize=15)
for c,ds in enumerate(ds_y_list):
    ds_y = ds.where(ds['y'] <= y_cut, drop=True)
    y_i = zi_list[c]
    ax.axhline(y=y_i, linestyle='dotted',linewidth=0.85,color="black") 
    wind_dir = (np.arctan2(ds_y["u"], ds_y["w"]) * 180 / np.pi) % 360 
    ax.plot(wind_dir-90 if c<2 else 360-wind_dir-90,ds_y["y"],label=fr"{names[c]}")
ax.axhline(y=Ly/(res),linewidth=0.75,color="k") # first element height
ax.axvline(x=0, color='k',linestyle='--',alpha=0.75,linewidth=0.85)  
ax.legend(ncols=2,prop={'size': 10},loc="upper left")
ax.grid(True)
ax.set_xlim(left=-20,right=20)
ax.set_ylim(top=1000,bottom=0)
ax.set_xlabel(r"Wind direction",fontsize=12)
ax.annotate(r"deg", xy=(0.95, 0), xycoords=('axes fraction', 'axes fraction'),
                        xytext=(5, -20), textcoords='offset points',
                        ha='left', va='top', fontsize=10)
ax.set_ylabel(r"$z$",fontsize=12)
ax.annotate(r"$m$", xy=(0, .92), xycoords=('axes fraction', 'axes fraction'),
            xytext=(-40, 5), textcoords='offset points',
            ha='right', va='bottom', fontsize=10)
plt.gcf().savefig(f'{img_dir}/wind_turn.pdf')


# fig,ax = plt.subplots(1,1,sharey=True)
# if len(lats)>1:
#     fig.suptitle(f"Wind turning per metre ({wndir})")
# else:
#     fig.suptitle(f"Wind turning per metre ($\phi = {lats[0]}$) WE vs EW")
# max_wd1,max_wd2 = 0,0
# for c,ds in enumerate(ds_y_list):
#     ds_y = ds.where(ds['y'] <= y_cut, drop=True)
#     wind_dir = (np.arctan2(ds_y["u"], ds_y["w"]) * 180 / np.pi) % 360
#     wind_delta = np.array( [((wind_dir[w]-wind_dir[w-1])/(ds_y["y"][w]-ds_y["y"][w-1])).values 
#                             for w in range(1,len(wind_dir))] )
#     if max(wind_delta[20:]) > max_wd1 and max(wind_delta[20:]) < 100:
#         max_wd1 = max(wind_delta[20:])
#     if wind_delta[1] > max_wd2:
#         max_wd2 = wind_delta[1]
#     ax.plot(  wind_delta[~np.isnan(wind_delta)][1:],
#                np.unique((ds_y["y"].values))[:len(wind_delta[~np.isnan(wind_delta)][1:])], label=fr"{names[c]}" )
#     ax.axhline(y=zi_list[c], linestyle='-.',linewidth=0.85,color=colors[c]) 
# ax.legend(loc="upper right",ncols=2)
# ax.axhline(y=Ly/(res),linewidth=0.75,color="k") # first element height
# fig.supxlabel(r"Direction change per metre [deg/m]")
# ax.set_ylabel(r"$z$ [m]")
# plt.tight_layout()
# plt.gcf().savefig(f'{img_dir}/wind_turn_2.png')

    
#%% 2D hodograph

fig,ax = plt.subplots(1,1,figsize=(8,5))
# sc = ax.scatter(ds0_y.u, ds0_y.w, c=ds0_y.y, cmap='viridis')
for d,ds in enumerate(ds_y_list):
    y_i = zi_list[d]
    ds_SL = ds.where(ds.y<=0.1*y_i)
    ds_ML = ds.where(ds.y>0.1*y_i)
    ax.plot(ds_SL.u.values,ds_SL.w.values, linestyle="dashed",color=colors[d])  # Plot the wind curve
    ax.plot(ds_ML.u.values,ds_ML.w.values, label=fr"{names[d]}", color=colors[d])  # Plot the wind curve
# cbar = plt.colorbar(sc, ax=ax)
# cbar.set_label(r'$z$ [m]')
ax.set_xlabel(r'$u$ [m/s]')
ax.set_ylabel(r'$v$ [m/s]')
if Ug < 0:
    plt.gca().invert_yaxis()
ax.axvline(x=Ug,color="k",linestyle="--",linewidth=0.8)
ax.axvline(x=Ug,color="k",linestyle="--",linewidth=0.8)
ax.axvline(x=0,color="k",linestyle="--",linewidth=0.8)
ax.axhline(y=0,color="k",linestyle="--",linewidth=0.8)
if len(lats)>1:
    ax.set_title(f'2D Hodograph ({wndir})')
else:
    ax.set_title(f'2D Hodograph ($\phi = {lats[0]}$) WE vs EW')
# ideal Ekman spiral:
# nu = 0.5  # Eddy viscosity (m^2/s) (turbulent,estimation)
# delta = np.sqrt(2 * nu / fcor)  # Ekman layer depth scale (m)
# ax.plot(Ug * (1-np.exp(-ds.y / delta) * np.cos(ds.y / delta)) if Ug<0 else Ug * (np.exp(-ds.y / delta) * np.cos(ds.y / delta)),
#         Ug * np.exp(-ds.y / delta) * np.sin(ds.y / delta), 
#         "k--",linewidth=0.7 )
ax.legend()
plt.gcf().savefig(f'{img_dir}/hodograph.png')


#%%
# 3D wind direction
fig,ax = plt.subplots(1,1,figsize=(14, 10),subplot_kw={'projection': "3d"})
for d,ds in enumerate(ds_y_list):
    ds = ds.where(ds['y'] <= y_cut, drop=True)
    ax.plot(ds.u.values[ds.y.values >= Ly/res],
            ds.w.values[ds.y.values >= Ly/res],
            ds.y.values[ds.y.values >= Ly/res],
            label=fr"{names[d]}", color=colors[d])  # Plot the wind curve
ax.set_xlabel(r'$u$ [m/s]')
ax.set_ylabel(r'$v$ [m/s]',labelpad=2)
ax.set_zlabel(r'$z$ [m]')
ax.set_zlim(top=900,bottom=0)
if len(lats)>1:
    ax.set_title(f'3D wind turning ({wndir})')
else:
    ax.set_title(f'3D wind turning ($\phi = {lats[0]}$) WE vs EW')
ax.legend()
ax.view_init(elev=10, azim=-100)  # Adjust view for clarity
plt.tight_layout()
plt.gcf().savefig(f'{img_dir}/3D_wind_dir.png')


#%% Diffusivity comparison 

# Gaussian smoothing
from scipy.ndimage import gaussian_filter
sigma = 2.5  # Standard deviation for the Gaussian kernel

fig,axs = plt.subplots(2,1,sharey=True,figsize=(6,9))
axs = axs.flatten()
if len(lats)>1:
    plt.suptitle(fr"Eddy diffusivities ({wndir})"+"\n"+"Gaussian filtering")
else:
    plt.suptitle(fr"Eddy diffusivities ($\phi = {lats[0]}$) WE vs EW"+"\n"+"Gaussian filtering")
vars = ["nutot","xitot"]
titles = ["$K_m$","$K_h$"]  # nutot*rho = K_m, but rho = 1

for v,var in enumerate(vars):
    for d,ds in enumerate(ds_y_list):
        y_i = zi_list[d]
        axs[v].axhline(y=y_i, linestyle="--", color=colors[d],linewidth=0.8)
        axs[v].plot(gaussian_filter(ds[var], sigma=sigma),ds["y"],label=names[d],color=colors[d])
        axs[v].set_xlabel(fr"{titles[v]}")
        axs[v].axvline(x=0,linestyle="--",color="k",linewidth=0.7)
        axs[v].set_ylabel(r"$z$ [m]")
        axs[v].grid(True)
        axs[v].set_ylim(top = y_cut)
axs[0].legend()
plt.tight_layout()
plt.gcf().savefig(f'{img_dir}/diffusivities.png')


#%% log zoom

fig,axs = plt.subplots(2,1,sharey=True,figsize=(7,10))
axs = axs.flatten()
if len(lats)>1:
    plt.suptitle(fr"Eddy diffusivities ({wndir})"+"\n"+"Gaussian filtering")
else:
    plt.suptitle(fr"Eddy diffusivities ($\phi = {lats[0]}$) WE vs EW"+"\n"+"Gaussian filtering")
vars = ["nutot","xitot"]
titles = ["$K_m$","$K_h$"]  # nutot*rho = K_m, but rho = 1

for v,var in enumerate(vars):
    for d,ds in enumerate(ds_y_list):
        y_i = zi_list[r]
        axs[v].semilogy(gaussian_filter(ds[var], sigma=sigma),ds["y"],label=names[d],color=colors[d])
        axs[v].axhline(y=y_i, linestyle="--", color=colors[d],linewidth=0.8)
    axs[v].set_title(fr"{titles[v]}")
    axs[v].axvline(x=0,linestyle="--",linewidth=0.7,color="k")
    axs[v].axhline(y=h, linestyle="--", color="k",linewidth=0.8)
    axs[v].axhline(y=Ly/res, linestyle="--", color="k",linewidth=0.8)
    axs[v].grid(True,which="both",alpha=0.4)
    axs[v].set_ylabel(r"$z$ [m]")
    axs[v].set_ylim(top = y_cut)
    axs[v].text([0.2,0.6][v], h+1, "Sampling height", color="black", fontsize=11)
    axs[v].text([0.2,0.6][v], Ly/res+1, "First element", color="black", fontsize=11)
    axs[v].text([0.2,0.6][v], y_i+20, r"$z_i$", color="black", fontsize=11)
axs[0].legend()
plt.tight_layout()
plt.gcf().savefig(f'{img_dir}/diffusivities_log.png')

#%% diagnosed vs modelled eddy viscosity

# uw = -Ku dudz
# vw = -Kv dvdz
# in our model Ku = Kv

fig,axs = plt.subplots(4,3,figsize=(15,18))  
axs = axs.flatten()
fig.suptitle(f"Diagnosed eddy viscosities ($\phi = {lats[0]}$) WE vs EW")
for d, ds in enumerate(ds_y_list):       
    y_i = zi_list[d]
    ds = ds.where(ds.y<=y_i*1.2, drop=True)
    dudy = ds.nutotdudy / ds.nutot 
    dwdy = ds.nutotdwdy / ds.nutot 
    uv = ds.uv-ds.nutotdudy
    vw = ds.vw-ds.nutotdwdy
    Ku = -uv / dudy
    Kv = -vw / dwdy   # Nek convention for variables
    Kv[np.where(np.diff(np.sign(Kv)))[0]] = np.nan  # preproc to take out horizontal lines in plots
    dTdy = ds.xitotdtdy / ds.xitot 
    dFdy = ds.xitotdfdy / ds.xitot 
    tv = ds.tv-ds.xitotdtdy
    fv = ds.fv-ds.xitotdfdy
    Kh = -tv / dTdy
    Kf = -fv / dFdy   # Nek convention for variables
    Kh[np.where(np.diff(np.sign(Kh)))[0]] = np.nan  # preproc to take out horizontal lines in plots
    dSdy = ds.xitotdsdy / ds.xitot 
    dGdy = ds.xitotdgdy / ds.xitot 
    sv = ds.sv-ds.xitotdsdy
    gv = ds.gv-ds.xitotdgdy
    Ks = -sv / dSdy
    Kg = -gv / dGdy   # Nek convention for variables
    wm = vm_list[d]

    axs[0].plot(Ku/y_i*wm,ds.y,color=colors[d],label=names[d])
    axs[0].set_title(fr"$K_u/w_mz_i$")
    axs[0].set_xlim(left=-0.5, right=+0.5)
    axs[0].axhline(y=y_i, linestyle='-.',alpha=0.75,linewidth=0.85,color=colors[d])
    axs[1].plot(Kv/y_i*wm,ds.y,color=colors[d],label=names[d])
    axs[1].set_title(fr"$K_v/w_mz_i$")
    axs[1].legend(ncols=2,loc="upper center")
    axs[1].set_xlim(left=-2, right=+2)
    axs[1].axhline(y=y_i, linestyle='-.',alpha=0.75,linewidth=0.85,color=colors[d])
    axs[2].plot(Kh,ds.y,color=colors[d],label=names[d])
    axs[2].set_title(fr"$K_h/w_mz_i$")
    axs[2].set_xlim(left=-100, right=+200)
    # axs[2].axvline(x=1,linestyle="-.",linewidth=0.8,color="k")
    axs[2].axhline(y=y_i, linestyle='-.',alpha=0.75,linewidth=0.85,color=colors[d])

    axs[0+3].plot(Ks/y_i*wm,ds.y,color=colors[d])
    axs[0+3].set_title(fr"$K_s/w_mz_i$")
    axs[0+3].axhline(y=y_i, linestyle='-.',alpha=0.75,linewidth=0.85,color=colors[d])
    # axs[0+3].set_xlim(left=-0.18, right=+0.18)
    axs[1+3].plot(Kg/y_i*wm,ds.y,color=colors[d])
    axs[1+3].set_title(fr"$K_g/w_mz_i$")
    axs[1+3].set_xlim(left=-0.4, right=+0.4)
    axs[1+3].axhline(y=y_i, linestyle='-.',alpha=0.75,linewidth=0.85,color=colors[d])
    axs[2+3].plot(Kf/y_i*wm,ds.y,color=colors[d])
    axs[2+3].set_title(fr"$K_f/w_mz_i$")
    # axs[2+3].set_xlim(left=-0.4, right=+0.4)
    axs[2+3].axhline(y=y_i, linestyle='-.',alpha=0.75,linewidth=0.85,color=colors[d])

    axs[0+3*2].plot(Ks/Ku,ds.y,color=colors[d])
    axs[0+3*2].plot(Ks/Kv,ds.y,color=colors[d],linestyle="--")
    Ku_line = Line2D([0], [0], color='black')
    Kv_line = Line2D([0], [0], color='black', linestyle='--')
    axs[0+3*2].legend([Ku_line, Kv_line], ['Ku', 'Kv'])
    axs[0+3*2].set_title(fr"$Sc_s$")
    axs[0+3*2].set_xlim(left=-7, right=+7)
    axs[0+3*2].axhline(y=y_i, linestyle='-.',alpha=0.75,linewidth=0.85,color=colors[d])
    axs[1+3*2].plot(Kg/Ku,ds.y,color=colors[d])
    axs[1+3*2].plot(Kg/Kv,ds.y,color=colors[d],linestyle="--")
    axs[1+3*2].set_title(fr"$Sc_g$")
    axs[1+3*2].set_xlim(left=-7, right=+7)
    axs[1+3*2].axhline(y=y_i, linestyle='-.',alpha=0.75,linewidth=0.85,color=colors[d])
    axs[2+3*2].plot(Kf/Ku,ds.y,color=colors[d])
    axs[2+3*2].plot(Kf/Kv,ds.y,color=colors[d],linestyle="--")
    axs[2+3*2].set_title(fr"$Sc_f$")
    axs[2+3*2].set_xlim(left=-7, right=+7)
    axs[2+3*2].axhline(y=y_i, linestyle='-.',alpha=0.75,linewidth=0.85,color=colors[d])

    axs[0+3*3].plot(Kv/Ku,ds.y,color=colors[d])
    axs[0+3*3].set_title(fr"$K_v/K_u$")
    axs[0+3*3].axvline(x=1,linestyle="-.",linewidth=0.8,color="k")
    axs[0+3*3].set_xlim(left=-7, right=+7)
    axs[0+3*3].axhline(y=y_i, linestyle='-.',alpha=0.75,linewidth=0.85,color=colors[d])
    axs[1+3*3].plot(Kh/Kf,ds.y,color=colors[d])
    axs[1+3*3].axvline(x=1,linestyle="-.",linewidth=0.8,color="k")
    axs[1+3*3].set_title(fr"$K_h/K_f$")
    axs[1+3*3].set_xlim(left=-7, right=+7)
    axs[1+3*3].axhline(y=y_i, linestyle='-.',alpha=0.75,linewidth=0.85,color=colors[d])
    axs[2+3*3].plot(Ku/Kh,ds.y,color=colors[d])
    axs[2+3*3].plot(Kv/Kh,ds.y,color=colors[d],linestyle="--")
    axs[2+3*3].set_title(fr"$Pr_T$")
    axs[2+3*3].set_xlim(left=-7, right=+7)
    axs[2+3*3].axvline(x=1,linestyle="-.",linewidth=0.8,color="k")
    axs[2+3*3].axhline(y=y_i, linestyle='-.',alpha=0.75,linewidth=0.85,color=colors[d])

for i in range(len(axs)):
    if i%3 == 0:
        axs[i].set_ylabel(r"$z$ [m]")
    else:
        axs[i].set_yticklabels([])
    axs[i].axvline(x=0,linewidth=0.8,linestyle="dashed",color="k")
    axs[i].axhline(y=y0_inv,color="k",linestyle='dotted',alpha=0.65,linewidth=0.75)
plt.tight_layout()
plt.gcf().savefig(f'{img_dir}/diag_visc.png')

#%% turbulent kinetic energy 

fig = plt.figure(figsize=(11,9)) 
gs = GridSpec(nrows=2, ncols=3, figure=fig)
ax0 = fig.add_subplot(gs[:,0])
ax1 = fig.add_subplot(gs[0,1])
ax2 = fig.add_subplot(gs[0,2])
ax3 = fig.add_subplot(gs[1,1])
ax4 = fig.add_subplot(gs[1,2])

plt.suptitle(f"TKE budgets ($\phi = {lats[0]}$) WE vs EW")
ax0.set_title("Total TKE",weight="bold")
ax1.set_title("Shear budget")
ax2.set_title("Buoyancy budget")
ax3.set_title("Transport")
ax4.set_title("Dissipation")
ax0.set_ylabel(r"$z$ [m]")
ax3.set_ylabel(r"$z$ [m]")
for d,ds in enumerate(ds_y_list):
    ds = ds.where(ds['y'] <= y_cut, drop=True)
    # total TKE
    tot_tke = 0.5 * (
        (ds.uu-ds.nutotdudx) **2 + 
        (ds.vv-ds.nutotdvdy) **2 + 
        (ds.ww-ds.nutotdwdz) **2
        )
    ax0.plot(tot_tke,ds.y,label=names[d],color=colors[d])
    # shear component
    shear_tke = (
        -(ds.uv - ds.nutotdudy) * (ds.nutotdudy/ds.nutot) +
        -(ds.vw - ds.nutotdwdy) * (ds.nutotdwdy/ds.nutot)
        )
    ax1.plot(shear_tke,ds.y,label=names[d],color=colors[d])
    # buoyancy component
    buoy_tke = g/ds.t * (
        ds.tv - ds.xitotdtdy
        )
    ax2.plot(buoy_tke,ds.y,label=names[d],color=colors[d])
    # dissipation
    eps = -0.5*ds.nutot * (
        ds.e11 + ds.e22 + ds.e33 + 
        2*(ds.e12 + ds.e13 + ds.e23)
        )
    ax4.plot(eps,ds.y,label=names[d],color=colors[d])
    # transport
    trans = (
        eps - shear_tke - buoy_tke    # assuming stationarity (i.e. dkdt = 0)
        )
    ax3.plot(trans,ds.y,label=names[d],color=colors[d])

ax0.legend(loc="upper right",ncols=2,prop={"size":8})
for ax in [ax0,ax1,ax2,ax3,ax4]:
    ax.axvline(x=0,linestyle="--",color="k",linewidth=0.8)
    ax.axhline(y=y0_inv,color="k",linestyle='dotted',alpha=0.65,linewidth=0.75)
    ax.grid(True)
plt.tight_layout()
plt.gcf().savefig(f'{img_dir}/tke_budgets.png')


# %% momentum fluxes

fig,axs = plt.subplots(2,3,sharey=True,figsize=(13,11))
axs = axs.flatten()
plt.suptitle(f"Momentum fluxes ({wndir})")
if len(lats)>1:
    plt.suptitle(f"Momentum fluxes ({wndir})")
else:
    plt.suptitle(f"Momentum fluxes ($\phi = {lats[0]}$) WE vs EW")

vars = ["uu","ww","vv","uw","uv","vw"]
vars_sgs = ["nutotdudx","nutotdwdz","nutotdvdy","nutotdudz","nutotdudy","nutotdvdz"]

titles = ["$uu$","$vv$","$ww$","$uv$","$uw$","$vw$"]

for j,ds in enumerate(ds_y_list):
    y_i = zi_list[j]
    for i,var in enumerate(vars):
        axs[i].plot(ds[var]-ds[vars_sgs[i]],ds["y"],label=f"{names[j]}",color=colors[j])  # total
        axs[i].plot(-ds[vars_sgs[i]], ds["y"],color=colors[j],linestyle="dashed")  # subgrid
        axs[i].set_title(fr"{titles[i]}")
        axs[i].axvline(x=0,linestyle="--",color="k",linewidth=0.85,alpha=0.75)
        axs[i].axhline(y=y_i, linestyle="--", color=colors[j],linewidth=0.85,alpha=0.75)
        axs[i].set_ylim(top = y_cut)
        axs[i].axhline(y=y0_inv,color="k",linestyle='dotted',alpha=0.65,linewidth=0.75)
axs[0].legend(ncols=2,loc="upper right")
total_line = Line2D([0], [0], color='black')
subgrid_line = Line2D([0], [0], color='black', linestyle='--')
axs[1].legend([total_line, subgrid_line], ['Total', 'SGS'],prop={'size': 6},ncol=2,loc="upper right")
axs[0].set_ylabel("z")
axs[3].set_ylabel("z")
plt.tight_layout()
plt.gcf().savefig(f'{img_dir}/mom_fluxes.png')

#%% departure from isotropy (WIP)

def b_ij(u_ij:str,ds):
    if u_ij[0] == u_ij[1]:
        u_ij = ds[u_ij]
        return u_ij / (ds.uu+ds.vv+ds.ww) - 1/3
    else:
        u_ij = ds[u_ij]
        return u_ij / (ds.uu+ds.vv+ds.ww)

fig,axs = plt.subplots(1,3,sharey=True,figsize=(10,4))
fig.suptitle("Departure from isotropy")
for v,var in enumerate(["uw","vw","ww"]):
    for d,ds in enumerate(ds_y_list):
        ds = ds.where(ds['y'] <= y_cut, drop=True)
        dep = b_ij(var,ds)
        y_i = zi_list[r]
        axs[v].axhline(y=y_i, linestyle='-.',linewidth=0.8,color=colors[d]) 
        axs[v].plot(dep,ds.y,color=colors[d],label=names[d])
        axs[v].axvline(x=0,linestyle='--',alpha=0.65,linewidth=0.75,color="k")
        axs[v].grid(True)
        axs[v].set_xlabel(["uv","vw","vv"][v])
        axs[v].set_xlim(left=-1/3,right=+1/3)
        axs[v].set_ylim(top=y_cut)
axs[0].set_ylabel(r"$z$ [m]")
axs[1].legend(ncols=2,loc="upper center",prop={'size': 6})
plt.gcf().savefig(f'{img_dir}/dep_iso.png')


#%% integrated stress in the domain

print("Large scale analysis")

# functions 
def rel_diff(old,new,dx):
    return (np.trapz(new - old, dx) / np.abs(np.trapz(old, dx))) * 100

def compute_stress_mat(ds_ref,ds_V): 
    return [
        [
            rel_diff(ds_ref["uu"] - ds_ref["nutotdudx"], ds_V["uu"] - ds_V["nutotdudx"], ds_ref.y),  # first row
            rel_diff(ds_ref["uw"] - ds_ref["nutotdudz"], ds_V["uw"] - ds_V["nutotdudz"], ds_ref.y),
            rel_diff(ds_ref["uv"] - ds_ref["nutotdudy"], ds_V["uv"] - ds_V["nutotdudy"], ds_ref.y)
        ],
        [
            rel_diff(ds_ref["uw"] - ds_ref["nutotdudz"], ds_V["uw"] - ds_V["nutotdudz"], ds_ref.y),  # second row
            rel_diff(ds_ref["ww"] - ds_ref["nutotdwdz"], ds_V["ww"] - ds_V["nutotdwdz"], ds_ref.y),
            rel_diff(ds_ref["vw"] - ds_ref["nutotdwdy"], ds_V["vw"] - ds_V["nutotdwdy"], ds_ref.y)
        ],
        [
            rel_diff(ds_ref["uv"] - ds_ref["nutotdudy"], ds_V["uv"] - ds_V["nutotdudy"], ds_ref.y),  # third row
            rel_diff(ds_ref["vw"] - ds_ref["nutotdwdy"], ds_V["vw"] - ds_V["nutotdwdy"], ds_ref.y),
            rel_diff(ds_ref["vv"] - ds_ref["nutotdvdy"], ds_V["vv"] - ds_V["nutotdvdy"], ds_ref.y)
        ]
    ]

def compute_scal_mat(ds_ref,ds_V): 
    return [
        [
            rel_diff(ds_ref["tu"] - ds_ref["xitotdtdx"], ds_V["tu"] - ds_V["xitotdtdx"], ds_ref.y),  # first row
            rel_diff(ds_ref["tw"] - ds_ref["xitotdtdz"], ds_V["tw"] - ds_V["xitotdtdz"], ds_ref.y),
            rel_diff(ds_ref["tv"] - ds_ref["xitotdtdy"], ds_V["tv"] - ds_V["xitotdtdy"], ds_ref.y)
        ],
        [
            rel_diff(ds_ref["su"] - ds_ref["xitotdsdx"], ds_V["su"] - ds_V["xitotdsdx"], ds_ref.y),  # second row
            rel_diff(ds_ref["sw"] - ds_ref["xitotdsdz"], ds_V["sw"] - ds_V["xitotdsdz"], ds_ref.y),
            rel_diff(ds_ref["sv"] - ds_ref["xitotdsdy"], ds_V["sv"] - ds_V["xitotdsdy"], ds_ref.y)
        ],
        [
            rel_diff(ds_ref["gu"] - ds_ref["xitotdgdx"], ds_V["gu"] - ds_V["xitotdgdx"], ds_ref.y),  # third row
            rel_diff(ds_ref["gw"] - ds_ref["xitotdgdz"], ds_V["gw"] - ds_V["xitotdgdz"], ds_ref.y),
            rel_diff(ds_ref["gv"] - ds_ref["xitotdgdy"], ds_V["gv"] - ds_V["xitotdgdy"], ds_ref.y)
        ],
        [
            rel_diff(ds_ref["fu"] - ds_ref["xitotdfdx"], ds_V["fu"] - ds_V["xitotdfdx"], ds_ref.y),  # fourth row
            rel_diff(ds_ref["fw"] - ds_ref["xitotdfdz"], ds_V["fw"] - ds_V["xitotdfdz"], ds_ref.y),
            rel_diff(ds_ref["fv"] - ds_ref["xitotdfdy"], ds_V["fv"] - ds_V["xitotdfdy"], ds_ref.y)
        ]
    ]

def plot_flux_matrix(ax, matrix, scalar=0):
    levels = np.linspace(-100, 100, 21)  # percentage difference
    cmap = plt.cm.tab20
    norm = BoundaryNorm(levels, cmap.N)
    im = ax.imshow(matrix, cmap=cmap, norm=norm, interpolation='nearest')
    cbar = fig.colorbar(im, ax=ax, label=r"$\Delta$%",fraction=0.046, pad=0.04)
    cbar.set_ticks(np.arange(-100, 110, 10))  # ticks every 10
    ax.set_xticks([]) 
    ax.set_yticks([])  
    if scalar:   
        labels = [    
            [r"$\int_0^z \left(tu\right)$", r"$\int_0^z \left(tv\right)$", r"$\int_0^z \left(tw\right)$"],
            [r"$\int_0^z \left(su\right)$", r"$\int_0^z \left(sv\right)$", r"$\int_0^z \left(sw\right)$"],
            [r"$\int_0^z \left(gu\right)$", r"$\int_0^z \left(gv\right)$", r"$\int_0^z \left(gw\right)$"],
            [r"$\int_0^z \left(fu\right)$", r"$\int_0^z \left(fv\right)$", r"$\int_0^z \left(fw\right)$"]
        ]
    else:
        labels = [   
            [r"$\int_0^z \left(uu\right)$", r"$\int_0^z \left(uv\right)$", r"$\int_0^z \left(uw\right)$"],
            [r"$\int_0^z \left(vu\right)$", r"$\int_0^z \left(vv\right)$", r"$\int_0^z \left(vw\right)$"],
            [r"$\int_0^z \left(wu\right)$", r"$\int_0^z \left(wv\right)$", r"$\int_0^z \left(ww\right)$"]
        ]
    for i, row in enumerate(labels):
        for j, label in enumerate(row):
            ax.text(j, i, label, ha='center', va='center', fontsize=12, color='k')

def drop_dup(ds):
    y_values = ds['y'].values
    drop_indices = []
    # iterate over y values to find duplicates (always consecutive duplicates)
    for i in range(1, len(y_values)):
        if y_values[i] == y_values[i - 1]:
            drop_indices.append(i)  # store index of 2nd occurrence (the duplicate)
    # create an index array excluding the duplicate indices
    valid_indices = np.setdiff1d(np.arange(len(y_values)), drop_indices)
    return ds.isel(y=valid_indices)



cases_tmp = cases[-4:]   #################   ADAPTED FROM COMPARISON TO LOW_Z0 / DIAG_UGEO / WEAK_INV
ds_y_list_tmp = ds_y_list[-4:]   #################   ADAPTED FROM COMPARISON TO LOW_Z0 / DIAG_UGEO / WEAK_INV
# main script 
titles = ["fluid stress","scalar flux"]
img_titles = ["stress","scal"]
if len(lats)==1:
    for s in [0,1]:
        fig,axs = plt.subplots(1,2,figsize=(14,9))
        axs = axs.flatten()
        plt.suptitle(fr"$z$-integrated {titles[s]} components difference"+"\n"+fr"$\phi = {lats[0]}$°"+"\n"+fr"$\left( \frac{{UVCor-Ref}}{{Ref}} \right)\cdot 100$")
        axs[0].set_title(fr"WE")
        axs[1].set_title(fr"EW") 
        for d,ds in enumerate(ds_y_list_tmp):          
            if ("WE" in cases_tmp[d]) and ("ref" in cases_tmp[d]):   # hp: order is first _ref and then _VUCor
                ds_ref = ds.where(ds['y'] <= y_cut, drop=True)
                ds_ref = drop_dup(ds_ref)  
                ds_V = ds_y_list_tmp[d+1]
                ds_V = ds_V.where(ds_V['y'] <= y_cut, drop=True)
                ds_V = drop_dup(ds_V)
                matrix = compute_stress_mat(ds_ref,ds_V) if not s else compute_scal_mat(ds_ref,ds_V)
                plot_flux_matrix(axs[0], matrix,scalar=s)
            elif ("EW" in cases_tmp[d]) and ("ref" in cases_tmp[d]): 
                ds_ref = ds.where(ds['y'] <= y_cut, drop=True)
                ds_ref = drop_dup(ds_ref)  
                ds_V = ds_y_list_tmp[d+1]
                ds_V = ds_V.where(ds_V['y'] <= y_cut, drop=True)
                ds_V = drop_dup(ds_V)
                matrix = compute_stress_mat(ds_ref,ds_V) if not s else compute_scal_mat(ds_ref,ds_V)
                plot_flux_matrix(axs[1], matrix,scalar=s)
        plt.tight_layout()
        plt.gcf().savefig(f'{img_dir}/{img_titles[s]}_matrix.png')       

                

#%% inversion height

fig = plt.figure(figsize=(10,10)) 
gs = GridSpec(nrows=2, ncols=4, figure=fig)
ax1 = fig.add_subplot(gs[0,:1])
ax3 = fig.add_subplot(gs[0,1:4])
ax2 = fig.add_subplot(gs[1,:2])
ax4 = fig.add_subplot(gs[1,2:])

titles = [r"Inversion height",
          fr"$Ri_g$ avgd over {T_I}-{T_F}s",
          r"Detail of $z_i$",
          fr"$Ri_f$ avgd over {T_I}-{T_F}s"]
for c, case in enumerate(cases):
    ds = ds_y_list[c].where(ds_y_list[c].y<750)
    Ri_g = (g/ds.t)*(ds.xitotdtdy/ds.xitot) / ( (ds.nutotdudy/ds.nutot)**2 + (ds.nutotdwdy/ds.nutot)**2 )
    Ri_f = (g/ds.t)*(ds.tv-ds.xitotdtdy) / ( (ds.uv-ds.nutotdudy)*(ds.nutotdudy/ds.nutot) + (ds.vw-ds.nutotdwdy)*(ds.nutotdwdy/ds.nutot) )
    # Ri_f[np.where(np.diff(np.sign(Ri_f)))[0]] = np.nan  # preproc to take out horizontal lines in plots
    zi_ds = xr.open_dataset(case + "/data/z_i.nc")
    v_star = (g / theta_0 * q * zi_ds.z_i) ** (1 / 3)
    ax1.plot(zi_ds.time / 3600, zi_ds.z_i, label=names[c], color=colors[c])
    ax2.plot(Ri_g,ds.y, label=names[c], color=colors[c])
    ax3.plot(zi_ds.time / 3600, zi_ds.z_i,label=names[c], color=colors[c])
    ax4.plot(Ri_f,ds.y, label=names[c], color=colors[c])  
for i,ax in enumerate([ax1,ax3]):  # zi plots
    ax.set_title(titles[2*i])
    ax.grid()
    ax.axvspan(T_I/3600, T_F/3600, color='grey',alpha = 0.1)
    ax.set_ylim(top=680)
    ax.set_xlabel(r'$t$ [h]')
    ax.set_ylabel(r'$z_i [m]$')
for i,ax in enumerate([ax2,ax4]):  # Ri plots
    ax.set_title(titles[2*i+1])
    ax.axvspan(-1e7, +1e7, color='grey',alpha = 0.1)
    ax.axvline(x=0,linewidth=0.8,linestyle="dashed",color="k")
    ax.set_ylim(top=680)
    ax.set_ylabel(r'$z$ [m]')
ax2.legend(ncols=2,loc="upper left",prop={"size":8})
ax2.set_xlabel(r'$Ri_g [-]$')
ax4.set_xlabel(r'$Ri_f [-]$')
ax2.set_xlim(left=-30,right=5)
ax3.set_xlim(left=T_I/3600,right=T_F/3600)
ax4.set_xlim(left=-130,right=15)
ax3.set_ylim(top=1100,bottom=585)
fig.suptitle(fr"$z_i$ and $Ri$ (WE vs EW, $\phi = {lats[0]}$)")
plt.tight_layout()
plt.gcf().savefig(f'{img_dir}/zi_Ri.png')


# %% check diagnostics for the case     

print("Computing diagnostics")
fig,axs = plt.subplots(5,1,sharex=True,figsize=(7,9))
fig.suptitle(fr"Case diagnostics (WE and EW, $\phi = {lats[0]}$)") 
titles = [r"$u_*$ [m/s]",
          r"$w_*$ [m/s]",
          r"$w_m = (u_*^3 + 0.25w_*^3)^{1/3}$ [m/s]",
          r"$CFL$ [-]",
          r"$\Delta t$ [s]"]

for c,case in enumerate(cases):
    # get data
    zi_ds = xr.open_dataset(case+"/data/z_i.nc")
    txt_ds = np.loadtxt(cases[c]+"/diagnostics.dat", delimiter=',')[::-1] # loaded bottom up (most recent run)
    start_idx = np.where(txt_ds[:, 0] == 0.0000000000000000)[0][0] # only select most recent run

    # compute diagnostics
    timesteps = txt_ds[:start_idx, 0][::-1]
    u_star = txt_ds[:start_idx, 1][::-1]
    CFL = txt_ds[:start_idx, 2][::-1]
    dt = txt_ds[:start_idx, 3][::-1]
    v_star = (g/theta_0 * q * zi_ds.z_i)**(1/3)
    v_star_intp = np.interp(timesteps,zi_ds.time,v_star)
    vm = u_star + 0.25 * (v_star_intp ** 3) # Brown et al. 2006 + interpolation

    axs[0].plot(timesteps/3600,u_star,label=names[c],color=colors[c])
    axs[1].plot(zi_ds.time/3600,v_star,label=names[c],color=colors[c])
    axs[2].plot(timesteps/3600,vm,label=names[c],color=colors[c])
    axs[3].plot(timesteps/3600,CFL,label=names[c],color=colors[c])
    axs[4].plot(timesteps/3600,dt,label=names[c],color=colors[c])

for i,ax in enumerate(axs):
    ax.set_title(titles[i])
    ax.grid()
    ax.axvspan(T_I/3600, T_F/3600, color='grey',alpha = 0.1)
axs[0].legend(ncols=6,prop={'size': 6})
axs[4].set_xlabel('Time [h]')
plt.tight_layout()
plt.gcf().savefig(f'{img_dir}/diag.png')
#    if the diagnostics have strange lines, run   
#    awk -F, '$1+0 == 0 {last_restart=NR} {lines[NR]=$0} END {for (i=last_restart; i<=NR; i++) print lines[i]}' diagnostics.dat > diagnostics_2.dat


#%% long inversion height plot
plt.figure(figsize=(9,3))
for c, case in enumerate(cases):
    zi_ds = xr.open_dataset(case + "/data/z_i.nc")
    plt.plot(zi_ds.time / 3600, zi_ds.z_i, label=names[c], color=colors[c])
plt.legend()
plt.title(r"Inversion height $z_i$",fontsize=15)
plt.grid(True)
plt.axvspan(T_I/3600, T_F/3600, color='grey',alpha = 0.1)
plt.xlabel(r'$t$',fontsize=12)
plt.annotate(r"hours", xy=(0.92, -0.02), xycoords=('axes fraction', 'axes fraction'),
                        xytext=(5, -20), textcoords='offset points',
                        ha='left', va='top', fontsize=10)
plt.annotate(r"$m$", xy=(0, .92), xycoords=('axes fraction', 'axes fraction'),
            xytext=(-30, 5), textcoords='offset points',
            ha='right', va='bottom', fontsize=10)
plt.ylabel(r'$z_i$',fontsize=12)
plt.gcf().savefig(f'{img_dir}/z_i.png')

# %%


#%%


#%%



#%% COMPARE STRESS BETWEEN DIFFERENT SIMS
print("Large scale analysis for specific cases")

flag = 1
img_dir = mother_folder + f"img_weak_inv_00002" #name of dir with pictures

# cases to compare:
cases = [
        f"/cfs/klemming/projects/snic/abl-les-ldl/coriolis/weak_inv_01/mixed_20_UVCor_WE",
        f"/cfs/klemming/projects/snic/abl-les-ldl/coriolis/weak_inv_00002/mixed_20_UVCor_WE",
        f"/cfs/klemming/projects/snic/abl-les-ldl/coriolis/weak_inv_01/mixed_20_UVCor_EW",
        f"/cfs/klemming/projects/snic/abl-les-ldl/coriolis/weak_inv_00002/mixed_20_UVCor_EW",
        # f"/cfs/klemming/projects/snic/abl-les-ldl/coriolis/diag_ugeo/mixed_{lats[0]}_ref_WE",
        # f"/cfs/klemming/projects/snic/abl-les-ldl/coriolis/diag_ugeo/mixed_{lats[0]}_UVCor_WE",
        # f"/cfs/klemming/projects/snic/abl-les-ldl/coriolis/diag_ugeo/mixed_{lats[0]}_ref_EW",
        # f"/cfs/klemming/projects/snic/abl-les-ldl/coriolis/diag_ugeo/mixed_{lats[0]}_UVCor_EW",
        ]

plt_title = fr"$z$-integrated UVCor difference at $\phi=20$"+"\n"+fr"$\left( \frac{{z_00.0002-0.1}}{{z_00.1}} \right)\cdot 100$"

ds_y_list = []
for case in cases:
    ds_y_list.append( xr.open_dataset(
        f"{case}/data/n_{res}.nc"
        )
    )

# functions 
def rel_diff(old,new,dx):
    return (np.trapz(-old+new, dx) / np.abs(np.trapz(old, dx))) * 100

def compute_stress_mat(ds_ref,ds_V): 
    return [
        [
            rel_diff(ds_ref["uu"] - ds_ref["nutotdudx"], ds_V["uu"] - ds_V["nutotdudx"], ds_ref.y),  # first row
            rel_diff(ds_ref["uw"] - ds_ref["nutotdudz"], ds_V["uw"] - ds_V["nutotdudz"], ds_ref.y),
            rel_diff(ds_ref["uv"] - ds_ref["nutotdudy"], ds_V["uv"] - ds_V["nutotdudy"], ds_ref.y)
        ],
        [
            rel_diff(ds_ref["uw"] - ds_ref["nutotdudz"], ds_V["uw"] - ds_V["nutotdudz"], ds_ref.y),  # second row
            rel_diff(ds_ref["ww"] - ds_ref["nutotdwdz"], ds_V["ww"] - ds_V["nutotdwdz"], ds_ref.y),
            rel_diff(ds_ref["vw"] - ds_ref["nutotdwdy"], ds_V["vw"] - ds_V["nutotdwdy"], ds_ref.y)
        ],
        [
            rel_diff(ds_ref["uv"] - ds_ref["nutotdudy"], ds_V["uv"] - ds_V["nutotdudy"], ds_ref.y),  # third row
            rel_diff(ds_ref["vw"] - ds_ref["nutotdwdy"], ds_V["vw"] - ds_V["nutotdwdy"], ds_ref.y),
            rel_diff(ds_ref["vv"] - ds_ref["nutotdvdy"], ds_V["vv"] - ds_V["nutotdvdy"], ds_ref.y)
        ]
    ]

def compute_scal_mat(ds_ref,ds_V): 
    return [
        [
            rel_diff(ds_ref["tu"] - ds_ref["xitotdtdx"], ds_V["tu"] - ds_V["xitotdtdx"], ds_ref.y),  # first row
            rel_diff(ds_ref["tw"] - ds_ref["xitotdtdz"], ds_V["tw"] - ds_V["xitotdtdz"], ds_ref.y),
            rel_diff(ds_ref["tv"] - ds_ref["xitotdtdy"], ds_V["tv"] - ds_V["xitotdtdy"], ds_ref.y)
        ],
        [
            rel_diff(ds_ref["su"] - ds_ref["xitotdsdx"], ds_V["su"] - ds_V["xitotdsdx"], ds_ref.y),  # second row
            rel_diff(ds_ref["sw"] - ds_ref["xitotdsdz"], ds_V["sw"] - ds_V["xitotdsdz"], ds_ref.y),
            rel_diff(ds_ref["sv"] - ds_ref["xitotdsdy"], ds_V["sv"] - ds_V["xitotdsdy"], ds_ref.y)
        ],
        [
            rel_diff(ds_ref["gu"] - ds_ref["xitotdgdx"], ds_V["gu"] - ds_V["xitotdgdx"], ds_ref.y),  # third row
            rel_diff(ds_ref["gw"] - ds_ref["xitotdgdz"], ds_V["gw"] - ds_V["xitotdgdz"], ds_ref.y),
            rel_diff(ds_ref["gv"] - ds_ref["xitotdgdy"], ds_V["gv"] - ds_V["xitotdgdy"], ds_ref.y)
        ],
        [
            rel_diff(ds_ref["fu"] - ds_ref["xitotdfdx"], ds_V["fu"] - ds_V["xitotdfdx"], ds_ref.y),  # fourth row
            rel_diff(ds_ref["fw"] - ds_ref["xitotdfdz"], ds_V["fw"] - ds_V["xitotdfdz"], ds_ref.y),
            rel_diff(ds_ref["fv"] - ds_ref["xitotdfdy"], ds_V["fv"] - ds_V["xitotdfdy"], ds_ref.y)
        ]
    ]

def plot_flux_matrix(ax, matrix, scalar=0):
    levels = np.linspace(-100, 100, 21)  # percentage difference
    cmap = plt.cm.tab20
    norm = BoundaryNorm(levels, cmap.N)
    im = ax.imshow(matrix, cmap=cmap, norm=norm, interpolation='nearest')
    cbar = fig.colorbar(im, ax=ax, label=r"$\Delta$%",fraction=0.046, pad=0.04)
    cbar.set_ticks(np.arange(-100, 110, 10))  # ticks every 10
    ax.set_xticks([]) 
    ax.set_yticks([])  
    if scalar:   
        labels = [    
            [r"$\int_0^z \left(tu\right)$", r"$\int_0^z \left(tv\right)$", r"$\int_0^z \left(tw\right)$"],
            [r"$\int_0^z \left(su\right)$", r"$\int_0^z \left(sv\right)$", r"$\int_0^z \left(sw\right)$"],
            [r"$\int_0^z \left(gu\right)$", r"$\int_0^z \left(gv\right)$", r"$\int_0^z \left(gw\right)$"],
            [r"$\int_0^z \left(fu\right)$", r"$\int_0^z \left(fv\right)$", r"$\int_0^z \left(fw\right)$"]
        ]
    else:
        labels = [   
            [r"$\int_0^z \left(uu\right)$", r"$\int_0^z \left(uv\right)$", r"$\int_0^z \left(uw\right)$"],
            [r"$\int_0^z \left(vu\right)$", r"$\int_0^z \left(vv\right)$", r"$\int_0^z \left(vw\right)$"],
            [r"$\int_0^z \left(wu\right)$", r"$\int_0^z \left(wv\right)$", r"$\int_0^z \left(ww\right)$"]
        ]
    for i, row in enumerate(labels):
        for j, label in enumerate(row):
            ax.text(j, i, label, ha='center', va='center', fontsize=12, color='k')

def drop_dup(ds):
    y_values = ds['y'].values
    drop_indices = []
    # iterate over y values to find duplicates (always consecutive duplicates)
    for i in range(1, len(y_values)):
        if y_values[i] == y_values[i - 1]:
            drop_indices.append(i)  # store index of 2nd occurrence (the duplicate)
    # create an index array excluding the duplicate indices
    valid_indices = np.setdiff1d(np.arange(len(y_values)), drop_indices)
    return ds.isel(y=valid_indices)

###########

if flag:
    img_titles = ["stress","scal"]
    if len(lats)==1:
        for s in [0,1]:
            fig,axs = plt.subplots(1,2,figsize=(14,9))
            axs = axs.flatten()
            plt.suptitle(plt_title)
            axs[0].set_title(fr"WE")
            axs[1].set_title(fr"EW") 
            for d,ds in enumerate(ds_y_list):          
                if d==0:   # even numbers in the list
                    ds_ref = ds.where(ds['y'] <= y_cut, drop=True)
                    ds_ref = drop_dup(ds_ref)  
                    ds_V = ds_y_list[d+1]
                    ds_V = ds_V.where(ds_V['y'] <= y_cut, drop=True)
                    ds_V = drop_dup(ds_V)
                    matrix = compute_stress_mat(ds_ref,ds_V) if not s else compute_scal_mat(ds_ref,ds_V)
                    plot_flux_matrix(axs[0], matrix,scalar=s)
                elif d==2:   # odd numbers in the list
                    ds_ref = ds.where(ds['y'] <= y_cut, drop=True)
                    ds_ref = drop_dup(ds_ref)  
                    ds_V = ds_y_list[d+1]
                    ds_V = ds_V.where(ds_V['y'] <= y_cut, drop=True)
                    ds_V = drop_dup(ds_V)
                    matrix = compute_stress_mat(ds_ref,ds_V) if not s else compute_scal_mat(ds_ref,ds_V)
                    plot_flux_matrix(axs[1], matrix,scalar=s)
            plt.tight_layout()
            plt.gcf().savefig(f'{img_dir}/01_vs_00002_{img_titles[s]}_matrix.png')       

                
# %%
