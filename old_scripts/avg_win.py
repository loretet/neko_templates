""" 
Compare simulations in different eddy turnover time intervals.

Last modified in January 2025.

Lorenzo Donati
"""

#%% 

import sys
sys.path.append('/cfs/klemming/home/l/ldl/Public/nektsrs/')  # iwndows averaging
from timeit import default_timer as timer 
import os
import xarray as xr
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
from postcipes.nek_abl_four_scalars import NekChannelFlowNc  
plt.rcParams.update({'figure.max_open_warning':0})

# user input
mother_folder = os.path.dirname(os.path.abspath(__file__))+"/"

cases = [mother_folder + case for case in [
            "mixed_20_ref_WE",
            "mixed_20_UVCor_WE",
            "mixed_45_ref_WE",
            "mixed_45_UVCor_WE",
            "mixed_70_ref_WE",
            "mixed_70_UVCor_WE",
        ]]

wndir = "WE"  # "EW", "WE", "both"
lats = [20,
        45,
        70 ]
res = 40

names = [   fr"{lats[0]}$\_$ref", 
            fr"{lats[0]}$\_$UVCor",  
            fr"{lats[1]}$\_$ref", 
            fr"{lats[1]}$\_$UVCor",
            fr"{lats[2]}$\_$ref", 
            fr"{lats[2]}$\_$UVCor",
        ] 

img_dir = mother_folder + "img_equator_UVCor_avg_win_EW" #name of dir with pictures

if wndir=="WE" or wndir=="both":
    Ug = +10
elif wndir=="EW":
    Ug = -10

res = 40
theta_0 = 300
C = 1
S = 1
Y = 2000
y_cut = 850
y0_inv= 500
rhoCp = 1
q = 0.05
C,S,G,F = 1,1,1,1
c_i = 0  # TKE scalar :: in TKE sim this is the scalar slot used for TKE equation. In vreman it's the first scalar
c_f = 0
s_i = 225  # passive scalar 1  (cloud in the mixed layer)
s_f = 275
g_i = 510  # passive scalar 2  (cloud above inversion)
g_f = 560
f_i = 0  # passive scalar 3  (constant influx from below)
f_f = 10
T_E = 570 #eddy turnover time, approx.


intvs = ["_00_05","_05_10","_10_15",
         "_15_20","_20_25","_10_25"]

vars2study = ['u','w','t','c','s', "g","f",  # mean w is "included" in u
            'tt','cc','ss',"gg","ff",
            'vv','ww',
            'uu','uv','uw',     
            'tu','cu','su', "gu","fu",    
            'tv','cv','sv', "gv","fv",
            'tw','cw','sw', "gw","fw",
            'vvv','ttt','ccc','sss', "ggg","fff",
            "dsdy","dfdy","dgdy","dtdy"
            ]

if len(lats)>1:
    colors=["firebrick","salmon","black","gray",
            "darkgreen","limegreen",'blue',"cornflowerblue"]
else:
    colors=["black",'gray','darkviolet',"deeppink",'blue',"cornflowerblue",
            "chocolate","darkorange","darkgreen","limegreen","firebrick","salmon",] 
    
plt.rcParams['axes.prop_cycle'] = plt.cycler(color=colors)


#%% time averaging in windows

os.chdir(mother_folder)

# main loop for averaging
for r,case in enumerate(cases):

    print("Averaging case: ", case)
    os.chdir(case)

    case_name = next((file_name[:4] 
                for file_name in os.listdir("output") 
                if file_name.startswith("n_")), None)
        
    for intv in intvs:
        file_present = False
        for file in os.listdir("data"):
            if intv in file:
                file_present = True
        if not file_present:
            time0 = timer()
            c = NekChannelFlowNc(
                path="./output", 
                basename=case_name, 
                n=int(case_name[-2:]), ######## valid for resolutions <100^3!
                starttime=int(intv[1:3])*T_E,   
                lasttime=int(intv[-2:])*T_E,  
                lx1=8,
                nu=1e-10
                )
            c.save("data/"+case_name+intv+".nc")
            print(timer()-time0)
            print("--------------")
        else:
            print(".nc file for interval "+intv+" already present.")
    os.chdir("..")


#%% post processing
ny = res*8
ncols = len(cases) if len(cases)%2!=0 else len(cases)/2

os.makedirs(f'{img_dir}/', exist_ok=True)

print('Time-averaged data analysis...')
for v,var in enumerate(vars2study): 
    fig, axs = plt.subplots(2,3,figsize=(11.69,8.27))
    for r, case in enumerate(cases):
        for p,intv in enumerate(intvs):
            ds_y = xr.open_dataset(f"{case}/data/n_{str(res)+intv}.nc")
            ds_y = ds_y.where(ds_y['y'] <= y_cut, drop=True)
            tt = list(ds_y.tt.values)
            y_i = ds_y.y.values[tt.index(max(tt))]
            y_t = np.linspace(0, y_cut, ny)  
            Q,g = q/rhoCp,9.81
            v_star = (g/theta_0 * Q * y_i)**(1/3)
            ax = axs.flatten()[p] 
            ax.set_title(fr"${str(int(intv[1:3]))}T_E - {str(int(intv[-2:]))} T_E$")
            if var == "u":
                ax.plot(ds_y[var]/np.abs(Ug), ds_y["y"],label=fr"$\langle U \rangle / U_g$, {names[r]}",color=colors[r])
                ax.set_xlabel(fr"$\langle U \rangle / U_g$")
                ax.axvline(x=Ug/np.abs(Ug),linestyle="dashdot",color="k",linewidth=0.75,alpha=0.85)
            elif var == "w":
                ax.plot(ds_y[var]/np.abs(Ug), ds_y["y"],label=fr"$\langle V \rangle / U_g$, {names[r]}",color=colors[r])
                ax.set_xlabel(fr"$\langle V \rangle / U_g$")
            elif var == "t":
                temp = np.where(y_t <= 500, 300,
                                np.where(y_t <= 550, (300 + (y_t - 500)* 0.08),
                                        (303.96 + (y_t - 550) * 0.003)))   
                temp[y_t <= 550] = np.nan # for correct plotting of reference line
                ax.plot(temp/theta_0, y_t, linestyle="dashdot",color="k",linewidth=0.75,alpha=0.85)  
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
                    ax.plot((ds_y[var]-ds_y["xitotdgdz"]), ds_y["y"],label=fr"{names[r]}",color=colors[r])
                    ax.plot(-ds_y["xitotdgdz"], ds_y["y"],linestyle="--",color=colors[r])
                    ax.set_xlabel(fr"Total $\langle gv \rangle$")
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
                    ax.plot((ds_y[var]-ds_y["xitotdfdz"]), ds_y["y"],label=fr"{names[r]}",color=colors[r])
                    ax.plot(-ds_y["xitotdfdz"], ds_y["y"],linestyle="--",color=colors[r])
                    ax.set_xlabel(fr"Total $\langle fv \rangle$")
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
                ax.plot((ds_y[var]-ds_y["nutotdudy"]), ds_y["y"],label=fr"{names[r]}",color=colors[r])
                ax.plot(-ds_y["nutotdudy"], ds_y["y"],color=colors[r],linestyle="dashed")
                ax.set_xlabel(fr"Total $\langle uw \rangle $")
            elif var == "uw":
                ax.plot((ds_y[var]-ds_y["nutotdudz"]), ds_y["y"],label=fr"{names[r]}",color=colors[r])
                ax.plot(-ds_y["nutotdudz"], ds_y["y"],color=colors[r],linestyle="dashed")
                ax.set_xlabel(fr"Total $\langle uv \rangle$")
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
            ax.set_ylabel(r"$z$ [m]")
            ax.axhline(y=y_i, color=colors[r],linestyle='-.',alpha=0.65,linewidth=0.75) 
            if var!="t" and var!="u":
                ax.axvline(x=0, color='k',linestyle='--',alpha=0.65,linewidth=0.75)  
            ax.set_ylim(top = y_cut,bottom=0)
            ax.ticklabel_format(axis="x",style="scientific",scilimits=(0,0))
            ax.grid(True)
            ax.axhline(y=y0_inv,color="k",linestyle='dotted',alpha=0.55,linewidth=0.75)
            if p%3 != 0:
                ax.set_yticklabels([])  
                ax.set_ylabel("")
            if p == 1:
                if ("u" in var or "v" in var or "w" in var) and len(var)==2:
                    total_line = Line2D([0], [0], color='black')
                    subgrid_line = Line2D([0], [0], color='black', linestyle='--')
                    ax.legend([total_line, subgrid_line], ['Total', 'SGS'],prop={'size': 6},ncol=2,loc="upper right")
            if p == 0:
                if var in ["t","uv","cu","su","tw"]:
                    ax.legend(prop={'size': 6},ncol=ncols,loc="upper left") 
                elif var == "tt":
                    ax.legend(prop={'size': 6},ncol=ncols,loc="lower right") 
                elif var == "u":
                    ax.legend(prop={'size': 6},ncols=2)
                else:
                    ax.legend(prop={'size': 6},ncol=ncols,loc="upper right") 
            if p<3:
                ax.set_xlabel("")
            if p==5:
                ax.axhspan(0,1000,color="yellow",alpha=0.12)
            if "c" in var:
                ax.axhspan(c_i, c_f, color='grey',alpha = 0.13)
            if "s" in var:
                ax.axhspan(s_i, s_f, color='grey',alpha = 0.13)
        plt.suptitle(fr"$z$-variation for different $T_E$ intervals", fontsize=16)
    plt.gcf().savefig(f'{img_dir}/{var}_avg_win.png')  # NEK CONVENTION (i.e. "v" is vertical velocity)
                                                       # Be careful because the plot legends are instead 
                                                       # with metorology convention (i.e. "w" is vertical)
# %%
