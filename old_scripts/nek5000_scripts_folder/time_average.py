import sys
sys.path.append('/cfs/klemming/home/l/ldl/Public/nektsrs/')

from postcipes.nek_abl_four_scalars import NekChannelFlowNc  # modify based on number of scalars
from timeit import default_timer as timer

time0 = timer()

c = NekChannelFlowNc(
    path="./output", 
    basename="n_40", 
    n=40, 
    starttime=12000,   # more or less 6 eddy turnover times
    lasttime=15000,  # 25 eddy turnover times
    lx1=8,
    nu=1e-10
    )

c.save("data/n_40.nc")
# c.save_z_i("data/z_i.nc")

print(timer() - time0)
