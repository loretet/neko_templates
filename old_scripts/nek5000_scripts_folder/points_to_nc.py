import sys
sys.path.append('/cfs/klemming/home/l/ldl/Public/nektsrs/nektsrs')
from nektsrs.io import FileCombinerFourScalars  # modify based on number of scalars

fc = FileCombinerFourScalars("n_40", "./output/")
fc.save_netcdf("./data/point_data_serial.nc", "40")
