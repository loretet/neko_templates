# Load GPU modules
module purge
ml GPU/buildenv-gcccuda/2026.03-cu13.0
ml GPU/Python/3.13.5-bare-gcc-2025b-eb

# Export useful env variables
export LD_LIBRARY_PATH=$(pwd)/../gpu/json-fortran/install/lib64:$LD_LIBRARY_PATH
export PKG_CONFIG_PATH=$(pwd)/../gpu/json-fortran/install/lib64/pkgconfig:$PKG_CONFIG_PATH
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK
export OMP_PLACES=cores
#export OMP_PROC_BIND=close

# Load pySEMTools (to adapt from Adalberto)
#source /nobackup/proj/disk/kthmech/personal/adperez/gpu_software/python_3.13.5_gpu/bin/activate # Activate python enviroment
#source /nobackup/proj/disk/kthmech/personal/adperez/gpu_software/pySEMTools/3rd_party/install/env.sh # Activate pysemtools 3rd party

# Load JSON-Fortran and HDF5
source /nobackup/proj/disk/kthmech/shared/software/json-fortran/install/GPU_buildenv-gcccuda_2026.03-cu13.0/env.sh
export PKG_CONFIG_PATH=/software/sse2/el9_gh200/easybuild/prefix/software/HDF5/1.14.6-gmpichcnvpl-14.3.0/lib/pkgconfig:$PKG_CONFIG_PATH

# Log the modules loaded
ml list
