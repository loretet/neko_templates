# Load GPU modules
module purge
 ml GPU/buildenv-gcccuda/2026.03-cu13.0 
#ml GPU/buildtool-easybuild/5.2.1-hpca3ef7d197  GCC/14.3.0  MPICH/4.3.2-CUDA-12.9.1
#ml HDF5/1.14.6          
ml GPU/Python/3.13.5-bare-gcc-2025b-eb

#source /nobackup/proj/disk/kthmech/personal/adperez/gpu_software/python_3.13.5_gpu/bin/activate # Activate python enviroment
#source /nobackup/proj/disk/kthmech/personal/adperez/gpu_software/pySEMTools/3rd_party/install/env.sh # Activate pysemtools 3rd party

# Load JSON-Fortran
source /nobackup/proj/disk/kthmech/shared/software/json-fortran/install/GPU_buildenv-gcccuda_2026.03-cu13.0/env.sh

ml
