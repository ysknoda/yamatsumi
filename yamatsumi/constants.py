"""Default parameter values for the CI-NEB CLI and algorithm."""

DEFAULT_NUM_IMAGES    = 5
DEFAULT_PATH_INTERPOLATION = "linear"
DEFAULT_COPY_DIR      = "CopyDir"
DEFAULT_WORK_DIR      = "NEB_run"
DEFAULT_VASP_CMD      = "vasp_std"
DEFAULT_INIT_POSCAR   = "POSCAR_init"
DEFAULT_FINAL_POSCAR  = "POSCAR_final"
DEFAULT_MAX_ITER      = 100
DEFAULT_FORCE_TOL     = 0.05        # eV/Ang
DEFAULT_SPRING_CONST  = 5.0         # eV/Ang
DEFAULT_STEP_SIZE     = 0.05        # Ang
DEFAULT_CI_START_ITER = 1
DEFAULT_OPTIMIZER     = "fire"        # ADR 0002
# VTST Tools optimizer defaults (henkelmangroup.github.io/vtsttools/optimizers.html):
DEFAULT_SD_ALPHA      = 0.01        # Ang^2/eV, VTST SDALPHA: SD moves alpha*F
DEFAULT_QUICKMIN_DT   = 0.1         # VTST TIMESTEP for Quick-Min (unit mass)
DEFAULT_FIRE_DT0      = 0.1
DEFAULT_FIRE_DT_MAX   = 1.0
DEFAULT_FIRE_N_MIN    = 5
DEFAULT_FIRE_F_INC    = 1.1
DEFAULT_FIRE_F_DEC    = 0.5
DEFAULT_FIRE_ALPHA0   = 0.1
DEFAULT_FIRE_F_ALPHA  = 0.99
DEFAULT_LOG_INTERVAL  = 1           # full energy profile every N iterations
DEFAULT_PLOT_OUT      = "energy_profile.png"
DEFAULT_PLOT_FMT      = "png"
DEFAULT_LOCAL_WORKERS = 1           # thread-pool width when not running under mpirun

KB_EV_PER_K              = 8.617333262e-5  # Boltzmann constant, eV/K
DEFAULT_TEMPERATURE_K    = 300.0
DEFAULT_ATTEMPT_FREQ_HZ  = 1.0e13           # typical lattice-vibration order of magnitude
DEFAULT_RATE_ESTIMATE    = "none"

# Phonon modes with |nu| at or below this value (meV) are treated as the
# zero-frequency translational modes of a periodic cell, not as imaginary
# modes. Calibrated on two real-VASP Si7 points, margins of at least 5
# above and 10 below (docs/adr/0006, decision of 2026-09-30).
DEFAULT_ZERO_MODE_TOL_MEV = 1.0          # meV (about 8 cm^-1)

# Finite-difference phonon settings (IBRION = 5), the values both real-VASP
# validations passed with. 0.015 Ang is also VASP's own POTIM default for
# IBRION = 5 and 6 (VASP Wiki, "POTIM"); NFREE = 2 is central differences,
# VASP's default for IBRION = 5 and 6 (VASP Wiki, "NFREE").
DEFAULT_PHONON_POTIM = 0.015             # Ang
DEFAULT_PHONON_NFREE = 2
DEFAULT_PHONON_EDIFF = 1e-8              # eV

DEFAULT_INTERMEDIATE_MIN_TOL_MEV = 10.0  # meV; warning only (docs/implementation_plan.md, 2.6)
ENTROPY_WARN_EV_PER_ATOM = 1e-3          # |T*S| per atom; criteria A8/B8 (docs/adr/0018)
DEFAULT_SNAPSHOT_INTERVAL = 1            # path snapshot every N iterations; 0 = none
