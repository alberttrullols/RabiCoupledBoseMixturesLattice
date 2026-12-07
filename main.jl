import Pkg
Pkg.activate(@__DIR__)

include(joinpath(@__DIR__, "generate_folders.jl"))

const MODEL = MODEL_TFIM
const SOLVER = SOLVER_DMRG
const PARAMETRIZATION = PARAM_LATTICE
const COUPLING_SOURCE = COUPLING_NATIVE
const PREFIX = "tfim_dmrg_v6"
const ENSEMBLE = ENSEMBLE_CANONICAL
const MU_VALUES = Float64[]
const PARALLEL_RUNS = true
const PARALLEL_JOBS = 7  # 0 uses all logical CPUs; positive value sets a limit

const OBSERVABLES = Dict{Symbol, Bool}(
    OBS_ENERGY                   => true,
    OBS_ENERGY_PER_PARTICLE      => true,
    OBS_P                        => true,
    OBS_P2                       => false,
    OBS_P4                       => false,
    OBS_PX                       => true,
    OBS_PARTICLE_NUMBER          => false,
    OBS_PARTICLE_DENSITY         => false,
    OBS_PARTICLE_NUMBER_FLUCTUATIONS => false,
    OBS_POLARIZATION_CORRELATIONS => false,
    OBS_SPIN_SPIN_CORRELATIONS   => false,
    OBS_SK                       => false,
    OBS_SK_SPECTRUM              => false,
)
 
size_pairs = Tuple{Int,Int}[]

t_values = Float64[]
h_values = [0.0]

N1_values = Int[]
const DMC_SHIFT = false

# DMRG settings
nsweeps = 40
maxdims = [20, 40, 80, 160, 300, 500, 750, 1000, 1500]
cutoff = 1e-10
unitcell_size = 2
max_occupancy = 2
nsteps_per_stage = 3

parent_folder = PREFIX

# Native spin couplings: Jz = -1, hz = 0, and hx from 0 to 1.25.
L_values = [150, 300, 450]
Jxy_values = Float64[]
Jz_values = [-1.0]
hx_values = collect(range(0.0005, 1.0; length=75))
hz_values = [0.0]

# These parameter arrays are unused with coupling_source=COUPLING_NATIVE.
J_values = Float64[]
U_values = Float64[]
U_ab_values = Float64[]
g_values = Float64[]
g12_values = Float64[]
V0_values = Float64[]
kL = Float64(π)

total = generate_folders(;
    model=MODEL, solver=SOLVER, ensemble=ENSEMBLE, mu_values=MU_VALUES,
    parametrization=PARAM_LATTICE, coupling_source=COUPLING_SOURCE,
    size_pairs, L_values,
    J_values, U_values, U_ab_values, g_values, g12_values,
    Jxy_values, Jz_values, hx_values, hz_values,
    t_values, h_values, V0_values, kL, N1_values, dmc_shift=DMC_SHIFT,
    prefix=PREFIX, parent_folder, nsweeps, maxdims, cutoff,
    unitcell_size, max_occupancy, nsteps_per_stage,
    parallel=PARALLEL_RUNS, parallel_jobs=PARALLEL_JOBS,
    observables=OBSERVABLES,
)

println("Total folders created: $total")
