using Printf
using ITensors
using ITensorMPS

isdefined(@__MODULE__, :RabiModel) || include(joinpath(@__DIR__, "models", "rabi_model.jl"))
using .RabiModel
include(joinpath(@__DIR__, "observables.jl"))

function two_component_grand_canonical_dmrg_ground_state(
    L::Int, J::Real, U_a::Real, U_b::Real, U_ab::Real,
    t::Real, h::Real, V0::Real, kL::Real;
    mu::Real,
    max_particles::Int,
    dmc_shift::Bool=false,
    nsweeps::Int=10,
    maxdims=[10, 20, 50, 100, 200],
    cutoff::Real=1e-10,
    init_state::Union{Nothing,Vector{String}}=nothing,
)
    max_particles >= 0 || throw(ArgumentError("max_particles must be nonnegative"))
    params = RabiParams(; N=max_particles, L, J, U_a, U_b, U_ab, t, h, V0, kL)

    nsites = 2L
    sites = siteinds("Boson", nsites; dim=max_particles + 1, conserve_qns=false)
    H = RabiModel.build_mpo_grand_canonical_hamiltonian(params, sites, mu)

    if init_state === nothing
        state = fill("0", nsites)
        for i in 1:L
            state[site_a(i)] = "1"
        end
        init_state = state
    end
    psi_init = random_mps(sites, init_state; linkdims=4)

    sweeps = Sweeps(nsweeps)
    setmaxdim!(sweeps, maxdims...)
    setcutoff!(sweeps, cutoff)

    E0, psi = dmrg(H, psi_init, sweeps; outputlevel=0)

    mean_particles = particle_number(psi)
    if dmc_shift
        e_bot, e_top = mathieu_band_edges(V0, kL)
        E0 += mean_particles * (e_bot + e_top) / 2
    end
    return E0, psi, sites, params
end

function two_component_dmrg_ground_state(
    N::Int, L::Int, J::Real, U_a::Real, U_b::Real, U_ab::Real,
    t::Real, h::Real, V0::Real, kL::Real;
    dmc_shift::Bool=false,
    nsweeps::Int=10,
    maxdims=[10, 20, 50, 100, 200],
    cutoff::Real=1e-10,
    init_state::Union{Nothing,Vector{String}}=nothing,
)
    params = RabiParams(; N, L, J, U_a, U_b, U_ab, t, h, V0, kL)

    nsites = 2L
    sites = siteinds("Boson", nsites; dim=N + 1, conserve_qns=true)
    H = RabiModel.build_mpo_hamiltonian(params, sites)

    if init_state === nothing
        # Spread the N bosons across species-a sites of distinct physical
        # sites for the initial product state (DMRG relaxes it from
        # there); piles onto site 1 once N > L.
        state = fill("0", nsites)
        for k in 1:N
            idx = site_a(mod1(k, L))
            state[idx] = string(parse(Int, state[idx]) + 1)
        end
        init_state = state
    end
    psi_init = random_mps(sites, init_state; linkdims=4)

    sweeps = Sweeps(nsweeps)
    setmaxdim!(sweeps, maxdims...)
    setcutoff!(sweeps, cutoff)

    E0, psi = dmrg(H, psi_init, sweeps; outputlevel=0)

    e_bot, e_top = mathieu_band_edges(V0, kL)
    E_total = dmc_shift ? E0 + N * (e_bot + e_top) / 2 : E0
    return E_total, psi, sites, params
end
