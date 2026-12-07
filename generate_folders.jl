using Printf

include(joinpath(@__DIR__, "constants.jl"))
include(joinpath(@__DIR__, "src", "models", "rabi_model.jl"))
using .RabiModel
include(joinpath(@__DIR__, "src", "models", "xxz_model.jl"))
using .XXZModel
include(joinpath(@__DIR__, "src", "lattice_parameters.jl"))

function generate_folders(;
    model::String=MODEL_RABI,
    solver::String,
    parametrization::String=PARAM_LATTICE,
    coupling_source::String=COUPLING_RBH,
    size_pairs::Vector{Tuple{Int,Int}}=Tuple{Int,Int}[],
    L_values::Vector{Int}=Int[],
    t_values::Vector{Float64}=Float64[],
    h_values::Vector{Float64}=[0.0],
    V0_values::Vector{Float64}=[0.0],
    kL::Float64=Float64(π),
    J_values::Vector{Float64}=Float64[],
    U_values::Vector{Float64}=Float64[],
    U_ab_values::Vector{Float64}=Float64[],
    g_values::Vector{Float64}=Float64[],
    g12_values::Vector{Float64}=Float64[],
    Jxy_values::Vector{Float64}=Float64[],
    Jz_values::Vector{Float64}=Float64[],
    hx_values::Vector{Float64}=Float64[],
    hz_values::Vector{Float64}=Float64[],
    wannier_cutoff::Int=12,
    wannier_points_per_site::Int=500,
    N1_values::Vector{Int}=Int[],
    dmc_shift::Bool=false,
    prefix::String="run",
    parent_folder::String="",
    nsweeps::Int=10,
    maxdims::Vector{Int}=[10, 20, 50, 100, 200],
    cutoff::Float64=1e-10,
    unitcell_size::Int=2,
    max_occupancy::Int=2,
    nsteps_per_stage::Int=3,
    parallel::Bool=false,
    parallel_jobs::Int=0,
    observables::Dict{Symbol,Bool}=Dict(
        observable => observable == OBS_ENERGY for observable in AVAILABLE_OBSERVABLES
    ),
    ensemble::String=ENSEMBLE_CANONICAL,
    mu_values::Vector{Float64}=Float64[],
)
    model in MODELS || throw(ArgumentError("model must be one of $(join(MODELS, ", "))"))
    solver in SOLVERS || throw(ArgumentError("solver must be one of $(join(SOLVERS, ", "))"))
    ensemble in ENSEMBLES || throw(ArgumentError("ensemble must be one of $(join(ENSEMBLES, ", "))"))
    if ensemble == ENSEMBLE_GRAND_CANONICAL
        solver == SOLVER_IDMRG && throw(ArgumentError(
            "Grand-canonical iDMRG is currently under development; use ensemble=$ENSEMBLE_GRAND_CANONICAL with solver=$SOLVER_ED or $SOLVER_DMRG"
        ))
        model == MODEL_RABI || throw(ArgumentError("Grand-canonical calculations are currently implemented only for model=$MODEL_RABI"))
        !isempty(mu_values) || throw(ArgumentError("mu_values must be nonempty for ensemble=$ENSEMBLE_GRAND_CANONICAL"))
    end
    parallel_jobs >= 0 || throw(ArgumentError("parallel_jobs must be nonnegative (0 uses nproc)"))

    Set(keys(observables)) == Set(AVAILABLE_OBSERVABLES) ||
        throw(ArgumentError("observables must define every key in AVAILABLE_OBSERVABLES exactly once"))
    selected_observables = filter(observable -> observables[observable], AVAILABLE_OBSERVABLES)
    observable_param = isempty(selected_observables) ? "none" : join(selected_observables, ",")
    is_rabi = model == MODEL_RABI
    is_native = !is_rabi && coupling_source == COUPLING_NATIVE

    if is_rabi
        coupling_source == COUPLING_RBH ||
            throw(ArgumentError("coupling_source is only used for model=$MODEL_XXZ/$MODEL_TFIM"))
        isempty(L_values) ||
            throw(ArgumentError("L_values is only used for model=$MODEL_XXZ/$MODEL_TFIM with coupling_source=$COUPLING_NATIVE"))
        (isempty(Jxy_values) && isempty(Jz_values) && isempty(hx_values) && isempty(hz_values)) ||
            throw(ArgumentError("Jxy_values/Jz_values/hx_values/hz_values need model=$MODEL_XXZ/$MODEL_TFIM with coupling_source=$COUPLING_NATIVE"))
    else
        coupling_source in COUPLING_SOURCES ||
            throw(ArgumentError("coupling_source must be one of $(join(COUPLING_SOURCES, ", "))"))
        isempty(N1_values) ||
            throw(ArgumentError("N1_values is only supported by model=$MODEL_RABI"))
        !dmc_shift || throw(ArgumentError("dmc_shift is only meaningful for model=$MODEL_RABI"))
    end
    if solver == SOLVER_IDMRG
        if is_rabi
            unitcell_size >= 1 ||
                throw(ArgumentError("unitcell_size must be positive for RBH iDMRG"))
            max_occupancy >= 1 ||
                throw(ArgumentError("max_occupancy must be positive for RBH iDMRG"))
            all(pair -> pair[1] == pair[2], size_pairs) ||
                throw(ArgumentError("RBH iDMRG requires unit filling: every size pair must have N == L"))
        else
            unitcell_size >= 2 && iseven(unitcell_size) ||
                throw(ArgumentError("unitcell_size must be an even integer >= 2 for solver=$SOLVER_IDMRG"))
        end
        nsteps_per_stage >= 3 && isodd(nsteps_per_stage) ||
            throw(ArgumentError("nsteps_per_stage must be an odd integer >= 3"))
    end

    if is_native
        !isempty(L_values) || throw(ArgumentError("coupling_source=$COUPLING_NATIVE needs a nonempty L_values"))
        all(>=(2), L_values) || throw(ArgumentError("L_values entries must be >= 2"))
        !isempty(Jz_values) || throw(ArgumentError("coupling_source=$COUPLING_NATIVE needs a nonempty Jz_values"))
        isempty(size_pairs) ||
            throw(ArgumentError("size_pairs is not used by coupling_source=$COUPLING_NATIVE; use L_values instead"))
        for (name, vals) in (
            ("t_values", t_values), ("J_values", J_values), ("U_values", U_values),
            ("U_ab_values", U_ab_values), ("g_values", g_values), ("g12_values", g12_values),
        )
            isempty(vals) || throw(ArgumentError("$name is not used by coupling_source=$COUPLING_NATIVE"))
        end
        h_values == [0.0] ||
            throw(ArgumentError("h_values is not used by coupling_source=$COUPLING_NATIVE; use hz_values instead"))
    else
        !isempty(size_pairs) && all(p -> p[1] > 0 && p[2] > 0, size_pairs) ||
            throw(ArgumentError("size_pairs must be a nonempty list of (N, L) with positive entries"))
        isempty(L_values) ||
            throw(ArgumentError("L_values is only used by coupling_source=$COUPLING_NATIVE; use size_pairs instead"))
        for (name, vals) in (("t_values", t_values), ("h_values", h_values), ("V0_values", V0_values))
            !isempty(vals) || throw(ArgumentError("$name must be a nonempty list"))
        end
        parametrization in PARAMETRIZATIONS ||
            throw(ArgumentError("parametrization must be one of $(join(PARAMETRIZATIONS, ", "))"))
        if parametrization == PARAM_LATTICE
            (!isempty(J_values) && !isempty(U_values) && !isempty(U_ab_values)) ||
                throw(ArgumentError("parametrization=$PARAM_LATTICE needs nonempty J_values, U_values and U_ab_values"))
            (isempty(g_values) && isempty(g12_values)) ||
                throw(ArgumentError("g_values/g12_values need parametrization=$PARAM_MICROSCOPIC"))
        else
            (!isempty(g_values) && !isempty(g12_values)) ||
                throw(ArgumentError("parametrization=$PARAM_MICROSCOPIC needs nonempty g_values and g12_values"))
            (isempty(J_values) && isempty(U_values) && isempty(U_ab_values)) ||
                throw(ArgumentError("J_values/U_values/U_ab_values need parametrization=$PARAM_LATTICE"))
            (all(>=(0), g_values) && all(>=(0), g12_values)) ||
                throw(ArgumentError("g_values/g12_values must be nonnegative (repulsive)"))
        end
    end

    if is_rabi && !isempty(N1_values)
        solver == SOLVER_ED ||
            throw(ArgumentError("N1_values is only supported by solver=$SOLVER_ED"))
        all(==(0), t_values) ||
            throw(ArgumentError("N1_values can only be used when all t_values == 0"))
    end

    count = 0

    if is_native
        Jxy_variants = isempty(Jxy_values) ? [0.0] : Jxy_values
        hx_variants = isempty(hx_values) ? [0.0] : hx_values
        hz_variants = isempty(hz_values) ? [0.0] : hz_values
        for L in L_values, Jxy in Jxy_variants, Jz in Jz_values, hx in hx_variants, hz in hz_variants
            SpinParams(; L, Jxy, Jz, hx, hz)
            _write_spin_native_folder(;
                parent_folder, prefix, model, solver, L, Jxy, Jz, hx, hz,
                nsweeps, maxdims, cutoff, unitcell_size, nsteps_per_stage, observable_param,
            )
            count += 1
        end
        isempty(parent_folder) || _write_run_all_script(parent_folder, parallel, parallel_jobs)
        return count
    end

    N1_variants = isempty(N1_values) ? [nothing] : N1_values
    lattice_combos = _lattice_param_combos(;
        parametrization, size_pairs, J_values, U_values, U_ab_values,
        g_values, g12_values, V0_values, kL, wannier_cutoff, wannier_points_per_site,
    )

    for combo in lattice_combos, t in t_values, h in h_values
        N, L, J, U, U_ab = combo.N, combo.L, combo.J, combo.U, combo.U_ab
        if is_rabi
            if ensemble == ENSEMBLE_GRAND_CANONICAL
                for mu in mu_values
                    V0_energy = combo.V0_recoil * combo.kL^2 / 2
                    max_particles = N
                    RabiParams(; N=max_particles, L, J, U_a=U, U_b=U, U_ab, t, h, V0=V0_energy, kL=combo.kL)
                    _write_rabi_folder(;
                        parent_folder, prefix, solver, N=max_particles, L, J, U_a=U, U_b=U, U_ab, t, h,
                        V0=V0_energy, V0_recoil=combo.V0_recoil, kL=combo.kL,
                        N1=nothing, mu, ensemble, dmc_shift,
                        nsweeps, maxdims, cutoff, unitcell_size, max_occupancy,
                        nsteps_per_stage, extra_fields=combo.extra_fields, observable_param,
                    )
                    count += 1
                end
            else
                for N1 in N1_variants
                    V0_energy = combo.V0_recoil * combo.kL^2 / 2
                    _validate_combo(N, N1)
                    RabiParams(; N, L, J, U_a=U, U_b=U, U_ab, t, h, V0=V0_energy, kL=combo.kL)
                    _write_rabi_folder(;
                        parent_folder, prefix, solver, N, L, J, U_a=U, U_b=U, U_ab, t, h,
                        V0=V0_energy, V0_recoil=combo.V0_recoil, kL=combo.kL, N1, mu=nothing,
                        ensemble, dmc_shift,
                        nsweeps, maxdims, cutoff, unitcell_size, max_occupancy,
                        nsteps_per_stage, extra_fields=combo.extra_fields, observable_param,
                    )
                    count += 1
                end
            end
        else
            include_xy = model == MODEL_XXZ
            sp, C = rbh_to_xxz_params(N, L, J, U, U_ab, t, h)
            _write_spin_rbh_folder(;
                parent_folder, prefix, model, solver, N, L, J, U_a=U, U_b=U, U_ab, t, h,
                Jxy=sp.Jxy, Jz=sp.Jz, hx=sp.hx, hz=sp.hz, C,
                V0_recoil=combo.V0_recoil, kL=combo.kL,
                nsweeps, maxdims, cutoff, unitcell_size, nsteps_per_stage,
                extra_fields=combo.extra_fields, observable_param,
            )
            count += 1
        end
    end

    isempty(parent_folder) || _write_run_all_script(parent_folder, parallel, parallel_jobs)
    return count
end

# Shared lattice/microscopic derivation of (J, U, U_ab), reused by both model=rabi and model=xxz/tfim with coupling_source=rbh.
function _lattice_param_combos(;
    parametrization::String, size_pairs::Vector{Tuple{Int,Int}},
    J_values::Vector{Float64}, U_values::Vector{Float64}, U_ab_values::Vector{Float64},
    g_values::Vector{Float64}, g12_values::Vector{Float64},
    V0_values::Vector{Float64}, kL::Float64,
    wannier_cutoff::Int, wannier_points_per_site::Int,
)
    combos = NamedTuple[]
    if parametrization == PARAM_LATTICE
        for (N, L) in size_pairs, J in J_values, U in U_values, U_ab in U_ab_values, V0 in V0_values
            push!(combos, (; N, L, J, U, U_ab, V0_recoil=V0, kL=kL, extra_fields=Pair{String,Float64}[]))
        end
    else
        for (N, L) in size_pairs, V0 in V0_values
            L_box = Float64(L)
            lattice = compute_lattice_parameters(;
                L=L_box, lattice_sites=L, V0=V0, g_up=1.0, g_down=1.0, g_updown=1.0,
                cutoff=wannier_cutoff, points_per_site=wannier_points_per_site,
            )
            J = lattice.J
            overlap = lattice.onsite_overlap
            kL_derived = π * L / L_box
            for g in g_values, g12 in g12_values
                U = g * overlap
                U_ab = g12 * overlap
                push!(combos, (; N, L, J, U, U_ab, V0_recoil=V0, kL=kL_derived, extra_fields=["g" => g, "g12" => g12]))
            end
        end
    end
    return combos
end

function _validate_combo(N::Int, N1::Union{Nothing,Int})
    N1 === nothing || (0 <= N1 <= N || throw(ArgumentError("N1=$N1 must be between 0 and N=$N")))
    return nothing
end

function _create_folder(parent_folder::String, folder_name::String)
    folder = isempty(parent_folder) ? folder_name : joinpath(parent_folder, folder_name)
    mkpath(folder)
    return folder
end

function _write_observables_param(io::IO, observable_param::String)
    println(io, "observables          $observable_param")
    return nothing
end

function _write_run_script(folder::String)
    runner_path = relpath(joinpath(@__DIR__, "run_simulation.jl"), abspath(folder))
    project_path = relpath(@__DIR__, abspath(folder))
    run_script = joinpath(folder, "run.sh")
    open(run_script, "w") do f
        println(f, "#!/usr/bin/env bash")
        println(f, "set -euo pipefail")
        println(f, "cd \"\$(dirname \"\$0\")\"")
        print(f, raw"""
        compatible_julia() {
            [[ "$1" =~ ^julia\ version\ 1\.([0-9]+)\. ]] && (( 10#${BASH_REMATCH[1]} >= 12 ))
        }

        julia_cmd=("${JULIA:-julia}")
        version="$(command -v "${julia_cmd[0]}" >/dev/null && "${julia_cmd[@]}" --version)" || version=""
        if ! compatible_julia "$version"; then
            if [[ -z "${JULIA:-}" ]] && command -v julialauncher >/dev/null &&
                juliaup_version="$(julialauncher +1.12 --version)" && compatible_julia "$juliaup_version"; then
                julia_cmd=(julialauncher +1.12)
            else
                printf 'Julia 1.12 or later 1.x is required (%s: %s).\n' "${julia_cmd[0]}" "${version:-version unavailable}" >&2
                printf 'Set JULIA to a compatible executable, or install the 1.12 channel with juliaup add 1.12 and put julialauncher on PATH.\n' >&2
                exit 1
            fi
        fi
        """)
        println(f, "\"\${julia_cmd[@]}\" --project=\"$project_path\" -t auto \"$runner_path\" params.dat 2>&1 | tee run.log")
    end
    chmod(run_script, 0o755)
    return nothing
end

function _write_run_all_script(parent_folder::String, parallel::Bool=false, parallel_jobs::Int=0)
    mkpath(parent_folder)
    run_script = joinpath(parent_folder, "run_all.sh")
    open(run_script, "w") do f
        println(f, "#!/usr/bin/env bash")
        println(f, "set -euo pipefail")
        println(f, "cd \"\$(dirname \"\$0\")\"")
        println(f, "shopt -s nullglob")
        if parallel
            println(f, "job_count=\"\${PARALLEL_JOBS:-$(parallel_jobs > 0 ? parallel_jobs : raw"\$(nproc)")}\"")
            println(f, "if [[ \"\$job_count\" != *[!0-9]* ]] && (( job_count > 0 )); then")
            println(f, "    printf 'Running */run.sh with up to %s parallel jobs\\n' \"\$job_count\"")
            println(f, "    run_scripts=(*/run.sh)")
            println(f, "    pids=()")
            println(f, "    status=0")
            println(f, "    active=0")
            println(f, "    for run_script in \"\${run_scripts[@]}\"; do")
            println(f, "        while (( active >= job_count )); do")
            println(f, "            wait -n || status=\$?")
            println(f, "            active=\$((active - 1))")
            println(f, "        done")
            println(f, "        printf 'Starting %s\\n' \"\${run_script%/run.sh}\"")
            println(f, "        bash \"\$run_script\" &")
            println(f, "        pids+=(\"\$!\")")
            println(f, "        active=\$((active + 1))")
            println(f, "    done")
            println(f, "    for pid in \"\${pids[@]}\"; do")
            println(f, "        wait \"\$pid\" || status=\$?")
            println(f, "    done")
            println(f, "    exit \"\$status\"")
            println(f, "else")
            println(f, "    printf 'Invalid PARALLEL_JOBS=%s; use a positive integer.\\n' \"\$job_count\" >&2")
            println(f, "    exit 2")
            println(f, "fi")
        else
            println(f, "for run_script in */run.sh; do")
            println(f, "    printf 'Running %s\\n' \"\${run_script%/run.sh}\"")
            println(f, "    bash \"\$run_script\"")
            println(f, "done")
        end
    end
    chmod(run_script, 0o755)
    return nothing
end

function _write_rabi_folder(;
    parent_folder::String, prefix::String, solver::String,
    N::Int, L::Int, J::Real, U_a::Real, U_b::Real, U_ab::Real,
    t::Real, h::Real, V0::Real, V0_recoil::Real, kL::Real,
    N1::Union{Nothing,Int}, mu::Union{Nothing,Float64}, ensemble::String,
    dmc_shift::Bool,
    nsweeps::Int, maxdims::Vector{Int}, cutoff::Real,
    unitcell_size::Int, max_occupancy::Int, nsteps_per_stage::Int,
    observable_param::String,
    extra_fields::Vector{Pair{String,Float64}}=Pair{String,Float64}[],
)
    n1_tag = N1 === nothing ? "" : @sprintf("_N1_%d", N1)
    mu_tag = mu === nothing ? "" : @sprintf("_mu%.6f", mu)
    unitcell_tag = solver == SOLVER_IDMRG ?
        @sprintf("_uc%d_nmax%d", unitcell_size, max_occupancy) : ""
    folder_name = @sprintf(
        "%s_%s_%s_N%d_L%d_J%.6f_U%.6f_Uab%.6f_t%.6f_h%.6f_V0%.6f",
        prefix, MODEL_RABI, solver, N, L, J, U_a, U_ab, t, h, V0_recoil,
    ) * n1_tag * mu_tag * unitcell_tag
    folder = _create_folder(parent_folder, folder_name)

    open(joinpath(folder, "params.dat"), "w") do f
        println(f, "model               $MODEL_RABI")
        println(f, "solver              $solver")
        println(f, "N                   $N")
        println(f, "L                   $L")
        @printf(f, "J                   %.12f\n", J)
        @printf(f, "U_a                 %.12f\n", U_a)
        @printf(f, "U_b                 %.12f\n", U_b)
        @printf(f, "U_ab                %.12f\n", U_ab)
        @printf(f, "t                   %.12f\n", t)
        @printf(f, "h                   %.12f\n", h)
        @printf(f, "V0                  %.12f\n", V0)
        @printf(f, "kL                  %.12f\n", kL)
        println(f, "dmc_shift           $dmc_shift")
        println(f, "ensemble            $ensemble")
        mu === nothing || @printf(f, "mu                  %.12f\n", mu)
        ensemble == ENSEMBLE_GRAND_CANONICAL && println(f, "max_particles       $N")
        _write_observables_param(f, observable_param)
        N1 === nothing || println(f, "N1                  $N1")
        for (key, val) in extra_fields
            @printf(f, "%-20s%.12f\n", key, val)
        end
        if solver == SOLVER_DMRG || solver == SOLVER_IDMRG
            println(f, "nsweeps             $nsweeps")
            println(f, "maxdims             $(join(maxdims, ","))")
            @printf(f, "cutoff              %.3e\n", cutoff)
            if solver == SOLVER_IDMRG
                println(f, "unitcell_size       $unitcell_size")
                println(f, "max_occupancy       $max_occupancy")
                println(f, "nsteps_per_stage    $nsteps_per_stage")
            end
        end
    end

    _write_run_script(folder)
    println("Created: $folder")
    return nothing
end

function _write_spin_rbh_folder(;
    parent_folder::String, prefix::String, model::String, solver::String,
    N::Int, L::Int, J::Real, U_a::Real, U_b::Real, U_ab::Real, t::Real, h::Real,
    Jxy::Real, Jz::Real, hx::Real, hz::Real, C::Real,
    V0_recoil::Real, kL::Real,
    nsweeps::Int, maxdims::Vector{Int}, cutoff::Real,
    unitcell_size::Int, nsteps_per_stage::Int,
    observable_param::String,
    extra_fields::Vector{Pair{String,Float64}}=Pair{String,Float64}[],
)
    unitcell_tag = solver == SOLVER_IDMRG ? @sprintf("_uc%d", unitcell_size) : ""
    folder_name = @sprintf(
        "%s_%s_%s_N%d_L%d_J%.6f_U%.6f_Uab%.6f_t%.6f_h%.6f",
        prefix, model, solver, N, L, J, U_a, U_ab, t, h,
    ) * unitcell_tag
    folder = _create_folder(parent_folder, folder_name)

    open(joinpath(folder, "params.dat"), "w") do f
        println(f, "model               $model")
        println(f, "coupling_source     $COUPLING_RBH")
        println(f, "solver              $solver")
        println(f, "N                   $N")
        println(f, "L                   $L")
        @printf(f, "J                   %.12f\n", J)
        @printf(f, "U_a                 %.12f\n", U_a)
        @printf(f, "U_b                 %.12f\n", U_b)
        @printf(f, "U_ab                %.12f\n", U_ab)
        @printf(f, "t                   %.12f\n", t)
        @printf(f, "h                   %.12f\n", h)
        @printf(f, "Jxy                 %.12f\n", Jxy)
        @printf(f, "Jz                  %.12f\n", Jz)
        @printf(f, "hx                  %.12f\n", hx)
        @printf(f, "hz                  %.12f\n", hz)
        @printf(f, "C                   %.12f\n", C)
        _write_observables_param(f, observable_param)
        if !isempty(extra_fields)
            @printf(f, "V0                  %.12f\n", V0_recoil)
            @printf(f, "kL                  %.12f\n", kL)
            for (key, val) in extra_fields
                @printf(f, "%-20s%.12f\n", key, val)
            end
        end
        if solver == SOLVER_DMRG || solver == SOLVER_IDMRG
            println(f, "nsweeps             $nsweeps")
            println(f, "maxdims             $(join(maxdims, ","))")
            @printf(f, "cutoff              %.3e\n", cutoff)
            if solver == SOLVER_IDMRG
                println(f, "unitcell_size       $unitcell_size")
                println(f, "nsteps_per_stage    $nsteps_per_stage")
            end
        end
    end

    _write_run_script(folder)
    println("Created: $folder")
    return nothing
end

function _write_spin_native_folder(;
    parent_folder::String, prefix::String, model::String, solver::String,
    L::Int, Jxy::Real, Jz::Real, hx::Real, hz::Real,
    nsweeps::Int, maxdims::Vector{Int}, cutoff::Real,
    unitcell_size::Int, nsteps_per_stage::Int,
    observable_param::String,
)
    unitcell_tag = solver == SOLVER_IDMRG ? @sprintf("_uc%d", unitcell_size) : ""
    folder_name = @sprintf(
        "%s_%s_%s_L%d_Jxy%.6f_Jz%.6f_hx%.6f_hz%.6f",
        prefix, model, solver, L, Jxy, Jz, hx, hz,
    ) * unitcell_tag
    folder = _create_folder(parent_folder, folder_name)

    open(joinpath(folder, "params.dat"), "w") do f
        println(f, "model               $model")
        println(f, "coupling_source     $COUPLING_NATIVE")
        println(f, "solver              $solver")
        println(f, "L                   $L")
        @printf(f, "Jxy                 %.12f\n", Jxy)
        @printf(f, "Jz                  %.12f\n", Jz)
        @printf(f, "hx                  %.12f\n", hx)
        @printf(f, "hz                  %.12f\n", hz)
        _write_observables_param(f, observable_param)
        if solver == SOLVER_DMRG || solver == SOLVER_IDMRG
            println(f, "nsweeps             $nsweeps")
            println(f, "maxdims             $(join(maxdims, ","))")
            @printf(f, "cutoff              %.3e\n", cutoff)
            if solver == SOLVER_IDMRG
                println(f, "unitcell_size       $unitcell_size")
                println(f, "nsteps_per_stage    $nsteps_per_stage")
            end
        end
    end

    _write_run_script(folder)
    println("Created: $folder")
    return nothing
end
