# Eigenvalue spectrum of the Hessian of the negative log-likelihood at the best fit,
# binary vs ordinal fit of the same data. Only the block of the initial and transition
# parameters is used (emissions held fixed), so both fits have the same parameters.
#
# Each eigenvector is a direction in parameter space, its eigenvalue the curvature of the
# likelihood in that direction:
#   large -> well determined by the data
#   ≈ 0   -> flat: the data cannot pin this combination of parameters down
#   < 0   -> not a minimum
# If the ordinal data carry more information, the ordinal eigenvalues should be larger.
# For the flattest directions we look at which parameters are involved 
# (initial / transition).

include("../src/LTA.jl")
using .LTA
using JLD2
using LinearAlgebra
using PlotlyJS

n_states = 3
sim_dir = string("outputs/2026_07_20/", n_states, "states/")
runs = (binary="age_sex_comorbidity_covs_fups", ordinal="age_sex_comorbidity_covs_fups_ordinal")
out_dir = sim_dir * "hessian/"
mkpath(out_dir)

######### HESSIAN AND EIGENVALUES PER FIT ##########

function hessian_eigen(run)
    fit_dir = sim_dir * run * "/results/"
    estimation_output = load(fit_dir * "estimates/est_output.jld2", "estimation_output")
    sim_output, sim_params, sim_hyper = LTA.unpack(estimation_output)
    best_params = LTA.get_model_params(estimation_output, type="best_fitted")
    # reference state: its initial/transition β are fixed to 0 and not in the parameter vector
    ref = sim_hyper.ref_state
    params_vec = LTA.model_params_2_param_vec(best_params; ini_ref_state=ref, tr_ref_state=ref)

    nll(p) = LTA.objective_func(p, sim_output=sim_output, lambda=0.0)
    println(run, ": NLL at the parameter vector ", nll(params_vec), ", fitted NLL ", minimum(estimation_output.fitted_log_lkl_list))

    # which parameter each entry of params_vec is (same order as in model_params_2_param_vec)
    em = best_params.emissions
    groups = vcat(
        fill("initial β", length(best_params.beta_initial[1:end .!= ref, :])),
        fill("transition β", length(best_params.beta_transition[1:end .!= ref, :, :])),
        fill("initial ρ", length(best_params.rho_initial)),
        fill("transition ρ", length(best_params.rho_trans)),
        fill("emission (binary)", haskey(em, :beta_bernoulli) ? length(em.beta_bernoulli) : 0),
        fill("emission η", haskey(em, :beta_ordinal) ? length(em.beta_ordinal.beta) : 0),
        fill("emission τ", haskey(em, :beta_ordinal) ? length(em.beta_ordinal.alpha) : 0))

    # the Hessian is expensive: computed once and saved next to the fit
    hessian_file = fit_dir * "estimates/hessian.jld2"
    if isfile(hessian_file)
        H = load(hessian_file, "hessian")
    else
        H = LTA.get_hessian(nll, params_vec)
        save(hessian_file, "hessian", H)
    end

    # only the initial and transition parameters (emissions are too different between the fits):
    # the curvature with the emissions held fixed at the best fit
    keep = .!startswith.(groups, "emission")
    eigenvalues, eigenvectors = eigen(Symmetric(H[keep, keep]))   # sorted, smallest first
    println(run, ": ", count(<(0), eigenvalues), " negative of ", length(eigenvalues), " eigenvalues, smallest ", eigenvalues[1:5])
    return (eigenvalues=eigenvalues, eigenvectors=eigenvectors, groups=groups[keep])
end

results = Dict(name => hessian_eigen(run) for (name, run) in pairs(runs))

######### PLOTS ##########

# spectra of both fits on a log scale (absolute values; negative ones as crosses)
traces = PlotlyJS.GenericTrace[]
for (name, color) in [(:binary, "#1f77b4"), (:ordinal, "#ff7f0e")]
    λ = results[name].eigenvalues
    negative = λ .< 0
    push!(traces, PlotlyJS.scatter(x=findall(.!negative), y=λ[.!negative], mode="markers",
        name=string(name), marker=PlotlyJS.attr(color=color)))
    any(negative) && push!(traces, PlotlyJS.scatter(x=findall(negative), y=-λ[negative], mode="markers",
        name=string(name, " (negative)"), marker=PlotlyJS.attr(color=color, symbol="x", size=10)))
end
p_spectrum = PlotlyJS.plot(traces,
    PlotlyJS.Layout(title="Hessian eigenvalues, $n_states states",
        xaxis=PlotlyJS.attr(title="Eigenvalue number (smallest first)"),
        yaxis=PlotlyJS.attr(title="|Eigenvalue|", type="log")))
PlotlyJS.savefig(p_spectrum, out_dir * "eigenvalues.png", width=900, height=500)

# per fit, 10 flattest directions: share of each parameter group in the eigenvector (squared entries sum to 1)
flattest = 1:10
for name in keys(runs)
    r = results[name]
    p_groups = PlotlyJS.plot([PlotlyJS.bar(x=collect(flattest), y=[sum(r.eigenvectors[r.groups .== g, i] .^ 2) for i in flattest], name=g)
                              for g in unique(r.groups)],
        PlotlyJS.Layout(barmode="stack", title="Parameters in the flattest directions, $name, $n_states states",
            xaxis=PlotlyJS.attr(title="Eigenvalue number (smallest first)", dtick=1),
            yaxis=PlotlyJS.attr(title="Share of the direction")))
    PlotlyJS.savefig(p_groups, out_dir * "flattest_directions_$name.png", width=900, height=500)
end
