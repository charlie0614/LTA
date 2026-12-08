# K-fold cross validation for choosing the number of states.
#
# Needs the preprocessed data with a "fold" column:
#   python preprocessing_combined.py --folds 5
# For every number of states and every fold k, the model is fitted on all folds != k
# and the negative log-likelihood is evaluated on fold k with the fitted parameters.
# Every patient is held out exactly once, so the held-out NLL summed over the folds
# is comparable across models (lower is better).
# In addition, the predicted shares of the ensemble are compared with the shares of fold k
# (share_error: the ensemble plot as a number).
#
# Run one job per number of states (or per number of states and fold):
#   julia evaluations/cross_validation.jl 5        # 5 states, all folds
#   julia evaluations/cross_validation.jl 5 2      # 5 states, fold 2 only
#   julia evaluations/cross_validation.jl          # everything, sequentially
# Each fit writes its own row to <out_dir>/fold_results/. When all jobs are done,
# evaluations/cv_model_selection.jl combines them and makes the model selection plots.

include("../src/LTA.jl")
include("../digihero_params.jl")
using .LTA
using CSV
using DataFrames
using JLD2
using Statistics
using Random
using PlotlyJS
using Plots

######### SETTINGS ##########

data_file = "data/DigiHero/2026-07-20_data_symptoms_DigiHero_Bonn_preprocessed_ordinal.csv"
out_dir = "outputs/2026_07_20/cross_validation/"
n_state_list = length(ARGS) >= 1 ? [parse(Int, ARGS[1])] : 3:10
n_starts = 10          # per fold; fewer than the full fit to keep the run time manageable
iterations = 500
est_seed = 1

covs = covariates_list_new_agegroups
time_labels = ["pcc_" * string(t) * "months_sym_" for t in 6:6:30]

######### DATA ##########

combined_all = CSV.read(data_file, DataFrame, missingstring=["", "NA"])
@assert "fold" in names(combined_all) "No fold column: run `python preprocessing_combined.py --folds 5` first"
folds = sort(unique(combined_all.fold))
fold_list = length(ARGS) >= 2 ? [parse(Int, ARGS[2])] : folds

# same column selection and row filter as LTA_DigiHero.jl
pattern = Regex(join(vcat(symptoms_list_ordinal, covs), "|"))
function prepare(df::DataFrame)
    d = select(df, names(df, pattern))
    d = d[:, 3:end]
    return filter(row -> !all(ismissing, row[Not(covs)]), d)
end

make_sim(d::DataFrame, n_states::Int, sim_no::String) = LTA.create_sim_mod_data(d;
    covs=covs, bins=String[], ordinals=symptoms_list_ordinal, conts=String[], visits=String[],
    labels=time_labels, n_states=n_states,
    covariate_tup=(initial=covs, trans=covs, em=[]),
    sim_no=sim_no, comments="")

n_categories(sim_output) = LTA.unpack(sim_output)[2].n_obs_tup.ordinal_categories
n_patients(sim_output) = LTA.unpack(sim_output)[2].N

# J is read off the data; every fold has to agree with the full data, otherwise
# the parameter vector of the training fit does not match the test data
J_full = n_categories(make_sim(prepare(combined_all), first(n_state_list), "cv_check"))

######### EVALUATION PLOTS PER FIT ##########

make_fit_plots = true   # the plots of LTA_DigiHero.jl for every (n_states, fold) fit
category_labels = ["0: not present", "1: little", "2: strong"]

function plot_fit(estimation_output, plot_dir::String, n_states::Int, test_sim::LTA.SimulationOutput,
    kept_params, kept_sim_props)
    mkpath(plot_dir)
    _, sim_params, _ = LTA.unpack(estimation_output)
    best_model_params = LTA.get_model_params(estimation_output, type="best_fitted")

    fig_ord = LTA.plot_ordinal_heatmaps(best_model_params;
        ordinal_labels=symptoms_list_ordinal, category_labels=category_labels)
    LTA.savefig_auto(fig_ord, plot_dir * "emission_matrix_ordinal.png")

    fig_ord_time = LTA.compare_estimation_2_data_fup(estimation_output; T=5, observation_type="ordinal",
        symptom_names=symptoms_list_ordinal, category_labels=category_labels)
    LTA.savefig_auto(fig_ord_time, plot_dir * "compare_est_2_data_ordinal.png")

    LTA.savefig_auto(LTA.waterfall_plot(estimation_output), plot_dir * "waterfall.png")

    rtrans_range = LTA.extract_rtrans_range(best_model_params.rho_trans, sim_params.covariate_mat)
    LTA.savefig_auto(LTA.plot_transition_matrices(best_model_params.beta_transition, rtrans_range),
        plot_dir * "transition_matrices_covs.png")
    LTA.savefig_auto(LTA.plot_initial_probs(best_model_params.beta_initial, rtrans_range),
        plot_dir * "initial_probs_covs.png")

    fig_uq = LTA.ensemble_uq_monthly_return_traces(estimation_output; T=5,
        symptom_names=symptoms_list_ordinal, observation_type="ordinal", true_observations=test_sim.observations, kept_params=kept_params, kept_sim_props=kept_sim_props)
    LTA.savefig_auto(fig_uq, plot_dir * "ensemble_uq_test_ordinal.png")

    fig_states = LTA.estimated_states_over_time(estimation_output; T=5, type="best_fitted", n_states=n_states)
    Plots.savefig(fig_states, plot_dir * "estimated_states_over_time.png")
end

######### ENSEMBLE ##########

# Ensemble of the fit (expensive selection), saved next to the fit and reused.
# kept_sim_props: category shares (symptoms × visits × categories) of the seed-1 simulation of every kept set.
function load_or_select_ensemble(estimation_output, kept_file::String)
    if isfile(kept_file)
        saved = load(kept_file)
        kept_params = saved["kept_params"]
        kept_sim_props = get(saved, "kept_sim_props", nothing)
        if isnothing(kept_sim_props)   # older files: simulate once and add them to the file
            kept_sim_props = [LTA.ensemble_sim_props(estimation_output,
                LTA.run_simulation_from_model_params(estimation_output; simulation_seed=1, T=5, model_params=p))
                for p in kept_params]
            save(kept_file, "kept_params", kept_params, "kept_sim_props", kept_sim_props)
        end
    else
        println("Selecting parameters")
        ensemble = LTA.get_ensemble_params(estimation_output; T=5)
        kept_params, kept_sim_props = ensemble.params, ensemble.sim_props
        save(kept_file, "kept_params", kept_params, "kept_sim_props", kept_sim_props)
    end
    return kept_params, kept_sim_props
end

# The ensemble plot as numbers: predicted shares (ensemble median) vs observed shares of the
# held-out fold, per symptom × visit × category.
#   share_mae:      mean absolute difference of the shares (0.02 = 2 percentage points)
#   share_coverage: fraction of the observed shares inside the ensemble band
function share_error(kept_sim_props, test_sim)
    true_props = LTA.get_ordinal_proportions(test_sim.observations.ordinal_observations, J_full)
    median_props, lower_props, upper_props = LTA.summarize_ordinal_sims(kept_sim_props)
    ok = .!isnan.(true_props) .& .!isnan.(median_props)   # no answers at that visit -> NaN
    return (share_mae=mean(abs.(median_props[ok] .- true_props[ok])),
        share_coverage=mean(lower_props[ok] .<= true_props[ok] .<= upper_props[ok]))
end

######### PATIENT LEVEL ##########

# Predictions for every held-out patient from the covariates and the visit only (not from the
# patient's answers). One row per answered question (missing = -1 is skipped):
#   p0, p1, p2: predicted probabilities of the answers 0 / 1 / 2
#               (initial probabilities × transition^(t-1) gives the states, then the emission probabilities)
#   sim_hit:    share of n_sims simulated answers (same covariates) that equal the observed answer
# Used in cv_model_selection.jl for the box plot (hits per patient) and the ROC curve.
function patient_predictions(params, test_sim; n_sims=10, T=5)
    Y = test_sim.observations.ordinal_observations                       # patients × visits × symptoms
    emission = LTA.get_ordinal_probs(params.emissions.beta_ordinal)      # states × symptoms × categories
    sim_params, sim_hyper = LTA.unpack(test_sim)
    cidx = LTA.convert_covariate_2_df_indices(sim_params.covariate_mat_headers, sim_hyper.covariate_tup)
    covariate_df = DataFrame(sim_params.covariate_mat, sim_params.covariate_mat_headers)

    # n_sims simulations of the whole held-out fold (same covariates), each patients × visits × symptoms
    Y_sim = map(1:n_sims) do seed
        Random.seed!(seed)
        _, observations = LTA.simulate(; model_params=params, covariate_df=covariate_df,
            covariate_tup=sim_hyper.covariate_tup, T=T)
        observations.ordinal_observations
    end

    predictions = DataFrame()
    for i in axes(Y, 1)
        x = sim_params.covariate_mat[i, :]
        state_probs = LTA.get_rho_beta_initial_states(params.beta_initial, params.rho_initial, x[cidx[:initial]])
        transition = LTA.get_rho_beta_transition_mat(params.beta_transition, params.rho_trans, x[cidx[:trans]])  # rows: from, columns: to
        for t in axes(Y, 2)
            t > 1 && (state_probs = transition' * state_probs)   # state probabilities at visit t
            for l in axes(Y, 3)
                Y[i, t, l] < 0 && continue
                p = emission[:, l, :]' * state_probs              # probabilities of the answers 0, 1, 2
                push!(predictions, (patient=i, visit=t, symptom=l, observed=Y[i, t, l],
                    p0=p[1], p1=p[2], p2=p[3],
                    sim_hit=mean(Ys[i, t, l] == Y[i, t, l] for Ys in Y_sim)))
            end
        end
    end
    return predictions
end

######### CROSS VALIDATION ##########

result_dir = out_dir * "fold_results/"
mkpath(result_dir)
prediction_dir = out_dir * "patient_predictions/"   # patient_predictions per fit, for cv_model_selection.jl
mkpath(prediction_dir)

for n_states in n_state_list, k in fold_list
    sim_no = string("cross_validation/", n_states, "states/fold", k)
    train_sim = make_sim(prepare(combined_all[combined_all.fold .!= k, :]), n_states, sim_no)
    test_sim = make_sim(prepare(combined_all[combined_all.fold .== k, :]), n_states, sim_no)
    @assert n_categories(train_sim) == n_categories(test_sim) == J_full "Fold $k does not contain all $J_full categories"

    # reuse finished fits, so an interrupted run can be restarted
    est_file = out_dir * string(n_states, "states/fold", k, "/estimation_output.jld2")
    if isfile(est_file)
        estimation_output = load(est_file, "estimation_output")
    else
        println("Fitting ", n_states, " states, fold ", k)
        estimation_output = LTA.run_estimation(train_sim; est_seed=est_seed, meth="BFGS",
            n_starts=n_starts, iterations=iterations)
        save(est_file, "estimation_output", estimation_output)
    end
    kept_params, kept_sim_props = load_or_select_ensemble(estimation_output,
        out_dir * string(n_states, "states/fold", k, "/kept_params.jld2"))
    make_fit_plots && plot_fit(estimation_output, out_dir * string(n_states, "states/fold", k, "/plots/"),
        n_states, test_sim, kept_params, kept_sim_props)

    best_params = LTA.get_model_params(estimation_output, type="best_fitted")
    params_vec = LTA.model_params_2_param_vec(best_params)

    # one file per fit, so parallel jobs never write to the same file
    row = DataFrame(n_states=n_states, fold=k, n_folds=length(folds),
        n_train=n_patients(train_sim), n_test=n_patients(test_sim),
        nll_train=minimum(estimation_output.fitted_log_lkl_list),
        nll_test=LTA.get_lkl_val(params_vec, test_sim))   # lambda = 0: plain negative log-likelihood
    row = hcat(row, DataFrame([share_error(kept_sim_props, test_sim)]))
    CSV.write(result_dir * string(n_states, "states_fold", k, ".csv"), row)

    predictions = patient_predictions(best_params, test_sim)
    insertcols!(predictions, 1, :n_states => n_states, :fold => k)
    CSV.write(prediction_dir * string(n_states, "states_fold", k, ".csv"), predictions)
end
