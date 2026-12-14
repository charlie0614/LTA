# Model selection from the K-fold cross validation.
#
# Run after all jobs of evaluations/cross_validation.jl are done. Reads the per-fit
# results from <out_dir>/fold_results/ and <out_dir>/patient_predictions/ and writes
# cv_folds.csv, cv_summary.csv and the model selection plots to <out_dir>.

using CSV
using DataFrames
using Statistics
using Distributions   # TDist for the paired t-test
using PlotlyJS

out_dir = "outputs/2026_07_20/cross_validation/"   # same as in cross_validation.jl

######### COLLECT RESULTS ##########

result_files = filter(f -> endswith(f, ".csv"), readdir(out_dir * "fold_results/", join=true))
results = sort(reduce(vcat, CSV.read.(result_files, DataFrame); cols=:union), [:n_states, :fold])   # :union: older results have no share columns
CSV.write(out_dir * "cv_folds.csv", results)

# the summed held-out NLL is only comparable when every patient was held out once,
# so number of states with missing folds (job not finished or failed) are dropped
n_folds = only(unique(results.n_folds))
complete = combine(groupby(results, :n_states), :fold => (f -> length(unique(f)) == n_folds) => :complete)
for s in complete.n_states[.!complete.complete]
    @warn "$s states: only folds $(sort(results.fold[results.n_states .== s])) of $n_folds done, left out"
end
results = results[in(complete.n_states[complete.complete]).(results.n_states), :]

######### SUMMARY ##########

cv_summary = combine(groupby(results, :n_states),
    :nll_test => sum => :nll_test_total,
    [:nll_test, :n_test] => ((l, n) -> sum(l) / sum(n)) => :nll_test_per_patient,
    [:nll_test, :n_test] => ((l, n) -> std(l ./ n)) => :sd_across_folds)

# predicted vs observed shares of the held-out folds (see share_error in cross_validation.jl), mean over folds
has_shares = "share_mae" in names(results)
if has_shares
    shares = combine(groupby(results, :n_states),
        :share_mae => (x -> mean(skipmissing(x))) => :share_mae,
        :share_mae => (x -> std(skipmissing(x))) => :share_mae_sd,
        :share_coverage => (x -> mean(skipmissing(x))) => :share_coverage)
    cv_summary = innerjoin(cv_summary, shares, on=:n_states)
end
CSV.write(out_dir * "cv_summary.csv", cv_summary)
println(cv_summary)

######### PAIRED T-TEST: k vs k+1 STATES ##########

# Per fold, k and k+1 states are evaluated on the same held-out patients, so the folds are paired:
# d = NLL per patient with k states - NLL per patient with k+1 states (d > 0: k+1 states better).
# One-sided paired t-test, H0: k+1 states are not better (mean(d) <= 0), H1: k+1 states are better (mean(d) > 0).
# t = mean(d) / (sd(d) / sqrt(K)), K - 1 degrees of freedom, p = P(T >= t): right tail only, signed t.
state_list = sort(unique(results.n_states))
paired_tests = DataFrame()
for (k, k_next) in zip(state_list[1:end-1], state_list[2:end])
    a = sort(results[results.n_states .== k, :], :fold)
    b = sort(results[results.n_states .== k_next, :], :fold)
    d = a.nll_test .- b.nll_test
    t = mean(d) / (std(d) / sqrt(length(d)))
    push!(paired_tests, (step="$k → $k_next", mean_improvement=mean(d),
        folds_better="$(count(>(0), d)) of $(length(d))", t=t, p_value=ccdf(TDist(length(d) - 1), t)))
end
CSV.write(out_dir * "cv_paired_tests.csv", paired_tests)
println(paired_tests)

######### MODEL SELECTION PLOTS ##########

xaxis = PlotlyJS.attr(title="Number of states", tickmode="linear", dtick=1)

# total held-out NLL. Line instead of bars: bars start at 0, so the small differences would not be visible
p_total = PlotlyJS.plot(PlotlyJS.scatter(x=cv_summary.n_states, y=cv_summary.nll_test_total, mode="lines+markers"),
    PlotlyJS.Layout(title="$n_folds-fold cross validation", xaxis=xaxis,
        yaxis=PlotlyJS.attr(title="Held-out NLL (sum over folds)"), width=800, height=500))
PlotlyJS.savefig(p_total, out_dir * "cv_nll_total.png", width=800, height=500)

# per patient: mean ± sd across folds, single folds as faint lines, training NLL for the overfitting gap
results.nll_test_pp = results.nll_test ./ results.n_test
results.nll_train_pp = results.nll_train ./ results.n_train
traces = PlotlyJS.GenericTrace[]
for k in sort(unique(results.fold))
    r = results[results.fold .== k, :]
    push!(traces, PlotlyJS.scatter(x=r.n_states, y=r.nll_test_pp, mode="lines+markers",
        line=PlotlyJS.attr(color="lightgray"), marker=PlotlyJS.attr(color="lightgray"),
        name="fold $k", showlegend=false))
end
train_summary = combine(groupby(results, :n_states), :nll_train_pp => mean => :nll_train_pp)
push!(traces, PlotlyJS.scatter(x=train_summary.n_states, y=train_summary.nll_train_pp,
    mode="lines+markers", line=PlotlyJS.attr(dash="dash"), name="training"))
push!(traces, PlotlyJS.scatter(x=cv_summary.n_states, y=cv_summary.nll_test_per_patient,
    error_y=PlotlyJS.attr(type="data", array=cv_summary.sd_across_folds, visible=true),
    mode="lines+markers", name="held-out (mean ± sd over folds)"))
p_pp = PlotlyJS.plot(traces, PlotlyJS.Layout(title="$n_folds-fold cross validation",
    xaxis=xaxis, yaxis=PlotlyJS.attr(title="NLL per patient"), width=900, height=500))
PlotlyJS.savefig(p_pp, out_dir * "cv_nll_per_patient.png", width=900, height=500)

# shares: mean absolute error in percentage points (mean ± sd over folds), coverage of the ensemble band
if has_shares
    p_mae = PlotlyJS.plot(PlotlyJS.scatter(x=cv_summary.n_states, y=100 .* cv_summary.share_mae,
            error_y=PlotlyJS.attr(type="data", array=100 .* cv_summary.share_mae_sd, visible=true),
            mode="lines+markers"),
        PlotlyJS.Layout(title="$n_folds-fold cross validation: predicted vs observed shares", xaxis=xaxis,
            yaxis=PlotlyJS.attr(title="Mean absolute error (percentage points)"), width=800, height=500))
    PlotlyJS.savefig(p_mae, out_dir * "cv_share_error.png", width=800, height=500)

    p_cov = PlotlyJS.plot(PlotlyJS.scatter(x=cv_summary.n_states, y=100 .* cv_summary.share_coverage,
            mode="lines+markers"),
        PlotlyJS.Layout(title="$n_folds-fold cross validation: observed shares inside the ensemble band", xaxis=xaxis,
            yaxis=PlotlyJS.attr(title="Coverage (%)", range=[0, 100]), width=800, height=500))
    PlotlyJS.savefig(p_cov, out_dir * "cv_share_coverage.png", width=800, height=500)
end

######### PATIENT LEVEL ##########
# predictions from covariates and visit only (see patient_predictions in cross_validation.jl)

min_answers = 10   # patients with fewer answered questions are left out of the box plot (too noisy)

# ROC: for every threshold, which share of the positives / negatives has a score above it
function roc_curve(score, positive)
    thresholds = [Inf; sort(unique(score), rev=true)]
    tpr = [mean(score[positive] .>= th) for th in thresholds]    # true positive rate
    fpr = [mean(score[.!positive] .>= th) for th in thresholds]  # false positive rate
    return fpr, tpr
end

prediction_files = filter(f -> endswith(f, ".csv"), readdir(out_dir * "patient_predictions/", join=true))
if !isempty(prediction_files)
    predictions = reduce(vcat, CSV.read.(prediction_files, DataFrame))
    predictions = predictions[in(cv_summary.n_states).(predictions.n_states), :]   # complete numbers of states only
    state_list = sort(unique(predictions.n_states))

    # box plot: % of the patient's answers where the simulated answer = the observed answer
    per_patient = combine(groupby(predictions, [:n_states, :fold, :patient]),
        :sim_hit => mean => :hit_rate, nrow => :n_answers)
    println("Box plot: left out ", sum(per_patient.n_answers .< min_answers), " of ", nrow(per_patient),
        " patients (summed over models) with fewer than $min_answers answers")
    per_patient = per_patient[per_patient.n_answers .>= min_answers, :]
    p_box = PlotlyJS.plot([PlotlyJS.box(y=100 .* per_patient.hit_rate[per_patient.n_states .== s], name=string(s))
                           for s in state_list],
        PlotlyJS.Layout(title="$n_folds-fold cross validation: simulated vs observed answers per patient",
            xaxis=xaxis, yaxis=PlotlyJS.attr(title="Answers right per patient (%)"), showlegend=false,
            width=900, height=500))
    PlotlyJS.savefig(p_box, out_dir * "cv_patient_hits.png", width=900, height=500)

    # ROC: symptom present (answer 1 or 2) vs absent (0), score = predicted probability of not 0
    roc_traces = PlotlyJS.GenericTrace[PlotlyJS.scatter(x=[0, 1], y=[0, 1], mode="lines",
        line=PlotlyJS.attr(dash="dash", color="gray"), name="chance")]
    for s in state_list
        r = predictions[predictions.n_states .== s, :]
        fpr, tpr = roc_curve(1 .- r.p0, r.observed .>= 1)
        push!(roc_traces, PlotlyJS.scatter(x=fpr, y=tpr, mode="lines", name="$s states"))
    end
    p_roc = PlotlyJS.plot(roc_traces,
        PlotlyJS.Layout(title="$n_folds-fold cross validation: symptom present vs absent",
            xaxis=PlotlyJS.attr(title="False positive rate"), yaxis=PlotlyJS.attr(title="True positive rate"),
            width=700, height=600))
    PlotlyJS.savefig(p_roc, out_dir * "cv_roc_present.png", width=700, height=600)

    # summary: mean % hits over patients per number of states
    patient_summary = combine(groupby(per_patient, :n_states), :hit_rate => mean => :patient_hit_rate)
    cv_summary = innerjoin(cv_summary, patient_summary, on=:n_states)
    CSV.write(out_dir * "cv_summary.csv", cv_summary)
    println(cv_summary)
end
