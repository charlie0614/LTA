import h5py
from scipy.cluster import hierarchy
from scipy.spatial.distance import pdist, squareform
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.transforms import Bbox
from sklearn.decomposition import PCA


# symptoms = ["abdomen_pain",
#             "arrhythmia",
#             "diarrhea",
#             "fatigue",
#             "headache",
#             "joint_muscle_pain",
#             "nausea",
#             "pms",
#             "shortness_of_breath",
#             "sleep_disorder",
#             "vertigo"
#             ]

symptoms = [
    "abdomen_pain",
    "arrhythmia",
    "back_pain",
    "chest_pain",
    "circulatory_problems",
    "concentration_problems",
    "diarrhea",
    "fainting_spell",
    "fatigue",
    "headache",
    "joint_muscle_pain",
    "light_sensitivity",
    "low_performance",
    "memory_impairment",
    "muscle_twitching",
    "muscle_weakness",
    "nausea",
    "pain_intercourse",
    "pms",
    "rapid_exhaustion",
    "sensory_disturbances",
    "shortness_of_breath",
    "sleep_disorder",
    "vertigo"]

symptoms = [s.replace("_", " ").title() for s in symptoms]
row_labels = symptoms
# row_labels = [f"{s} (≥ little)" for s in symptoms] + \
#     [f"{s} (strong)" for s in symptoms]


def build_state_feature_matrix(est_emission_list):
    state_vectors = []
    labels = []

    for model_id, model in enumerate(est_emission_list):
        for state_id in range(model.shape[2]):
            state_vectors.append(model[:, :, state_id])
            labels.append(f"M{model_id+3}_S{state_id}")

    X = np.array(state_vectors)
    return X, labels


def pairwise_wasserstein_distance(X):
    """
    Compute pairwise distances between state emission distributions.

    Parameters:
    X : array-like, shape (n_samples, n_categories, n_symptoms)
        Emission distributions for each state, category, and symptom.

    Returns:
    D : ndarray, shape (n_samples * (n_samples - 1) // 2,)
        Condensed pairwise distances, summed over symptoms.
    """
    from scipy.stats import wasserstein_distance

    X = np.asarray(X)
    n_samples, n_categories, n_symptoms = X.shape
    categories = np.arange(n_categories)
    D = np.zeros((n_samples, n_samples))

    for i in range(n_samples):
        for j in range(i + 1, n_samples):
            for symptom in range(n_symptoms):
                D[i, j] += wasserstein_distance(
                    categories,
                    categories,
                    u_weights=X[i, :, symptom],
                    v_weights=X[j, :, symptom],
                )
            D[j, i] = D[i, j]

    return squareform(D)


def compute_hierarch_clustering(corr_pairwdist,
                                methods=['single', 'complete', 'average',
                                         'weighted', 'centroid', 'median',
                                         'ward']):
    # NOTE: if changing method, pay attention to linkage methods;
    #       'centroid', 'median', and 'ward' are correctly defined only if
    #       Euclidean pairwise metric is used in distance matrix that we used as input.

    max_coph_corr_coeff = -1
    scores = dict()
    if not isinstance(methods, list):
        methods = [methods]

    for method in methods:
        cluster_hierarch = hierarchy.linkage(corr_pairwdist, method=method)
        coph_corr_coeff, coph_dist_mat = hierarchy.cophenet(
            cluster_hierarch, corr_pairwdist)
        scores[method] = coph_corr_coeff
        if coph_corr_coeff > max_coph_corr_coeff:
            max_coph_corr_coeff = coph_corr_coeff
            max_method = method
            max_coph_dist_mat = coph_dist_mat

    cluster_hierarch = hierarchy.linkage(corr_pairwdist, method=max_method)

    print(
        "Cophenetic correlation distance for method " + max_method + ": " +
        str(max_coph_corr_coeff))

    return cluster_hierarch, max_coph_dist_mat


sim_no = "age_sex_comorbidity_covs_fups_ordinal_ordinal"
with h5py.File(f"outputs/2026_07_20/est_emission_mats_{sim_no}.h5", "r") as f:
    est_emission_mat_list = [f[f'em_states_{i+1}'][:] for i in range(2, 10)]

state_feature_matrix, state_labels = build_state_feature_matrix(
    est_emission_mat_list)

# pdist liefert die condensed pairwise distance matrix, die
# hierarchy.linkage / hierarchy.cophenet erwarten
pairwdist = pairwise_wasserstein_distance(
    state_feature_matrix)

cluster_hierarch, coph_dist_mat = compute_hierarch_clustering(
    pairwdist, methods='complete')


# skip level 0 (= 1 - p_mild - p_strong)
levels = [1, 2]
level_names = ["Mildly affected", "Strongly affected"]
level_colors = ["#E08A00", "#B71C1C"]
n_levels = len(levels)

fig = plt.figure(figsize=(12, 15))
gs = fig.add_gridspec(
    1 + n_levels, 2,
    height_ratios=[1.2] + [1.7] * n_levels,
    width_ratios=[1, 0.03],
    hspace=0.1,
    wspace=0.02
)

ax_dendro = fig.add_subplot(gs[0, 0])
ax_spacer = fig.add_subplot(gs[0, 1])
ax_spacer.axis('off')

dendro = hierarchy.dendrogram(
    cluster_hierarch,
    labels=state_labels,
    leaf_rotation=90,
    ax=ax_dendro,
    color_threshold=0
)

ax_dendro.set_xticks([])

leaf_order = dendro['leaves']
labels_ordered = [state_labels[i] for i in leaf_order]

for i, k in enumerate(levels):
    ax_heatmap = fig.add_subplot(gs[1 + i, 0])
    ax_cbar = fig.add_subplot(gs[1 + i, 1])

    X_ordered = state_feature_matrix[leaf_order][:, k, :]
    cmap = LinearSegmentedColormap.from_list("", ["white", level_colors[i]])
    im = ax_heatmap.imshow(
        X_ordered.T,
        aspect='auto',
        cmap=cmap,
        vmin=0, vmax=1
    )

    ax_heatmap.set_yticks(range(state_feature_matrix.shape[2]))
    ax_heatmap.set_yticklabels(row_labels)
    ax_heatmap.set_title(level_names[i], loc='left', fontsize=11,
                         color=level_colors[i], fontweight='bold')

    if i == n_levels - 1:
        ax_heatmap.set_xticks(range(len(labels_ordered)))
        ax_heatmap.set_xticklabels(labels_ordered, rotation=90)
    else:
        ax_heatmap.set_xticks([])

    fig.colorbar(im, cax=ax_cbar)
fig.tight_layout()

plt.savefig("outputs/2026_07_20/clustering_ordinal.png",
            bbox_inches='tight', dpi=300)

# PCA of the states as a second visualization of the clustering.
# Each state is described by P(X >= k) per symptom (k = 1, 2): the Wasserstein distance used
# above is the sum of the absolute differences of exactly these cumulative probabilities,
# so states that are far apart for the clustering are also far apart here.
cumulative = np.cumsum(state_feature_matrix[:, ::-1, :], axis=1)[:, ::-1, :]   # P(X >= k), k = 0..J-1
pca_features = cumulative[:, 1:, :].reshape(len(state_labels), -1)            # without P(X >= 0) = 1

pca = PCA()
pca_scores = pca.fit_transform(pca_features)          # coordinates on all components (only PC1, PC2 plotted)

# states at (almost) the same position get one common label
merge_dist = 0.02 * np.ptp(pca_scores[:, 0])
groups = []
for i in range(len(state_labels)):
    for group in groups:
        if np.linalg.norm(pca_scores[i, :2] - pca_scores[group[0], :2]) < merge_dist:
            group.append(i)
            break
    else:
        groups.append([i])


# representative states: their emission profile is shown as a strip inside the map
representatives = ["M3_S1", "M9_S0", "M10_S9", "M6_S3", "M5_S0", "M9_S7", "M8_S1"]


def profile_strip(p_little, p_strong):
    """Emission profile as a 2 × n_symptoms image (exact probabilities, as in the heatmaps):
    top row P(little) white -> yellow, bottom row P(strong) white -> red."""
    rows = [LinearSegmentedColormap.from_list("", ["white", color])(p)[:, :3]
            for color, p in zip(level_colors, (p_little, p_strong))]
    return np.stack(rows)


fig_pca, ax_pca = plt.subplots(figsize=(15, 10))
points = pca_scores[:, :2]
ax_pca.scatter(points[:, 0], points[:, 1], color="#053D73", s=40, zorder=3)
x_range, y_range = np.ptp(points[:, 0]), np.ptp(points[:, 1])
ax_pca.set_xlim(points[:, 0].min() - 0.05 * x_range, points[:, 0].max() + 0.30 * x_range)   # room for labels / strips
ax_pca.set_ylim(points[:, 1].min() - 0.12 * y_range, points[:, 1].max() + 0.12 * y_range)
ax_pca.tick_params(labelsize=12)
ax_pca.set_xlabel(f"PC1", fontsize=14)
ax_pca.set_ylabel(f"PC2", fontsize=14)
ax_pca.set_title("States of all models (PCA of the emission probabilities)", fontsize=15)

# Labels and strips are placed where they cover nothing: taken holds the pixel boxes of
# everything drawn so far (labels, colour scales, strips).
renderer = fig_pca.canvas.get_renderer()
point_px = ax_pca.transData.transform(points)
taken = []


def is_free(box, own=()):
    """box overlaps nothing drawn so far and covers no point (except the points in own)"""
    return (not any(box.overlaps(b) for b in taken)
            and not any(box.padded(5).contains(px, py) for k, (px, py) in enumerate(point_px) if k not in own))


# labels: right of the point, left of it, then step by step further up / down (with a line to the point);
# if nothing is free, right of the point (last offset)
offsets = [(8, 0), (-8, 0)] + [(dx, 16 * step * sign) for step in range(1, 5) for sign in (1, -1) for dx in (8, -8)]
offsets.append((8, 0))
for group in groups:
    names = [state_labels[i] for i in group]
    label = "\n".join(", ".join(names[k:k + 3]) for k in range(0, len(names), 3))   # at most 3 states per line
    # anchor: the dot of the group closest to the group's centre (so a connecting line ends at a dot)
    anchor = min(points[group], key=lambda p: np.linalg.norm(p - points[group].mean(axis=0)))
    for n, (dx, dy) in enumerate(offsets):
        text = ax_pca.annotate(label, anchor, xytext=(dx, dy), textcoords="offset points",
                               fontsize=11, ha="left" if dx > 0 else "right", va="center",
                               arrowprops=dict(arrowstyle="-", color="#999999", lw=0.7) if dy else None)
        if is_free(text.get_window_extent(renderer), group) or n == len(offsets) - 1:
            break
        text.remove()
    taken.append(text.get_window_extent(renderer))

# colour scales of the strips (upper right)
for k, (color, name) in enumerate(zip(level_colors, ["P(little)", "P(strong)"])):
    cax = ax_pca.inset_axes([0.80, 0.95 - 0.08 * k, 0.17, 0.012])
    cmap = LinearSegmentedColormap.from_list("", ["white", color])
    fig_pca.colorbar(plt.cm.ScalarMappable(cmap=cmap, norm=plt.Normalize(0, 1)), cax=cax,
                     orientation="horizontal", ticks=[0, 0.5, 1])
    cax.set_title(name, fontsize=11, loc="left", pad=3)
    cax.tick_params(labelsize=10)
    taken.append(cax.get_tightbbox(renderer))

# profiles of the representative states: each strip at the free spot closest to its point
strip_w, strip_h = 0.20, 0.04           # in fractions of the map
spots = [Bbox.from_bounds(fx, fy, strip_w, strip_h).transformed(ax_pca.transAxes)   # candidate spots in pixels
         for fx in np.arange(0.01, 0.99 - strip_w, 0.01) for fy in np.arange(0.01, 0.99 - strip_h, 0.01)]
for name in representatives:
    i = state_labels.index(name)
    px, py = point_px[i]
    free = [s for s in spots if is_free(s.padded(4))]
    if not free:
        print(f"No free spot for the profile of {name}")
        continue
    strip = min(free, key=lambda s: np.hypot((s.x0 + s.x1) / 2 - px, (s.y0 + s.y1) / 2 - py))
    taken.append(strip.padded(4))

    ax_strip = ax_pca.inset_axes(strip.transformed(ax_pca.transAxes.inverted()).bounds)
    ax_strip.imshow(profile_strip(state_feature_matrix[i, 1, :], state_feature_matrix[i, 2, :]),
                    aspect="auto", interpolation="nearest")
    ax_strip.set(xticks=[], yticks=[])
    plt.setp(list(ax_strip.spines.values()), linewidth=0.6, color="#888888")

    # line from the point to the closest point of the strip
    line_end = ax_pca.transData.inverted().transform((np.clip(px, strip.x0, strip.x1), np.clip(py, strip.y0, strip.y1)))
    ax_pca.plot([points[i, 0], line_end[0]], [points[i, 1], line_end[1]], color="#888888", linewidth=0.8, zorder=1)

fig_pca.savefig("outputs/2026_07_20/clustering_ordinal_pca.png",
                bbox_inches='tight', dpi=300)
