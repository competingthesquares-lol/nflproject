"""Cluster wide receivers with Huber-loss multilinear PCA and Ward linkage.

Install with: python -m pip install numpy pandas scipy scikit-learn matplotlib
Run with: python wr_mpca_cluster.py wr_route_player_summary.csv

Outputs include player labels and MPCA scores, route-level cluster profiles,
a silhouette scan, mode loadings, route baselines, and two plots.
Run --help for controls.
"""

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import cut_tree, dendrogram, linkage
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score


METRICS = ("route_frequency", "separation_at_pass_forward", "cushion")
KEY = ["nfl_id", "route_ran"]
COUNTS = ["route_count", "total_routes_ran"]


def load_routes(path, position_column):
    routes = pd.read_csv(path, dtype={"nfl_id": "string", "route_ran": "string"})
    required = set(KEY + COUNTS + list(METRICS[1:]))
    if missing := required.difference(routes.columns):
        raise ValueError(f"Missing columns: {', '.join(sorted(missing))}")
    if position_column is None:
        columns = {column.lower(): column for column in routes.columns}
        position_column = next(
            (columns[name] for name in ("position", "player_position", "pos") if name in columns),
            None,
        )
    if position_column is not None:
        if position_column not in routes.columns:
            raise ValueError(f"Position column not found: {position_column}")
        roles = routes[position_column].astype("string").str.upper().str.replace(r"[^A-Z]", "", regex=True)
        wr_roles = {"WR", "SLOT", "SLOTWR", "WRSLOT", "WIDERECEIVER", "SLOTWIDERECEIVER"}
        receiver_ids = routes.loc[roles.isin(wr_roles), "nfl_id"].dropna().unique()
        routes = routes[routes["nfl_id"].isin(receiver_ids)]
        if routes.empty:
            raise ValueError(f"No WR or slot WR labels found in {position_column}.")
    if routes[KEY].isna().any().any() or routes.duplicated(KEY).any():
        raise ValueError("Expected one row per receiver and route type, with both IDs present.")

    for column in COUNTS + list(METRICS[1:]):
        routes[column] = pd.to_numeric(routes[column], errors="raise")
    counts = routes[COUNTS].to_numpy(dtype=float)
    if not np.isfinite(counts).all() or (counts < 0).any() or (counts % 1 != 0).any():
        raise ValueError("Route counts and totals must be finite nonnegative integers.")
    if np.isinf(routes[list(METRICS[1:])].to_numpy(dtype=float)).any():
        raise ValueError("Separation and cushion must be finite or missing.")
    grouped = routes.groupby("nfl_id")
    totals = grouped["total_routes_ran"].first()
    if (
        grouped["total_routes_ran"].nunique().gt(1).any()
        or not grouped["route_count"].sum().eq(totals).all()
        or totals.le(0).any()
    ):
        raise ValueError("Each receiver's route counts must sum to a consistent positive total.")
    return routes, totals, position_column


def player_tensor(routes, totals, eligible, min_route_reps):
    route_types = sorted(routes.loc[routes["nfl_id"].isin(totals.index[eligible]), "route_ran"].unique())

    def pivot(column):
        return routes.pivot(index="nfl_id", columns="route_ran", values=column).reindex(
            index=totals.index, columns=route_types
        )

    counts = pivot("route_count").fillna(0)
    frequency = counts.div(totals, axis=0)
    # Square roots give route usage a Hellinger geometry and preserve zero shares.
    channels = [np.sqrt(frequency.to_numpy())]
    profiles = {"route_frequency": frequency.loc[eligible]}
    baselines = pd.DataFrame(index=pd.Index(route_types, name="route_ran"))
    for metric in METRICS[1:]:
        minimum = min_route_reps if metric == "separation_at_pass_forward" else 1
        observed = pivot(metric).where(counts >= minimum)
        baseline = observed.loc[eligible].mean(axis=0)
        baselines[f"mean_{metric}"] = baseline
        baselines[f"observed_players_{metric}"] = observed.loc[eligible].count()
        # Imputing a route mean gives zero after subtracting that mean.
        # A route with no usable training observations adds no signal in this channel.
        channels.append(observed.sub(baseline).fillna(0).to_numpy())
        profiles[metric] = observed.loc[eligible]

    tensor = np.stack(channels, axis=2)
    tensor -= tensor[eligible].mean(axis=0, keepdims=True)
    # Equalize aggregate variation across the three channels before MPCA.
    norms = np.sqrt(np.square(tensor[eligible]).sum(axis=(0, 1), keepdims=True))
    tensor /= np.where(norms > 0, norms, 1)
    return tensor, profiles, baselines


def leading_basis(tensor, mode, rank):
    unfolded = np.moveaxis(tensor, mode, 0)
    matrix = unfolded.reshape(unfolded.shape[0], -1)
    return np.linalg.svd(matrix, full_matrices=False)[0][:, :rank]


def robust_mpca(tensor, eligible, route_rank, metric_rank, huber_k, max_iter):
    """Fit a two-mode Tucker model with a Huber loss on each tensor cell."""
    training = tensor[eligible]
    route_basis = leading_basis(training, 1, route_rank)
    metric_basis = leading_basis(training, 2, metric_rank)
    coefficients = route_basis.T @ training @ metric_basis
    fitted = route_basis @ coefficients @ metric_basis.T
    residual = training - fitted

    # Set one Huber threshold per metric from pilot residuals. The RMS floor
    # keeps the threshold usable when many residuals are exactly zero.
    residual_median = np.median(residual, axis=(0, 1))
    mad = np.median(np.abs(residual - residual_median), axis=(0, 1))
    rms = np.sqrt(np.mean(training ** 2, axis=(0, 1)))
    delta = huber_k * np.maximum(1.4826 * mad, 0.1 * rms)

    total_variation = np.square(training).sum()
    if total_variation == 0:
        raise ValueError("The tensor has no usable variation.")

    def huber_loss(residuals):
        linear = np.maximum(np.abs(residuals) - delta, 0)
        return np.sum(0.5 * np.minimum(np.abs(residuals), delta) ** 2 + delta * linear)

    objective = huber_loss(residual)
    converged = False
    for iteration in range(1, max_iter + 1):
        # Majorize the Huber loss by a squared-error step on a clipped target.
        # Each SVD minimizes that surrogate in one mode with the other fixed.
        target = fitted + np.clip(residual, -delta, delta)
        route_basis = leading_basis(target @ metric_basis, 1, route_rank)
        metric_basis = leading_basis(route_basis.T @ target, 2, metric_rank)
        coefficients = route_basis.T @ target @ metric_basis
        fitted = route_basis @ coefficients @ metric_basis.T
        residual = training - fitted
        updated_objective = huber_loss(residual)
        if abs(objective - updated_objective) <= 1e-6 * max(objective, np.finfo(float).eps):
            converged = True
            break
        objective = updated_objective

    scores = route_basis.T @ tensor @ metric_basis
    scores[eligible] = coefficients
    if (~eligible).any():
        held_out = tensor[~eligible]
        held_scores = scores[~eligible]
        for _ in range(max_iter):
            residuals = held_out - route_basis @ held_scores @ metric_basis.T
            step = route_basis.T @ np.clip(residuals, -delta, delta) @ metric_basis
            held_scores += step
            if np.linalg.norm(step) <= 1e-6 * max(np.linalg.norm(held_scores), 1e-12):
                break
        scores[~eligible] = held_scores

    centered = coefficients - coefficients.mean(axis=0)
    if np.square(centered).sum() <= np.finfo(float).eps * total_variation:
        raise ValueError("The retained MPCA components have no usable variation.")
    return scores.reshape(len(tensor), -1), route_basis, metric_basis, iteration, converged


def cluster_players(scores, requested_k, max_k, min_cluster_size):
    tree = linkage(scores, method="ward")
    n_players = len(scores)
    candidates = set(range(2, min(max_k, n_players - 1) + 1))
    if requested_k is not None:
        candidates.add(requested_k)
    scan = []
    labels_by_k = {}
    for k in sorted(candidates):
        labels = cut_tree(tree, n_clusters=k).ravel()
        sizes = np.bincount(labels)
        labels_by_k[k] = labels
        score = silhouette_score(scores, labels) if 2 <= len(sizes) < n_players else np.nan
        scan.append({
            "clusters": k,
            "silhouette": score,
            "smallest_cluster": sizes.min(),
            "eligible": sizes.min() >= min_cluster_size and np.isfinite(score),
        })
    scan = pd.DataFrame(scan)
    if requested_k is None:
        eligible = scan.loc[scan["eligible"]]
        if eligible.empty:
            raise ValueError("No eligible split. Try a lower --min-cluster-size or set --clusters.")
        requested_k = int(eligible.loc[eligible["silhouette"].idxmax(), "clusters"])
    labels = labels_by_k[requested_k]
    # Name the largest group 1, breaking size ties by first receiver in index order.
    sizes = np.bincount(labels)
    first_occurrence = np.unique(labels, return_index=True)[1]
    order = sorted(range(len(sizes)), key=lambda label: (-sizes[label], first_occurrence[label]))
    mapping = {label: index for index, label in enumerate(order, start=1)}
    return np.array([mapping[label] for label in labels]), tree, scan, requested_k


def write_outputs(directory, players, profiles, baselines, route_basis, metric_basis, tree, scan):
    directory.mkdir(parents=True, exist_ok=True)
    players.to_csv(directory / "players.csv")
    scan.to_csv(directory / "silhouette.csv", index=False)
    baselines.to_csv(directory / "route_baselines.csv")

    summary = players.groupby("cluster").size().rename("players").to_frame()
    for metric, table in profiles.items():
        by_cluster = table.groupby(players["cluster"])
        means = by_cluster.mean().add_prefix(f"mean_{metric}_")
        summary = summary.join(means)
        if metric != "route_frequency":
            coverage = by_cluster.count().add_prefix(f"observed_players_{metric}_")
            summary = summary.join(coverage)
    summary.to_csv(directory / "cluster_profiles.csv")

    for name, basis, index in (
        ("route", route_basis, profiles["route_frequency"].columns),
        ("metric", metric_basis, METRICS),
    ):
        columns = [f"{name}_component_{i}" for i in range(1, basis.shape[1] + 1)]
        pd.DataFrame(basis, index=index, columns=columns).to_csv(
            directory / f"{name}_loadings.csv", index_label=name
        )

    fig, ax = plt.subplots(figsize=(12, 5))
    dendrogram(tree, ax=ax, no_labels=True, color_threshold=0, above_threshold_color="#315E87")
    ax.set(title="Ward hierarchy of receiver profiles", xlabel="Receivers", ylabel="Merge distance")
    fig.tight_layout()
    fig.savefig(directory / "dendrogram.png", dpi=160)
    plt.close(fig)


def plot_players(path, scores, eligible, labels, min_routes):
    """Project the MPCA scores into two dimensions for display."""
    dimensions = min(2, scores.shape[1])
    projection = PCA(n_components=dimensions, svd_solver="full").fit(scores[eligible])
    points = projection.transform(scores)
    x = points[:, 0]
    y = points[:, 1] if dimensions == 2 else np.zeros(len(points))
    explained = projection.explained_variance_ratio_

    fig, ax = plt.subplots(figsize=(9, 6), layout="constrained")
    ax.set_title("Wide receiver route profiles", loc="left", fontsize=17, fontweight="bold", pad=30)
    ax.text(0, 1.025, f"{len(scores)} receivers  •  Robust MPCA + Ward  •  "
            f"Clustered receivers ran ≥ {min_routes} routes",
            transform=ax.transAxes, color="#475569", fontsize=10)
    ax.set_axisbelow(True)
    ax.grid(color="#E2E8F0", linewidth=0.7)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    for spine in ("left", "bottom"):
        ax.spines[spine].set_color("#94A3B8")

    excluded = ~eligible
    if excluded.any():
        ax.scatter(x[excluded], y[excluded], s=30, facecolors="none", edgecolors="#8793A4",
                   linewidths=0.9, alpha=0.75, label=f"Below route minimum ({excluded.sum()})")
    clusters = np.unique(labels)
    colors = plt.get_cmap("tab10" if len(clusters) <= 10 else "tab20")
    for index, cluster in enumerate(clusters):
        members = labels == cluster
        color = colors(index) if len(clusters) <= colors.N else plt.get_cmap("hsv")(index / len(clusters))
        ax.scatter(x[eligible][members], y[eligible][members], s=47, color=color,
                   edgecolors="white", linewidths=0.5, alpha=0.9,
                   label=f"Cluster {cluster} ({members.sum()})")

    ax.set_xlabel(f"Display PC 1 ({explained[0]:.1%} of MPCA score variance)")
    if dimensions == 2:
        ax.set_ylabel(f"Display PC 2 ({explained[1]:.1%})")
        ax.set_aspect("equal", adjustable="datalim")
    else:
        ax.set_yticks([])
    handles, names = ax.get_legend_handles_labels()
    if excluded.any():
        handles, names = handles[1:] + handles[:1], names[1:] + names[:1]
    ax.legend(handles, names, loc="upper left", bbox_to_anchor=(1.02, 1), frameon=False,
              ncols=1 if len(handles) <= 12 else 2)
    fig.savefig(path, dpi=180)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(
        description=__doc__.splitlines()[0], formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    parser.add_argument("csv", type=Path)
    parser.add_argument("--out", type=Path, default=Path("wr_clusters"))
    parser.add_argument("--min-routes", type=int, default=100, help="Minimum routes per receiver")
    parser.add_argument("--position-column", help="Column with WR or slot WR labels")
    parser.add_argument("--min-route-reps", type=int, default=5,
                        help="Minimum repetitions to use a receiver's separation for a route")
    parser.add_argument("--huber-k", type=float, default=1.345, help="Huber threshold multiplier")
    parser.add_argument("--max-iter", type=int, default=500, help="Maximum robust MPCA iterations")
    parser.add_argument("--route-rank", type=int, default=5, help="Retained route dimensions")
    parser.add_argument("--metric-rank", type=int, default=2, help="Retained metric dimensions")
    parser.add_argument("--clusters", type=int, help="Fixed Ward cut, overriding silhouette selection")
    parser.add_argument("--max-k", type=int, default=8, help="Maximum k in the silhouette scan")
    parser.add_argument("--min-cluster-size", type=int, default=3, help="Minimum size for automatic cuts")
    args = parser.parse_args()
    if min(args.min_routes, args.min_cluster_size, args.min_route_reps, args.max_iter) < 1 or args.max_k < 2:
        parser.error("Minimum counts must be positive and --max-k must be at least 2.")
    if not np.isfinite(args.huber_k) or args.huber_k <= 0:
        parser.error("--huber-k must be finite and positive.")

    try:
        routes, all_totals, position_column = load_routes(args.csv, args.position_column)
        eligible = all_totals.ge(args.min_routes).to_numpy()
        totals = all_totals[eligible]
        if len(totals) < 3:
            raise ValueError("At least three eligible receivers are needed.")
        if args.clusters is not None and not 2 <= args.clusters < len(totals):
            raise ValueError("--clusters must be between 2 and the eligible receiver count minus 1.")

        tensor, profiles, baselines = player_tensor(routes, all_totals, eligible, args.min_route_reps)
        if not 1 <= args.route_rank <= min(tensor.shape[1], len(totals) * args.metric_rank):
            raise ValueError("--route-rank exceeds the available route-mode dimensions.")
        if not 1 <= args.metric_rank <= min(tensor.shape[2], len(totals) * args.route_rank):
            raise ValueError("--metric-rank exceeds the available metric-mode dimensions.")
        scores, route_basis, metric_basis, iterations, converged = robust_mpca(
            tensor, eligible, args.route_rank, args.metric_rank, args.huber_k, args.max_iter
        )
        labels, tree, scan, k = cluster_players(scores[eligible], args.clusters, args.max_k, args.min_cluster_size)
    except (ValueError, OSError) as error:
        parser.error(str(error))

    columns = [f"route_pc_{i}_metric_pc_{j}"
               for i in range(1, route_basis.shape[1] + 1)
               for j in range(1, metric_basis.shape[1] + 1)]
    players = pd.DataFrame(scores[eligible], index=totals.index, columns=columns)
    players.insert(0, "total_routes_ran", totals)
    players.insert(0, "cluster", labels)
    write_outputs(args.out, players, profiles, baselines, route_basis, metric_basis, tree, scan)
    plot_players(args.out / "player_clusters.png", scores, eligible, labels, args.min_routes)
    score = scan.loc[scan["clusters"].eq(k), "silhouette"].item()
    if position_column is None:
        print("No position column found; treating the input as a prefiltered receiver summary.")
    else:
        print(f"Selected WR and slot WR receivers using {position_column}.")
    print(f"Fitted on {len(totals)}/{len(all_totals)} receivers with at least {args.min_routes} routes.")
    status = "converged" if converged else "reached the iteration limit"
    print(f"Robust MPCA {status} after {iterations} iterations.")
    print(f"Ward cut: {k} clusters, silhouette {score:.3f}.")
    print(f"Cluster sizes: {players['cluster'].value_counts().sort_index().to_dict()}")
    print(f"Outputs: {args.out}")


if __name__ == "__main__":
    main()
