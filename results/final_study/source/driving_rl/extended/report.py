"""Learning diagnostics for historical runs and the new algorithm comparisons."""  # Describe this operation for readers and help().

import csv  # Make csv available for this file's calculations and workflow.
import html  # Make html available for this file's calculations and workflow.
import json  # Make json available for this file's calculations and workflow.
from pathlib import Path  # Make Path available for this file's calculations and workflow.
import numpy as np  # Make numpy available for this file's calculations and workflow.
import matplotlib  # Make matplotlib available for this file's calculations and workflow.
matplotlib.use("Agg")  # Matplotlib.use applied to 'agg'.
from matplotlib import pyplot as plt  # Make pyplot available for this file's calculations and workflow.
from .training import save_json  # Make save_json available for this file's calculations and workflow.


def read_csv(path):  # Define the read csv operation used by this workflow.
    with Path(path).open() as file:  # Keep this temporary context active during the enclosed work, then clean it up.
        return list(csv.DictReader(file))  # Return list applied to csv.DictReader applied to file.


def moving_mean(values, width=100):  # Use only the current and previous episodes; do not smooth with future outcomes.
    """Use only the current and previous episodes; do not smooth with future outcomes."""  # Describe this operation for readers and help().
    values = np.asarray(values, dtype=float)  # Set values to values as a numerical array/tensor for batch calculations.
    sums = np.concatenate(([0.0], np.cumsum(values)))  # Set sums to np.concatenate applied to 0.0, np.cumsum applied to values.
    ends = np.arange(1, len(values) + 1)  # Set ends to np.arange applied to 1, (the number of entries in values plus 1).
    starts = np.maximum(0, ends - width)  # Set starts to the elementwise larger values from 0, (ends minus width).
    return (sums[ends] - sums[starts]) / (ends - starts)  # Return ((the entries of sums selected by ends minus the entries of sums selected by starts) divided by (ends minus starts)).


def discover(root, legacy=False):  # Keep historical learning curves visibly separate from new algorithm results.
    """Keep historical learning curves visibly separate from new algorithm results."""  # Describe this operation for readers and help().
    if legacy:  # Use this branch when legacy.
        directories = sorted((Path(root) / "results/long_training_100k").glob("*_seed*"))  # Set directories to sorted applied to (Path(root) / 'results/long training 100k').glob applied to '*_seed*'.
    else:  # Handle the alternative when the earlier condition (legacy) is false.
        directories = sorted(Path(root).glob("*_seed*"))  # Set directories to sorted applied to Path(root).glob applied to '*_seed*'.
    runs = []  # Set runs to .
    for directory in directories:  # Process each directory from directories.
        path = directory / "training.csv"  # Set path to the path to 'training.csv' inside directory.
        if path.exists():  # Use this branch when the result of path.exists.
            config = json.loads((directory / "config.json").read_text())  # Set config to json.loads applied to the result of (directory / 'config.json').read text.
            rows = read_csv(path)  # Set rows to read csv applied to path.
            if rows:  # Use this branch when rows.
                runs.append({"directory": directory, "name": config.get("name", config["algorithm"]),  # Add the named settings or measurements assembled below to runs.
                             "seed": config["seed"], "rows": rows, "config": config})  # Record 'seed' as the entries of config selected by 'seed'.
    return runs  # Return runs.


def training_figures(runs, output):  # Show the requested episode axis as well as a fair environment-step axis.
    """Show the requested episode axis as well as a fair environment-step axis."""  # Describe this operation for readers and help().
    names = sorted(set(run["name"] for run in runs))  # Set names to sorted applied to set applied to the entries of run selected by 'name' for each run in runs.
    for horizontal in ["episode", "step"]:  # Process each horizontal from 'episode', 'step'.
        figure, axes = plt.subplots(max(1, len(names)), 1, figsize=(11, max(4, 2.7 * len(names))), squeeze=False)  # Set figure, axes to plt.subplots applied to max applied to 1, the number of entries in names, 1.
        for index, name in enumerate(names):  # Process each index, name from enumerate applied to names.
            axis = axes[index, 0]  # Set axis to the entries of axes selected by (index, 0).
            for run in runs:  # Process each run from runs.
                if run["name"] != name:  # Use this branch when the entries of run selected by 'name' differs from name.
                    continue  # Skip this case and move on to the next loop item.
                x = [float(row[horizontal]) for row in run["rows"]]  # Set x to the entries of row selected by horizontal as a floating-point value for each row in the entries of run selected by 'rows'.
                rewards = [float(row["return"]) for row in run["rows"]]  # Set the observed rewards to the entries of row selected by 'return' as a floating-point value for each row in the entries of run selected by 'rows'.
                line = axis.plot(x, moving_mean(rewards), label=f'seed {run["seed"]}')[0]  # Set line to the entries of axis.plot applied to x, moving mean applied to the observed rewards selected by 0.
                axis.plot(x, rewards, color=line.get_color(), alpha=0.07, linewidth=0.4)  # Axis.plot applied to x, the observed rewards.
            axis.set(title=name, ylabel="Episode reward (undiscounted)", xlabel="Training episodes" if horizontal == "episode" else "Environment interactions")  # The result of axis.set.
            axis.legend()  # The result of axis.legend.
            axis.grid(alpha=0.2)  # The result of axis.grid.
        figure.suptitle("Raw episode scores and trailing 100-episode means; each seed remains visible")  # Figure.suptitle applied to the report text.
        figure.tight_layout()  # The result of figure.tight layout.
        figure.savefig(output / f"reward_vs_{horizontal}.png", dpi=140)  # Figure.savefig applied to (output divided by f'reward vs {horizontal}.png').
        plt.close(figure)  # Plt.close applied to figure.
    densities = sorted(set(float(row["density"]) for run in runs for row in run["rows"]))  # Set densities to sorted applied to set applied to row['density'] as a floating-point value for each run in runs.
    figure, axes = plt.subplots(max(1, len(names)), 1, figsize=(11, max(4, 2.7 * len(names))), squeeze=False)  # Set figure, axes to plt.subplots applied to max applied to 1, the number of entries in names, 1.
    for index, name in enumerate(names):  # Process each index, name from enumerate applied to names.
        axis = axes[index, 0]  # Set axis to the entries of axes selected by (index, 0).
        for density in densities:  # Process each the traffic-density setting from densities.
            first = True  # Set first to True.
            for run in runs:  # Process each run from runs.
                if run["name"] != name:  # Use this branch when the entries of run selected by 'name' differs from name.
                    continue  # Skip this case and move on to the next loop item.
                rows = [row for row in run["rows"] if float(row["density"]) == density]  # Set rows to row for each row in the entries of run selected by 'rows', keeping only cases where the entries of row selected by 'density' as a floating-point value equals the traffic-density setting.
                if rows:  # Use this branch when rows.
                    axis.plot([float(row["step"]) for row in rows], moving_mean([float(row["return"]) for row in rows]),  # Axis.plot applied to the entries of row selected by 'step' as a floating-point value for each row in rows, moving mean applied to row['return'] as a floating-point value for each row in rows.
                              color=f"C{densities.index(density)}", alpha=0.65,  # Include f'C{densities.index(density)}', 0.65 in the surrounding operation.
                              label=f"density {density:g}" if first else None)  # Include f'density {density:g}' when first, otherwise None in the surrounding operation.
                    first = False  # Set first to False.
        axis.set(title=name, xlabel="Environment interactions", ylabel="Reward, within density")  # The result of axis.set.
        axis.legend()  # The result of axis.legend.
        axis.grid(alpha=0.2)  # The result of axis.grid.
    figure.tight_layout()  # The result of figure.tight layout.
    figure.savefig(output / "reward_by_density.png", dpi=140)  # Figure.savefig applied to the path to 'reward_by_density.png' inside output.
    plt.close(figure)  # Plt.close applied to figure.


def evaluation_figures(runs, output):  # Frozen-policy scores remove epsilon-greedy actions from the learning diagnosis.
    """Frozen-policy scores remove epsilon-greedy actions from the learning diagnosis."""  # Describe this operation for readers and help().
    figure, axes = plt.subplots(3, 1, figsize=(11, 10))  # Set figure, axes to plt.subplots applied to 3, 1.
    available = False  # Set available to False.
    for run in runs:  # Process each run from runs.
        path = run["directory"] / "evaluations.csv"  # Set path to the path to 'evaluations.csv' inside the entries of run selected by 'directory'.
        if not path.exists():  # Use this branch when not the result of path.exists.
            continue  # Skip this case and move on to the next loop item.
        rows = [row for row in read_csv(path) if float(row["density"]) == 1.0]  # Set rows to row for each row in read csv applied to path, keeping only cases where the entries of row selected by 'density' as a floating-point value equals 1.0.
        if not rows:  # Use this branch when not rows.
            continue  # Skip this case and move on to the next loop item.
        available = True  # Set available to True.
        for axis, metric in zip(axes, ["mean_return", "crash_rate", "mean_speed_m_s"]):  # Process each axis, metric from matching entries grouped across axes, 'mean_return', 'crash_rate', 'mean_speed_m_s'.
            axis.plot([float(row["step"]) for row in rows], [float(row[metric]) for row in rows],  # Axis.plot applied to the entries of row selected by 'step' as a floating-point value for each row in rows, the entries of row selected by metric as a floating-point value for each row in rows.
                      label=f'{run["name"]} seed {run["seed"]}', alpha=0.8)  # Include f"{run['name']} seed {run['seed']}", 0.8 in the surrounding operation.
            axis.set(xlabel="Environment interactions", ylabel=metric)  # The result of axis.set.
            axis.grid(alpha=0.2)  # The result of axis.grid.
    if available:  # Use this branch when available.
        axes[0].legend(fontsize=7, ncol=2)  # The result of axes[0].legend.
        figure.suptitle("Normal-traffic development evaluation; shared scenarios, greedy policies")  # Figure.suptitle applied to the report text.
        figure.tight_layout()  # The result of figure.tight layout.
        figure.savefig(output / "development_evaluations.png", dpi=140)  # Figure.savefig applied to the path to 'development_evaluations.png' inside output.
    plt.close(figure)  # Plt.close applied to figure.
    return available  # Return available.


def plateau_diagnostic(run):  # Flag small recent reward changes as a descriptive signal, not a convergence proof.
    """Flag small recent reward changes as a descriptive signal, not a convergence proof."""  # Describe this operation for readers and help().
    path = run["directory"] / "evaluations.csv"  # Set path to the path to 'evaluations.csv' inside the entries of run selected by 'directory'.
    if not path.exists():  # Use this branch when not the result of path.exists.
        return {"status": "unassessed", "reason": "No periodic frozen-policy evaluations were recorded."}  # Return the named settings or measurements assembled below.
    rows = [row for row in read_csv(path) if float(row["density"]) == 1.0]  # Set rows to row for each row in read csv applied to path, keeping only cases where the entries of row selected by 'density' as a floating-point value equals 1.0.
    if len(rows) < 6:  # Use this branch when the number of entries in rows is below 6.
        return {"status": "unassessed", "reason": "Need at least six evaluation checkpoints."}  # Return the named settings or measurements assembled below.
    earlier = np.mean([float(row["mean_return"]) for row in rows[-6:-3]])  # Set earlier to the average of the entries of row selected by 'mean_return' as a floating-point value for each row in the entries of rows selected by -6:-3.
    later = np.mean([float(row["mean_return"]) for row in rows[-3:]])  # Set later to the average of the entries of row selected by 'mean_return' as a floating-point value for each row in the entries of rows selected by -3:.
    change = float(later - earlier)  # Set change to (later minus earlier) as a floating-point value.
    return {"status": "small_recent_change" if abs(change) < 0.2 else "changing",  # Return the named settings or measurements assembled below.
            "reward_change": change, "threshold": 0.2,  # Record 'reward_change' as change.
            "scope": "Six most recent normal-traffic development checkpoints; inspect collisions, speed and other seeds too."}  # Record 'scope' as the report text.


def report(root, output, legacy=False):  # Define the report operation used by this workflow.
    output = Path(output)  # Set output to Path applied to output.
    output.mkdir(parents=True, exist_ok=True)  # The result of output.mkdir.
    runs = discover(root, legacy)  # Set runs to discover applied to root, legacy.
    if not runs:  # Use this branch when not runs.
        raise ValueError("No completed training episodes to plot")  # Reject this invalid case instead of continuing with misleading experiment results.
    training_figures(runs, output)  # Training figures applied to runs, output.
    has_evaluations = evaluation_figures(runs, output)  # Set has evaluations to evaluation figures applied to runs, output.
    summary = []  # Set summary to .
    for run in runs:  # Process each run from runs.
        rows = run["rows"]  # Set rows to the entries of run selected by 'rows'.
        counts = {}  # Set counts to the named settings or measurements assembled below.
        for row in rows:  # Process each row from rows.
            key = str(float(row["density"]))  # Set key to the entries of row selected by 'density' as a floating-point value as a text value.
            if key not in counts:  # Use this branch when key does not belong to counts.
                counts[key] = {"episodes": 0, "steps": 0}  # Set the entries of counts selected by key to the named settings or measurements assembled below.
            counts[key]["episodes"] += 1  # Increase the entries of the entries of counts selected by key selected by 'episodes' using 1.
            counts[key]["steps"] += int(row["length"])  # Increase the entries of the entries of counts selected by key selected by 'steps' using the entries of row selected by 'length' as a whole-number value.
        summary.append({"name": run["name"], "seed": run["seed"], "episodes": len(rows),  # Add the named settings or measurements assembled below to summary.
                        "last_completed_episode_step": int(rows[-1]["step"]), "density_coverage": counts,  # Record 'last_completed_episode_step' as the entries of the entries of rows selected by -1 selected by 'step' as a whole-number value.
                        "plateau": plateau_diagnostic(run)})  # Record 'plateau' as plateau diagnostic applied to run.
    save_json(output / "learning_summary.json", summary)  # Save the following results/settings as json: the path to 'learning_summary.json' inside output, summary.
    title = "Historical 100K learning review" if legacy else "Extended RL study: learning diagnostics"  # Set title to 'Historical 100K learning review' when legacy, otherwise 'Extended RL study: learning diagnostics'.
    page = f'<!doctype html><html><head><meta charset="utf-8"><title>{title}</title><style>body{{font:17px/1.6 system-ui;max-width:1200px;margin:auto;padding:32px;background:#f4f7fb;color:#172a40}}section{{padding:24px;background:white;margin:20px 0;border-radius:12px}}img{{width:100%}}td,th{{padding:8px;text-align:left}}table{{border-collapse:collapse}}</style></head><body><h1>{title}</h1>'  # Set page to f'<!doctype html><html><head><meta charset="utf-8"><title>{title}</title><style>body{{font:17px/1.6 system-ui;max-width:1200px;margin:auto;padding:32px;background:#f4f7fb;color:#17.
    page += '<p>These are learning diagnostics. They do not establish a safety advantage or replace held-out confirmation tests. Training rewards include exploratory actions; episode scores are undiscounted.</p>'  # Increase page using the report text.
    if legacy:  # Use this branch when legacy.
        page += '<p>These six saved runs already used randomized training densities 1.0, 1.5 and 2.0. They did not record periodic frozen-policy evaluations, so a plateau is not inferred from training reward alone.</p>'  # Increase page using the report text.
    else:  # Handle the alternative when the earlier condition (legacy) is false.
        page += '<p>IQN uses a fixed midpoint quantile grid during evaluation. A2C/PPO use the highest-probability action. Cautious action scoring is a practical local risk rule, not globally optimal episode CVaR.</p>'  # Increase page using the report text.
    page += '<p><a href="learning_summary.json">Coverage and plateau diagnostics</a></p>'  # Increase page using the report text.
    for filename, caption in [("reward_vs_episode.png", "Reward versus training episodes"), ("reward_vs_step.png", "Reward versus environment interactions"), ("reward_by_density.png", "Within-density learning curves")]:  # Process each filename, caption from 'reward_vs_episode.png', 'Reward versus training episodes', 'reward_vs_step.png', 'Reward versus environment interactions', 'reward_by_density.png', 'Within-density learning curves'.
        page += f'<section><h2>{caption}</h2><img src="{filename}"></section>'  # Increase page using f'<section><h2>{caption}</h2><img src="{filename}"></section>'.
    if has_evaluations:  # Use this branch when has evaluations.
        page += '<section><h2>Frozen-policy development progress</h2><img src="development_evaluations.png"><p>Repeated development scenarios are useful for monitoring, but are not fresh confirmation evidence.</p></section>'  # Increase page using the report text.
    page += '<section><h2>Recorded runs</h2><table><tr><th>Configuration</th><th>Seed</th><th>Completed episodes</th><th>Last episode step</th><th>Plateau diagnostic</th></tr>'  # Increase page using the report text.
    for row in summary:  # Process each row from summary.
        page += f'<tr><td>{html.escape(row["name"])}</td><td>{row["seed"]}</td><td>{row["episodes"]}</td><td>{row["last_completed_episode_step"]}</td><td>{row["plateau"]["status"]}</td></tr>'  # Increase page using f"<tr><td>{html.escape(row['name'])}</td><td>{row['seed']}</td><td>{row['episodes']}</td><td>{row['last completed episode step']}</td><td>{row['plateau']['status']}</td></tr>".
    page += '</table></section></body></html>'  # Increase page using '</table></section></body></html>'.
    (output / "index.html").write_text(page)  # (output / 'index.html').write text applied to page.
    return summary  # Return summary.
