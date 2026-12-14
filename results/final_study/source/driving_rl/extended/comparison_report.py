"""Render frozen outcomes and matched-budget comparisons after confirmation finishes."""  # Describe this operation for readers and help().

import html  # Make html available for this file's calculations and workflow.
from pathlib import Path  # Make Path available for this file's calculations and workflow.
import matplotlib  # Make matplotlib available for this file's calculations and workflow.
matplotlib.use("Agg")  # Matplotlib.use applied to 'agg'.
from matplotlib import pyplot as plt  # Make pyplot available for this file's calculations and workflow.
from driving_rl.analysis import paired_matrix, scenario_bootstrap_fixed_models  # Make paired_matrix, scenario_bootstrap_fixed_models available for this file's calculations and workflow.
from .training import save_json  # Make save_json available for this file's calculations and workflow.


def compare_policies(groups, left, right, density):  # Define the compare policies operation used by this workflow.
    result = {}  # Set result to the named settings or measurements assembled below.
    for metric in ["crashed", "mean_speed_m_s", "return", "distance_m"]:  # Process each metric from 'crashed', 'mean_speed_m_s', 'return', 'distance_m'.
        _, differences = paired_matrix(groups[left], groups[right], density, metric)  # Set the unused result, differences to paired matrix applied to the entries of groups selected by left, the entries of groups selected by right, the traffic-density setting, metric.
        result[metric] = scenario_bootstrap_fixed_models(differences)  # Set the entries of result selected by metric to scenario bootstrap fixed models applied to differences.
    return result  # Return result.


def write_comparison(result, groups, output):  # All additional contrasts remain secondary to the frozen normal-traffic criterion.
    """All additional contrasts remain secondary to the frozen normal-traffic criterion."""  # Describe this operation for readers and help().
    output = Path(output)  # Set output to Path applied to output.
    contrasts = []  # Set contrasts to .
    protocol = result["protocol"]  # Set protocol to the entries of result selected by 'protocol'.
    budget = protocol["primary_budget"]  # Set the environment-interaction budget to the entries of protocol selected by 'primary_budget'.
    primary_reference = f"ddqn/governed/{budget}"  # Set primary reference to f'ddqn/governed/{budget}'.
    for key in groups:  # Process each key from groups.
        if key.endswith(f"/{budget}") and key != primary_reference and primary_reference in groups:  # Use this branch when key.endswith applied to f'/{budget}' and key differs from primary reference and primary reference belongs to groups.
            for density in protocol["densities"]:  # Process each the traffic-density setting from the entries of protocol selected by 'densities'.
                contrasts.append({"kind": "policy", "left": key, "right": primary_reference,  # Add the named settings or measurements assembled below to contrasts.
                                  "density": density, **compare_policies(groups, key, primary_reference, density)})  # Record 'density' as the traffic-density setting.
        name, selector, steps = key.split("/")  # Set name, selector, steps to key.split applied to '/'.
        later = f"{name}/{selector}/{budget}"  # Set later to f'{name}/{selector}/{budget}'.
        if int(steps) < budget and later in groups:  # Use this branch when steps as a whole-number value is below the environment-interaction budget and later belongs to groups.
            for density in protocol["densities"]:  # Process each the traffic-density setting from the entries of protocol selected by 'densities'.
                contrasts.append({"kind": "budget", "left": later, "right": key,  # Add the named settings or measurements assembled below to contrasts.
                                  "density": density, **compare_policies(groups, later, key, density)})  # Record 'density' as the traffic-density setting.
    for fixed, mixed in [("ddqn_fixed", "ddqn"), ("qr_cautious_fixed", "qr_cautious")]:  # Process each fixed, mixed from 'ddqn_fixed', 'ddqn', 'qr_cautious_fixed', 'qr_cautious'.
        left, right = f"{mixed}/trained/{budget}", f"{fixed}/trained/{budget}"  # Set left, right to f'{mixed}/trained/{budget}', f'{fixed}/trained/{budget}'.
        if left in groups and right in groups:  # Use this branch when left belongs to groups and right belongs to groups.
            for density in protocol["densities"]:  # Process each the traffic-density setting from the entries of protocol selected by 'densities'.
                contrasts.append({"kind": "density_training", "left": left, "right": right,  # Add the named settings or measurements assembled below to contrasts.
                                  "density": density, **compare_policies(groups, left, right, density)})  # Record 'density' as the traffic-density setting.
    result["secondary_paired_contrasts"] = contrasts  # Set the entries of result selected by 'secondary_paired_contrasts' to contrasts.
    save_json(output / "summary.json", result)  # Save the following results/settings as json: the path to 'summary.json' inside output, result.
    figure, axes = plt.subplots(1, 2, figsize=(13, 5))  # Set figure, axes to plt.subplots applied to 1, 2.
    for key, summary in result["groups"].items():  # Process each key, summary from the result of result['groups'].items.
        if not key.endswith(f"/{budget}"):  # Use this branch when not key.endswith applied to f'/{budget}'.
            continue  # Skip this case and move on to the next loop item.
        rows = summary["aggregate"]  # Set rows to the entries of summary selected by 'aggregate'.
        axes[0].plot([row["density"] for row in rows], [100 * row["crash_rate"] for row in rows], marker="o", label=key)  # Axes[0].plot applied to the entries of row selected by 'density' for each row in rows, (100 times the entries of row selected by 'crash_rate') for each row in rows.
        normal = next(row for row in rows if row["density"] == 1.0)  # Set normal to next applied to row for each row in rows, keeping only cases where the entries of row selected by 'density' equals 1.0.
        axes[1].scatter(normal["mean_speed_m_s"], 100 * normal["crash_rate"])  # Axes[1].scatter applied to the entries of normal selected by 'mean_speed_m_s', (100 times the entries of normal selected by 'crash_rate').
        axes[1].annotate(key, (normal["mean_speed_m_s"], 100 * normal["crash_rate"]), fontsize=6)  # Axes[1].annotate applied to key, the entries of normal selected by 'mean_speed_m_s', (100 times the entries of normal selected by 'crash_rate').
    axes[0].set(xlabel="Traffic density", ylabel="Collision rate (%)", title=f"Frozen {budget:,}-step policies")  # The result of axes[0].set.
    axes[0].legend(fontsize=6)  # The result of axes[0].legend.
    axes[1].set(xlabel="Mean speed (m/s)", ylabel="Collision rate (%)", title="Normal traffic: speed and collisions together")  # The result of axes[1].set.
    figure.tight_layout()  # The result of figure.tight layout.
    figure.savefig(output / "policy_comparison.png", dpi=150)  # Figure.savefig applied to the path to 'policy_comparison.png' inside output.
    plt.close(figure)  # Plt.close applied to figure.
    page = '<!doctype html><html><head><meta charset="utf-8"><title>Extended driving comparison</title><style>body{font:16px/1.6 system-ui;max-width:1300px;margin:auto;padding:30px;background:#f4f7fb;color:#172a40}img{width:100%}table{border-collapse:collapse;background:white}td,th{padding:8px;text-align:left;border-bottom:1px solid #ddd}.scroll{overflow:auto}</style></head><body><h1>Frozen extended driving study</h1><p><a href="../report/index.html">Learning curves</a> · <a href="summary.json">Full numerical results and paired contrasts</a></p>'  # Set page to the report text.
    primary = result["primary"]  # Set primary to the entries of result selected by 'primary'.
    if "criterion_met" in primary:  # Use this branch when 'criterion_met' belongs to primary.
        interval = primary["crashed"]["conditional_95_percent_interval"]  # Set interval to the entries of the entries of primary selected by 'crashed' selected by 'conditional_95_percent_interval'.
        page += f'<p>Primary normal-traffic criterion: <strong>{"met" if primary["criterion_met"] else "not met"}</strong>. Cautiously trained QR minus governed Double DQN collision interval: [{100*interval[0]:+.1f}, {100*interval[1]:+.1f}] percentage points. Speed difference: {primary["mean_speed_m_s"]["mean_difference"]:+.2f} m/s.</p>'  # Increase page using f"<p>Primary normal-traffic criterion: <strong>{('met' if primary['criterion met'] else 'not met')}</strong>. Cautiously trained QR minus governed Double DQN collision interval: [{.
    else:  # Handle the alternative when the earlier condition ('criterion_met' belongs to primary) is false.
        page += '<p>The primary comparison is unavailable because its required policies were not included.</p>'  # Increase page using the report text.
    page += '<p>Intervals condition on these trained models and describe scenario uncertainty. A criterion not met does not establish equivalence. Secondary contrasts are exploratory and not adjusted for multiple comparisons. Different speeds can explain collision differences.</p><img src="policy_comparison.png"><div class="scroll"><table><tr><th>Configuration / selector / budget</th><th>Density</th><th>Collision %</th><th>Speed m/s</th><th>Reward</th><th>Worst 10% reward</th></tr>'  # Increase page using the report text.
    for key, summary in result["groups"].items():  # Process each key, summary from the result of result['groups'].items.
        for row in summary["aggregate"]:  # Process each row from the entries of summary selected by 'aggregate'.
            page += f'<tr><td>{html.escape(key)}</td><td>{row["density"]}</td><td>{100*row["crash_rate"]:.1f}</td><td>{row["mean_speed_m_s"]:.2f}</td><td>{row["mean_return"]:.2f}</td><td>{row["worst_10_percent_mean_return"]:.2f}</td></tr>'  # Increase page using f"<tr><td>{html.escape(key)}</td><td>{row['density']}</td><td>{100 * row['crash rate']:.1f}</td><td>{row['mean speed m s']:.2f}</td><td>{row['mean return']:.2f}</td><td>{row['worst.
    page += '</table></div></body></html>'  # Increase page using '</table></div></body></html>'.
    (output / "index.html").write_text(page)  # (output / 'index.html').write text applied to page.
