"""Turn the sealed evaluations and training logs into the project's final evidence."""

import csv  # Export measured outcomes in a format other tools can inspect.
import hashlib  # Refuse cached results whose frozen plan or weights changed.
import html  # Render plain-text findings safely in the dashboard.
import json  # Preserve raw comparisons and a self-contained dashboard data payload.
from pathlib import Path  # Keep charts and the report alongside the verified model outputs.
import sys  # Reuse the archived scientific analysis helpers without changing learners.
import numpy as np  # Summarize outcomes and smooth recorded learning curves.
import matplotlib  # Produce standalone figures suitable for a paper or presentation.
matplotlib.use('Agg')  # Charts must render without opening a desktop window.
from matplotlib import pyplot as plt  # Draw learning and evaluation figures from actual measurements.

ROOT = Path(__file__).resolve().parent  # Locate the project's saved outputs.
FINAL = ROOT / 'results/final_study'  # Keep the completed study separate from the earlier exploratory reports.
OUT = FINAL / 'report'  # All public-facing report assets live together.
sys.path.insert(0, str(FINAL / 'source'))  # Reuse the preserved statistical definitions from the study.
from driving_rl.analysis import paired_matrix, scenario_bootstrap_fixed_models  # Resample paired scenarios while keeping the trained models fixed.
from driving_rl.extended.report import moving_mean, plateau_diagnostic  # Match the original causal smoothing and descriptive plateau rule.

LABELS = {'dqn':'DQN', 'ddqn':'Double DQN', 'qr_mean':'QR-DQN · mean training', 'qr_cautious':'QR-DQN · cautious training', 'iqn_mean':'IQN · mean training', 'iqn_cautious':'IQN · cautious training', 'a2c':'A2C', 'ppo':'PPO', 'ddqn_fixed':'Double DQN · fixed traffic', 'qr_cautious_fixed':'QR-DQN · fixed traffic'}  # Use understandable labels instead of directory names.
COLORS = ['#4c71af','#183e73','#349a92','#096b55','#ac81b0','#774583','#d99a3b','#bc574e','#8193a8','#7ca893']  # Keep model colors consistent across charts.
METRICS = ['crashed','mean_speed_m_s','return','distance_m']  # Keep collision frequency separate from reward and speed.


def read_csv(path):  # Preserve the recorded order of episodes and checkpoint evaluations.
    with Path(path).open() as stream:  # Release the file after reading its measured rows.
        return list(csv.DictReader(stream))  # Avoid inferring performance from filenames.


def paired(groups, left, right, density):  # Estimate a difference on the same traffic scenarios.
    result = {}  # Report direction explicitly for every metric.
    for metric in METRICS:  # A safer collision result must be considered alongside speed and traveled distance.
        _, differences = paired_matrix(groups[left], groups[right], density, metric)  # Align model seed and traffic seed before subtraction.
        result[metric] = scenario_bootstrap_fixed_models(differences)  # Reuse each sampled scenario across all three fixed trained models.
    return result  # These intervals describe scenario uncertainty, not future-training reliability.


def collect():  # Require complete cached results before writing final conclusions.
    protocol = json.loads((FINAL / 'protocol.json').read_text())  # Read the comparison plan fixed before test evaluation.
    seal=hashlib.sha256((FINAL/'protocol.json').read_bytes()).hexdigest()  # Preserve the exact protocol identity used by the workers.
    groups = {}  # Keep separate selectors and training configurations distinguishable.
    for job in protocol['jobs']:  # Require all 51 model/selector jobs.
        path = FINAL / 'evaluation' / f"{job['name']}_{job['selector']}_seed{job['training_seed']}.json"  # Resolve the exact frozen job.
        data = json.loads(path.read_text())  # A missing job must stop the final report.
        checkpoint=FINAL/'models'/f"{job['name']}_seed{job['training_seed']}"/'final.pt'  # Resolve weights inside this copy of the portable bundle.
        if data['provenance']!={'protocol_sha256':seal,**job} or hashlib.sha256(checkpoint.read_bytes()).hexdigest()!=job['sha256']:  # Bind every displayed result to the actual frozen model.
            raise ValueError('Frozen model or evaluation provenance changed')  # Do not publish results for a different checkpoint under an old label.
        expected = {(density, scenario) for density in protocol['densities'] for scenario in range(protocol['seed_start'], protocol['seed_start'] + protocol['episodes'])}  # Define the required paired coverage.
        actual = {(row['density'], row['seed']) for row in data['episodes']}  # Check actual episode identities rather than trusting a count alone.
        if actual != expected or len(data['episodes']) != len(expected):  # Do not accept duplicated or incomplete test cases.
            raise ValueError('Final evaluation coverage differs from the frozen protocol')  # Prevent a partial study from appearing complete.
        groups.setdefault(job['name'] + '/' + job['selector'], []).append(data)  # Group exactly the same policy rule across model seeds.
    rows = []  # Save one descriptive summary per policy and density.
    for key, models in groups.items():  # Preserve variation among the three independently trained models.
        name, selector = key.split('/')  # Separate the training intervention from the deployment rule.
        for density in protocol['densities']:  # Show normal, dense, and previously unseen traffic separately.
            summaries = [next(row for row in model['summary'] if row['density'] == density) for model in models]  # Use equal weight for each training seed.
            row = {'key':key,'name':name,'label':LABELS[name], 'selector':selector,'density':density,'models':len(models),'episodes_per_model':protocol['episodes']}  # Keep the sampling units visible.
            for metric in ['crash_rate','mean_speed_m_s','mean_return','mean_distance_m','worst_10_percent_mean_return']:  # Describe average driving and poor outcomes independently.
                values = [summary[metric] for summary in summaries]  # Keep the three model-specific values available to the reader.
                row[metric] = float(np.mean(values))  # Equal-weight mean across training seeds.
                row[metric + '_seed_sd'] = float(np.std(values, ddof=1))  # Show seed spread without calling three models a precise population estimate.
                row[metric + '_per_seed'] = values  # A favorable mean must not hide one failing seed.
            rows.append(row)  # Retain every configuration and selector, including unsuccessful ones.
    primary = paired(groups, 'qr_cautious/trained', 'ddqn/governed', 1.0)  # Apply the prespecified normal-traffic comparison.
    primary['criterion_met'] = primary['crashed']['conditional_95_percent_interval'][1] < 0  # Require the entire paired interval to favor fewer cautious-policy collisions.
    contrasts = []  # All other contrasts are explicitly exploratory.
    comparisons = [('double_q','ddqn/trained','dqn/trained'), ('distribution','qr_mean/trained','ddqn/trained'), ('implicit_quantiles','iqn_mean/trained','qr_mean/trained'), ('qr_deployment','qr_mean/tail25','qr_mean/trained'), ('qr_training','qr_cautious/trained','qr_mean/tail25'), ('iqn_deployment','iqn_mean/tail25','iqn_mean/trained'), ('iqn_training','iqn_cautious/trained','iqn_mean/tail25'), ('qr_density','qr_cautious/trained','qr_cautious_fixed/trained'), ('ddqn_density','ddqn/trained','ddqn_fixed/trained'), ('actor_critic','ppo/trained','a2c/trained')]  # Hold weights, architecture, or training density fixed where the comparison allows it.
    for kind, left, right in comparisons:  # Evaluate the planned explanatory contrasts at every density.
        for density in protocol['densities']:  # Avoid selecting only a density that happens to favor a method.
            contrasts.append({'kind':kind,'left':left,'right':right,'density':density,**paired(groups,left,right,density)})  # Negative collision differences favor the first policy.
    baselines = [json.loads((FINAL / 'evaluation' / f'baseline_{name}.json').read_text()) for name in ['random','following_rule']]  # Sanity checks are kept separate from independent neural training seeds.
    return {'protocol':protocol,'groups':rows,'primary':primary,'contrasts':contrasts,'baselines':baselines,'sampling_scope':'Three fixed trained models per learned policy, each evaluated on the same 100 traffic seeds at three densities. Conditional paired scenario intervals do not quantify reliability over new model training runs.'}  # Report the actual scope of evidence.


def learning_figures():  # Plot actual episode histories and development checks for all thirty runs.
    learning = []  # Store downsampled curves for the interactive report and complete diagnostics for the analysis.
    names = list(LABELS)  # Keep fixed-traffic controls visible beside the eight main configurations.
    for horizontal in ['episode', 'step']:  # Episode count answers the teacher's request; steps compare equal interaction budgets.
        figure, axes = plt.subplots(5, 2, figsize=(14, 17), sharey=True)  # Give each algorithm a readable panel.
        for index, name in enumerate(names):  # The same three seed colors appear in every model panel.
            axis = axes.flat[index]  # Select this configuration's subplot.
            for seed in range(3):  # Never hide variation by showing only the best seed.
                directory = FINAL / 'models' / f'{name}_seed{seed}'  # Read the merged, complete training history.
                rows = read_csv(directory / 'training.csv')  # These rewards include training exploration.
                x = np.array([float(row[horizontal]) for row in rows])  # Use the requested horizontal coordinate.
                rewards = np.array([float(row['return']) for row in rows])  # Episode rewards are undiscounted sums.
                smooth = moving_mean(rewards, 100)  # Smooth causally over the current and previous 99 episodes.
                stride = max(1, len(rows) // 600)  # Draw a bounded number of points without changing any stored data.
                indices = np.unique(np.r_[np.arange(0,len(rows),stride),len(rows)-1])  # Always include the last completed episode.
                axis.plot(x[indices], smooth[indices], label=f'Seed {seed}', linewidth=1.1)  # Show all three independently trained trajectories.
                if horizontal == 'episode':  # Store diagnostics and interactive curves once rather than duplicating them.
                    config = json.loads((directory / 'config.json').read_text())  # Preserve fixed-versus-varied training settings.
                    run = {'directory':directory,'name':name,'seed':seed,'config':config,'rows':rows}  # Use the established descriptive plateau diagnostic.
                    counts = {str(d):sum(float(row['density'])==d for row in rows) for d in config['densities']}  # Check that randomized training actually exposed each planned density.
                    learning.append({'name':name,'seed':seed,'episodes':len(rows),'last_completed_episode_step':int(rows[-1]['step']),'density_episode_counts':counts,'plateau':plateau_diagnostic(run),'curve':[{'episode':int(rows[i]['episode']),'step':int(rows[i]['step']),'reward':float(smooth[i])} for i in indices]})  # Keep all plotted numbers inspectable in JSON.
            axis.set_title(LABELS[name],loc='left',fontsize=11)  # Label the training configuration clearly.
            axis.set_xlabel('Training episodes' if horizontal=='episode' else 'Environment interactions')  # Do not confuse episodes with individual RL decisions.
            axis.set_ylabel('Episode reward · trailing mean')  # This is training performance, not the fresh final test score.
            axis.grid(alpha=.18)  # Help compare numerical changes without distracting from the curves.
            axis.legend(fontsize=8)  # Identify seed variation in every panel.
        figure.suptitle('300K-step training histories · trailing 100-episode means',fontsize=17)  # Explain the exact smoothing and budget.
        figure.tight_layout(rect=(0,0,1,.97))  # Leave space for the shared title.
        figure.savefig(OUT / f'reward_vs_{horizontal}.png',dpi=150)  # Produce standalone images suitable for a paper.
        plt.close(figure)  # Avoid accumulating figures while the analysis runs.
    figure, axes = plt.subplots(4,2,figsize=(14,13),sharex=True)  # Show training progress for the eight main configurations only.
    for index,name in enumerate(names[:8]):  # Fixed-density controls remain in the full training figures.
        axis=axes.flat[index]  # Select one algorithm's development plot.
        for seed in range(3):  # Separate every training seed instead of treating checkpoint scores as independent models.
            rows=[row for row in read_csv(FINAL/'models'/f'{name}_seed{seed}'/'evaluations.csv') if float(row['density'])==1.0]  # Use the repeated normal-traffic development scenarios.
            axis.plot([int(row['step']) for row in rows],[float(row['mean_return']) for row in rows],label=f'Seed {seed}',linewidth=1.1)  # Frozen greedy development policies remove epsilon-greedy training exploration.
        axis.set(title=LABELS[name],xlabel='Environment interactions',ylabel='Mean episode reward')  # Development evaluation still differs from untouched final testing.
        axis.grid(alpha=.18)  # Make changes across checkpoints visible.
        axis.legend(fontsize=8)  # Reveal consistency or disagreement among seeds.
    figure.suptitle('Development evaluation during training · repeated scenarios, 5 episodes per density',fontsize=15)  # State the limited sample size used in training-time checks.
    figure.tight_layout(rect=(0,0,1,.97))  # Keep the title separate from the top panels.
    figure.savefig(OUT/'development_progress.png',dpi=150)  # Provide the requested progress evidence without claiming universal convergence.
    plt.close(figure)  # Release the figure's memory.
    return learning  # The dashboard can reuse these recorded curves without loading CSVs in the browser.


def outcome_figures(result):  # Draw measured tradeoffs and intervention comparisons.
    groups=result['groups']  # All measurements are already validated against the frozen test coverage.
    figure,axes=plt.subplots(1,3,figsize=(16,5))  # Show collisions, speed and poor-return performance together.
    for index,name in enumerate(list(LABELS)[:8]):  # Compare the eight main algorithms with their trained decision rules.
        rows=[row for row in groups if row['name']==name and row['selector']=='trained']  # Do not choose a favorable selector after testing.
        for axis,metric,scale,label in zip(axes,['crash_rate','mean_speed_m_s','worst_10_percent_mean_return'],[100,1,1],['Collision rate (%)','Mean speed (m/s)','Worst 10% episode reward']):  # Keep each outcome on its natural scale.
            axis.plot([row['density'] for row in rows],[scale*row[metric] for row in rows],marker='o',label=LABELS[name],color=COLORS[index])  # A lower collision curve may come with slower driving.
            axis.set(xlabel='Traffic density',ylabel=label)  # Density 2.5 is outside the randomized training set.
            axis.grid(alpha=.18)  # Support reading numerical differences.
    axes[0].legend(fontsize=7)  # Keep a single shared model legend to reduce clutter.
    figure.suptitle('Fresh held-out scenarios · 3 trained seeds × 100 episodes per density')  # Report the correct sampling units.
    figure.tight_layout(rect=(0,0,1,.94))  # Preserve room for the full caption.
    figure.savefig(OUT/'held_out_comparison.png',dpi=160)  # Make an exportable scientific figure.
    plt.close(figure)  # Release rendering memory.
    figure,axes=plt.subplots(1,3,figsize=(16,5),sharey=True)  # Show the speed-safety tradeoff separately at each density.
    for axis,density in zip(axes,result['protocol']['densities']):  # Avoid combining dissimilar traffic conditions in one scatter plot.
        for index,name in enumerate(LABELS):  # Include fixed-density controls as well as the main methods.
            row=next(row for row in groups if row['name']==name and row['selector']=='trained' and row['density']==density)  # Use the originally trained deployment preference.
            axis.scatter(row['mean_speed_m_s'],100*row['crash_rate'],color=COLORS[index],s=45)  # Plot measured average speed against measured collision frequency.
            axis.annotate(LABELS[name],(row['mean_speed_m_s'],100*row['crash_rate']),fontsize=6,xytext=(4,4),textcoords='offset points')  # Keep model identities visible without hiding overlaps.
        governed=next(row for row in groups if row['key']=='ddqn/governed' and row['density']==density)  # Add the prespecified speed-controlled comparator.
        axis.scatter(governed['mean_speed_m_s'],100*governed['crash_rate'],marker='*',s=130,color='#111827')  # Mark the simple governor distinctly from learned caution.
        axis.annotate('DDQN + governor',(governed['mean_speed_m_s'],100*governed['crash_rate']),fontsize=7,xytext=(4,-10),textcoords='offset points')  # Name the action override explicitly.
        axis.set(title=f'Traffic density {density:g}',xlabel='Mean speed (m/s)',ylabel='Collision rate (%)')  # Lower-left can mean safer but slower, not unconditionally better.
        axis.grid(alpha=.18)  # Help the reader inspect tradeoffs.
    figure.tight_layout()  # Keep all three panels readable.
    figure.savefig(OUT/'collision_vs_speed.png',dpi=160)  # Save a standalone tradeoff figure.
    plt.close(figure)  # Release the plot before creating the next one.
    figure,axes=plt.subplots(1,2,figsize=(13,5))  # Isolate deployment caution from caution used during learning.
    choices=[('QR-DQN',['qr_mean/trained','qr_mean/tail25','qr_cautious/trained']),('IQN',['iqn_mean/trained','iqn_mean/tail25','iqn_cautious/trained'])]  # These interventions share the same architecture within each panel.
    for axis,(title,keys) in zip(axes,choices):  # Keep QR and IQN results separate.
        for index,key in enumerate(keys):  # Compare mean, cautious deployment, and cautious training directly.
            rows=[row for row in groups if row['key']==key]  # Preserve every evaluated density for that rule.
            axis.plot([row['density'] for row in rows],[100*row['crash_rate'] for row in rows],marker='o',label=['Mean training + mean choice','Mean training + cautious choice','Cautious training + cautious choice'][index])  # State exactly what changes between lines.
        axis.set(title=title,xlabel='Traffic density',ylabel='Collision rate (%)')  # This figure compares behavior; it does not establish global CVaR optimality.
        axis.legend(fontsize=8)  # Name both training and action-selection choices.
        axis.grid(alpha=.18)  # Support numerical comparison.
    figure.tight_layout()  # Keep captions inside the image.
    figure.savefig(OUT/'caution_ablation.png',dpi=160)  # Provide direct evidence for the teacher's cautious-training suggestion.
    plt.close(figure)  # Finish the ablation figure.
    figure,axes=plt.subplots(1,2,figsize=(13,5))  # Compare the two architectures with fixed-traffic controls.
    for axis,(mixed,fixed) in zip(axes,[('ddqn','ddqn_fixed'),('qr_cautious','qr_cautious_fixed')]):  # Match algorithms and interaction budgets within each pair.
        for name,label in [(mixed,'Varied density during training'),(fixed,'Fixed density during training')]:  # Only these training distributions differ by design.
            rows=[row for row in groups if row['name']==name and row['selector']=='trained']  # Keep each model's trained deployment rule.
            axis.plot([row['density'] for row in rows],[100*row['crash_rate'] for row in rows],marker='o',label=label)  # Test robustness at familiar and shifted traffic density.
        axis.set(title=LABELS[mixed],xlabel='Test traffic density',ylabel='Collision rate (%)')  # The unseen condition is density 2.5.
        axis.legend(fontsize=8)  # Describe the intervention in plain language.
        axis.grid(alpha=.18)  # Support reading absolute collision differences.
    figure.tight_layout()  # Keep both control comparisons visible.
    figure.savefig(OUT/'density_ablation.png',dpi=160)  # Save the evidence for traffic-density randomization.
    plt.close(figure)  # Release the final scientific figure.


def findings(result,learning):  # Write plain-language claims directly from the measured comparisons.
    primary=result['primary']  # The headline follows the criterion frozen before the final tests.
    interval=primary['crashed']['conditional_95_percent_interval']  # The sign is cautious QR minus governed Double DQN.
    difference=100*primary['crashed']['mean_difference']  # Convert collision-rate difference into percentage points.
    speed=primary['mean_speed_m_s']['mean_difference']  # Keep the accompanying speed difference in meters per second.
    text=[f"All 30 models completed 300,000 training interactions each (9,000,000 total). The final comparison evaluates 17 model/selector variants, three training seeds, 100 shared scenarios per seed, and traffic densities 1.0, 2.0 and 2.5."]  # Describe actual completed work instead of a proposal.
    text.append(f"The prespecified normal-traffic test {'met' if primary['criterion_met'] else 'did not meet'} its superiority criterion. Cautiously trained QR-DQN minus speed-governed Double DQN had a collision-rate difference of {difference:+.2f} percentage points, with conditional paired 95% interval [{100*interval[0]:+.2f}, {100*interval[1]:+.2f}]. Its mean speed difference was {speed:+.2f} m/s. A criterion not met does not prove that the policies are equivalent.")  # Report direction, uncertainty, and the speed cost together.
    cautious_iqn=next(row for row in result['groups'] if row['key']=='iqn_cautious/trained' and row['density']==1.0)  # Describe this secondary model without replacing the frozen QR-DQN hypothesis.
    mean_iqn=next(row for row in result['groups'] if row['key']=='iqn_mean/trained' and row['density']==1.0)  # Keep the architecture and interaction budget matched in the descriptive comparison.
    text.append(f"Exploratory normal-traffic result: cautiously trained IQN averaged {100*cautious_iqn['crash_rate']:.2f}% collisions at {cautious_iqn['mean_speed_m_s']:.2f} m/s, compared with {100*mean_iqn['crash_rate']:.2f}% at {mean_iqn['mean_speed_m_s']:.2f} m/s for mean-trained IQN. This suggests a useful risk-versus-speed tradeoff for these models; it is a secondary result, not a replacement for the primary criterion.")  # Keep a promising result visible without changing the study's success rule.
    for kind,label in [('double_q','Double DQN versus DQN'),('implicit_quantiles','IQN versus QR-DQN under mean training'),('qr_deployment','Cautious deployment on the same mean-trained QR-DQN'),('qr_training','Cautious QR-DQN training versus deployment-only caution'),('iqn_training','Cautious IQN training versus deployment-only caution'),('qr_density','Varied versus fixed traffic in cautious QR-DQN training'),('ddqn_density','Varied versus fixed traffic in Double DQN training'),('actor_critic','PPO versus A2C')]:  # Address the requested algorithm and training changes directly.
        row=next(row for row in result['contrasts'] if row['kind']==kind and row['density']==2.5)  # Use the same predeclared shifted density for every secondary description.
        ci=row['crashed']['conditional_95_percent_interval']  # Secondary intervals are descriptive and not multiplicity adjusted.
        text.append(f"Exploratory, unseen density 2.5: {label} changed collision rate by {100*row['crashed']['mean_difference']:+.2f} percentage points (conditional paired 95% interval [{100*ci[0]:+.2f}, {100*ci[1]:+.2f}]) and mean speed by {row['mean_speed_m_s']['mean_difference']:+.2f} m/s. Differences are first policy minus second policy.")  # Do not turn a selected best-performing method into a new primary claim.
    statuses={status:sum(row['plateau']['status']==status for row in learning) for status in ['small_recent_change','changing','unassessed']}  # Summarize the predetermined recent-change diagnostic across all training seeds.
    text.append(f"Reward-versus-episode and reward-versus-step figures include every training seed. The six-checkpoint development diagnostic labels {statuses['small_recent_change']} runs as having small recent reward change, {statuses['changing']} as changing, and {statuses['unassessed']} as unassessed. Five development episodes per density make this a noisy descriptive check, not proof of convergence.")  # Avoid claiming every algorithm plateaued merely because training ended.
    text.append('Limitations: these are partially observed, memoryless policies in a short highway simulation. Matching scenario seeds pairs initial traffic, but policy-dependent traffic interactions can diverge. Conditional intervals keep the trained networks fixed; only three training seeds were used. Collision avoidance can be achieved by slower driving, predicted quantiles are not calibrated crash probabilities, and local tail-based action selection is not a globally optimal CVaR or safety guarantee. The following-distance sanity check reads extra simulator state and is not an observation-matched learned comparator.')  # State the practical limits needed to interpret the evidence.
    return text  # These paragraphs can be copied into a submission without reading implementation internals.


def paper_figures(result,learning):  # Keep report figures legible at their actual printed size.
    figure,axis=plt.subplots(figsize=(8,3.5))  # Match a one-column paper width rather than shrinking a large dashboard chart.
    for index,name in enumerate(list(LABELS)[:8]):  # Include all main algorithms in the primary outcome figure.
        rows=[row for row in result['groups'] if row['name']==name and row['selector']=='trained']  # Preserve the originally trained action selector.
        axis.plot([row['density'] for row in rows],[100*row['crash_rate'] for row in rows],marker='o',color=COLORS[index],label=LABELS[name].replace(' · mean training',' mean').replace(' · cautious training',' cautious'))  # Plot observed rates, not predicted crash probabilities.
    axis.set(xlabel='Traffic density',ylabel='Collision rate (%)')  # The comparison is conditional on these trained models.
    axis.grid(alpha=.18)  # Make absolute differences easy to read.
    axis.legend(fontsize=8,ncol=2,loc='best')  # Keep names readable after printing at seven inches wide.
    figure.tight_layout()  # Prevent clipping of axis labels.
    figure.savefig(OUT/'paper_main.png',dpi=180)  # Supply a high-resolution paper-specific figure.
    plt.close(figure)  # Release this rendering before generating the next.
    figure,axis=plt.subplots(figsize=(8,3.2))  # Give the episode-axis example enough height for readable labels.
    for row in [row for row in learning if row['name']=='qr_cautious']:  # Show every seed of the prespecified central configuration.
        axis.plot([point['episode'] for point in row['curve']],[point['reward'] for point in row['curve']],label=f"Seed {row['seed']}",linewidth=1.2)  # Read the recorded smoothed values instead of regenerating training.
    axis.set(xlabel='Training episodes',ylabel='Episode reward · trailing mean')  # This is training reward including exploration.
    axis.legend(fontsize=10)  # Keep all three training seeds identifiable.
    axis.grid(alpha=.18)  # Support reading the learning trend.
    figure.tight_layout()  # Preserve both axis labels.
    figure.savefig(OUT/'paper_learning.png',dpi=180)  # Export a legible focused example alongside the full learning figures.
    plt.close(figure)  # Avoid leaving figures open.
    for filename,pairs in [('paper_caution.png',[('qr_mean/trained','qr_mean/tail25','qr_cautious/trained'),('iqn_mean/trained','iqn_mean/tail25','iqn_cautious/trained')]),('paper_density.png',[('ddqn/trained','ddqn_fixed/trained'),('qr_cautious/trained','qr_cautious_fixed/trained')])]:  # Replot controls at the paper's natural dimensions.
        figure,axes=plt.subplots(1,2,figsize=(8,3.1),sharey=True)  # Do not shrink tiny text from the larger dashboard images.
        for axis,keys in zip(axes,pairs):  # Preserve the exact policy comparisons used above.
            for index,key in enumerate(keys):  # Use brief labels that fit within a paper panel.
                rows=[row for row in result['groups'] if row['key']==key]  # Keep normal, dense, and shifted test conditions.
                label=(['Mean choice','Tail at deployment','Tail during training'] if 'caution' in filename else ['Varied traffic','Fixed traffic'])[index]  # Explain the intervention in a compact legend.
                axis.plot([row['density'] for row in rows],[100*row['crash_rate'] for row in rows],marker='o',label=label)  # Plot the same measured outcomes as the main report.
            axis.set(xlabel='Traffic density',ylabel='Collision rate (%)',title='QR-DQN' if keys[0].startswith('qr') else 'IQN' if keys[0].startswith('iqn') else 'Double DQN')  # Identify the algorithm family explicitly.
            axis.legend(fontsize=8)  # Keep the intervention legend readable in print.
            axis.grid(alpha=.18)  # Support reading collision differences.
        figure.tight_layout()  # Keep labels inside the saved figure.
        figure.savefig(OUT/filename,dpi=180)  # Save the paper-sized control figure.
        plt.close(figure)  # Release memory after each control figure.


def main():  # Build all final assets only after the evaluations are complete.
    OUT.mkdir(parents=True,exist_ok=True)  # Keep final outputs in one portable report directory.
    plt.rcParams.update({'font.family':'DejaVu Sans','axes.spines.top':False,'axes.spines.right':False,'axes.titleweight':'bold'})  # Use a consistent, readable scientific figure style.
    result=collect()  # Fail before plotting if any frozen comparison is missing.
    learning=learning_figures()  # Produce the requested episode and interaction learning curves.
    outcome_figures(result)  # Plot all algorithms and the causal controls available in this experiment.
    paper_figures(result,learning)  # Export figures designed to remain readable in the final PDF.
    result['learning']=learning  # Keep the plotted training values alongside the final evaluation data.
    result['findings']=findings(result,learning)  # Derive the written interpretation from measured results.
    result['recordings']=json.loads((OUT/'recordings.json').read_text())  # Embed only real saved rollouts so playback also works from a local file.
    (OUT/'summary.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')  # Preserve every number behind the dashboard.
    columns=['key','density','models','episodes_per_model','crash_rate','mean_speed_m_s','mean_return','mean_distance_m','worst_10_percent_mean_return']  # Export a compact table while keeping the richer JSON available.
    with (OUT/'results.csv').open('w',newline='') as stream:  # Write a standard reusable numerical output.
        writer=csv.DictWriter(stream,fieldnames=columns,extrasaction='ignore')  # Keep nested per-seed values in JSON rather than flattening them misleadingly.
        writer.writeheader()  # Label the units through the dashboard and explicit column names.
        writer.writerows(result['groups'])  # Export every policy/selector/density combination.
    print(OUT / "results.csv")


if __name__=='__main__':  # Importing plotting helpers must not rerun the final analysis.
    main()  # Build the final evidence from the already frozen outputs.
