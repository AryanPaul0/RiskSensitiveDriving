"""Freeze the completed models, evaluate fresh traffic, then build the final outputs."""

import argparse  # Choose preparation, evaluation, or the final report explicitly.
import hashlib  # Bind every comparison to the exact weights that were downloaded.
import json  # Keep the experiment plan and individual outcomes inspectable.
import os  # Reserve scenario IDs without another process changing the registry.
from pathlib import Path  # Keep outputs inside this project.
import subprocess  # Run a few CPU evaluation workers without starting training.
import sys  # Use the same pinned Python environment for every worker.
import time  # Report progress while the independent evaluations run.

ROOT = Path(__file__).resolve().parent  # Find the project regardless of the Terminal directory.
FINAL = ROOT / 'results/final_study'  # Preserve older analyses as separate historical outputs.
SOURCE = FINAL / 'source'  # Evaluate the exact scientific implementation used in the cloud.
sys.path.insert(0, str(SOURCE))  # Prefer the preserved cloud source over the older local implementation.
from driving_rl.extended.training import load_policy, source_manifest, save_json  # Load frozen weights without resuming any training.
from driving_rl.extended.evaluation import evaluate, summarize  # Reuse the same driving metrics as development evaluation.
from driving_rl.envs import seed_everything  # Make CPU inference deterministic and use one PyTorch thread.
import delta_remaining  # Reuse the audited Python-version normalization for source fingerprints.

NAMES = ['dqn', 'ddqn', 'qr_mean', 'qr_cautious', 'iqn_mean', 'iqn_cautious', 'a2c', 'ppo', 'ddqn_fixed', 'qr_cautious_fixed']  # Include all ten completed configurations.
PROTOCOL = FINAL / 'protocol.json'  # Save the plan before observing fresh results.


def digest(path):  # Identify a file by its actual bytes rather than its filename.
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()  # A changed checkpoint cannot silently reuse old results.


def prepare():  # Fix the policies and scenarios before evaluating performance.
    if PROTOCOL.exists():  # Repeated commands must not reserve another test set.
        return json.loads(PROTOCOL.read_text())  # Reuse the already fixed scientific plan.
    seed_everything(0)  # Keep disposable model construction repeatable.
    delta_remaining.ROOT = SOURCE  # Validate the preserved implementation, not a rewritten teaching example.
    sources = source_manifest()  # Record every scientific module's executable fingerprint.
    jobs = []  # Describe each fixed model and decision rule separately.
    for name in NAMES:  # All configurations get equal final training budgets.
        for seed in range(3):  # Keep independent training seeds visible in the analysis.
            path = FINAL / 'models' / f'{name}_seed{seed}' / 'final.pt'  # Use the final downloaded weights.
            learner, saved = load_policy(path)  # Verify that the state dictionary fits the saved architecture.
            if saved['step'] != 300000 or saved['config']['name'] != name or saved['config']['seed'] != seed:  # Reject mislabeled or incomplete models.
                raise ValueError('Model identity or final training budget differs')  # Stop before consuming a fresh scenario.
            if not delta_remaining.compatible_sources(saved['sources'], sources):  # Normalize only Python AST formatting differences.
                raise ValueError('The preserved scientific source differs from training')  # Do not weaken the implementation identity check.
            alpha = saved['config']['behavior_alpha']  # Evaluate the action rule actually used during training.
            selectors = [('trained', alpha, None)]  # This is the main result for this model.
            if saved['config']['algorithm'] in ('qrdqn', 'iqn'):  # Distributional models can also change their deployment risk preference.
                selectors.append(('mean' if alpha < 1 else 'tail25', 1.0 if alpha < 1 else 0.25, None))  # Hold weights fixed while changing only action selection.
            if name in ('ddqn', 'qr_mean'):  # Compare learned caution against a simple speed control.
                selectors.append(('governed', 1.0, 25.0))  # The governor requests slower actions above 25 m/s; it is not a hard physical speed limit.
            for selector, fraction, cap in selectors:  # Every selector sees the same starting scenarios.
                jobs.append({'name': name, 'training_seed': seed, 'selector': selector, 'alpha': fraction, 'speed_cap': cap, 'checkpoint': str(path), 'sha256': digest(path)})  # Retain the exact intervention and checkpoint identity.
    registry = ROOT / 'results/scenario_usage.json'  # Respect all earlier development and confirmation exposure.
    lock = registry.with_suffix('.lock')  # Prevent two preparation commands from claiming the same fresh scenarios.
    descriptor = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)  # Acquire the reservation before changing either record.
    os.close(descriptor)  # The lock file itself records ownership until the reservation completes.
    try:  # Release the lock even if writing the plan fails.
        usage = json.loads(registry.read_text())  # Read the first untouched scenario ID.
        start = usage['next_untouched_confirmation_seed']  # Never reuse scenarios from an earlier confirmation analysis.
        protocol = {'format': 'final-driving-study-v1', 'sources': sources, 'jobs': jobs, 'seed_start': start, 'episodes': 100, 'densities': [1.0, 2.0, 2.5], 'training_budget': 300000, 'primary': 'qr_cautious/trained minus ddqn/governed collision rate at density 1.0', 'primary_rule': 'Upper endpoint of the conditional paired 95% scenario-bootstrap interval is below zero; report speed difference too.', 'secondary': 'Other models, selectors, densities and fixed-versus-mixed training contrasts are exploratory; no multiplicity correction.', 'scope': 'Intervals condition on these three trained seeds; they do not establish reliability over future training runs. Actor policies use their most likely action, IQN uses deterministic midpoint fractions. The 30-second cutoff is an evaluation window, not guaranteed lifelong driving safety.'}  # Fix interpretation before seeing the outcomes.
        save_json(PROTOCOL, protocol)  # Create the immutable comparison plan first.
        usage.setdefault('reserved_final_blocks', []).append({'start': start, 'end': start + 99, 'protocol': str(PROTOCOL), 'sha256': digest(PROTOCOL)})  # Reuse IDs across densities and policies for paired comparisons.
        usage['next_untouched_confirmation_seed'] = start + 100  # Mark this block as reserved even if evaluation is interrupted.
        save_json(registry, usage)  # Preserve the reservation independently of worker progress.
    finally:  # Always release the local preparation lock.
        lock.unlink()  # Later read-only workers do not need exclusive access.
    print(f'FROZEN {len(jobs)} model/selector jobs; 100 shared scenarios at densities 1, 2, 2.5.', flush=True)  # Make the actual evaluation size visible.
    return protocol  # No driving episodes have been generated yet.


def worker(index, workers):  # Each CPU process evaluates a disjoint set of policies.
    seed_everything(0)  # Avoid excess PyTorch threads competing with the simulator.
    protocol = json.loads(PROTOCOL.read_text())  # Workers cannot change the scientific plan.
    registry = json.loads((ROOT / 'results/scenario_usage.json').read_text())  # Verify that these IDs really were reserved for this plan.
    if not any(item['sha256'] == digest(PROTOCOL) for item in registry.get('reserved_final_blocks', [])):  # Refuse a plan modified after reservation.
        raise ValueError('Frozen protocol seal differs')  # Cached outcomes must correspond to the original plan.
    output = FINAL / 'evaluation'  # Keep every policy's episode-level results separately recoverable.
    output.mkdir(exist_ok=True)  # A failed worker must not erase another worker's results.
    required = {(density, seed) for density in protocol['densities'] for seed in range(protocol['seed_start'], protocol['seed_start'] + protocol['episodes'])}  # Define complete scenario coverage before checking a cache.
    for number, job in enumerate(protocol['jobs']):  # Use deterministic assignment, independent of observed performance.
        if number % workers != index:  # Leave other workers' jobs untouched.
            continue  # Move to this worker's next assigned policy.
        path = output / f"{job['name']}_{job['selector']}_seed{job['training_seed']}.json"  # Keep selectors distinct even when they share weights.
        provenance = {'protocol_sha256': digest(PROTOCOL), **job}  # Bind results to both the plan and the model.
        checkpoint=FINAL/'models'/f"{job['name']}_seed{job['training_seed']}"/'final.pt'  # Resolve the same model locally when the submission bundle is extracted elsewhere.
        if digest(checkpoint) != job['sha256']:  # Check that final weights have not changed since freezing.
            raise ValueError('Frozen weights changed')  # Do not mix different policies in one claimed comparison.
        if path.exists():  # Continue safely after an interrupted evaluation.
            cached = json.loads(path.read_text())  # Read only this exact policy's existing result.
            actual = {(row['density'], row['seed']) for row in cached['episodes']}  # Validate complete paired coverage.
            if cached['provenance'] != provenance or actual != required or len(cached['episodes']) != len(required):  # Reject incomplete or unrelated cache files.
                raise ValueError('Evaluation cache is incomplete or belongs to another plan')  # Avoid silently treating partial outcomes as final results.
        else:  # Generate test episodes only when no validated result already exists.
            learner, saved = load_policy(checkpoint)  # Inference reads weights; it never updates the network.
            rows = evaluate(learner, protocol['densities'], protocol['seed_start'], protocol['episodes'], job['alpha'], job['speed_cap'])  # The simulator starts from identical scenario seeds for every policy.
            save_json(path, {'provenance': provenance, 'episodes': rows, 'summary': summarize(rows)})  # Save raw episodes before any aggregate interpretation.
        print('EVALUATED', path.name, flush=True)  # Announce progress only after a complete result is saved.


def main():  # Keep paid training out of this final analysis workflow.
    parser = argparse.ArgumentParser(description=__doc__)  # Make the final workflow repeatable from Terminal.
    parser.add_argument('action', choices=['prepare', 'evaluate', 'worker'])  # Separate scenario reservation from expensive evaluation.
    parser.add_argument('--workers', type=int, choices=[1,2,3,4], default=3)  # Keep CPU parallelism explicit and bounded.
    parser.add_argument('--index', type=int, default=0)  # Select one worker's fixed share of policies.
    args = parser.parse_args()  # No action happens merely by importing this file.
    if not 0<=args.index<args.workers:  # A worker must select one real partition of the fixed job list.
        parser.error('--index must be between zero and workers minus one')  # Do not report success for an empty invalid worker assignment.
    if args.action == 'prepare':  # Resolve and verify all models before reserving scenarios.
        prepare()  # No model learning occurs.
    elif args.action == 'worker':  # Internal worker entry point for process isolation.
        worker(args.index, args.workers)  # Run only this partition of the sealed evaluation.
    else:  # Launch the final comparison without changing any learner settings.
        protocol = prepare()  # Reuse the same sealed plan on every rerun.
        processes = []  # Keep the few active evaluation processes visible to this controller.
        for index in range(args.workers):  # Start each worker once.
            log = (FINAL / f'evaluation-worker{index}.log').open('a')  # Retain diagnostics if the Terminal connection ends.
            process = subprocess.Popen([sys.executable, __file__, 'worker', '--index', str(index), '--workers', str(args.workers)], stdout=log, stderr=subprocess.STDOUT)  # Evaluate policies concurrently without training them.
            log.close()  # The worker retains its own output handle.
            processes.append(process)  # Track exit codes rather than assuming a finished process succeeded.
        while any(process.poll() is None for process in processes):  # Wait while saved evaluations accumulate.
            done = len([path for path in (FINAL / 'evaluation').glob('*.json') if not path.name.startswith('baseline_')]) if (FINAL / 'evaluation').exists() else 0  # Count model jobs separately from supplemental sanity checks.
            print(f"Final evaluation: {done}/{len(protocol['jobs'])} policy jobs saved", flush=True)  # Report progress without exposing individual test outcomes early.
            time.sleep(10)  # Avoid repeatedly scanning files while the simulator runs.
        if any(process.returncode != 0 for process in processes):  # A partial study cannot be reported as completed.
            raise RuntimeError('An evaluation worker failed; inspect evaluation-worker logs')  # Keep successful cached jobs for a later restart.
        print('All frozen policy evaluations saved.', flush=True)  # Analysis can now read the complete comparison.


if __name__ == '__main__':  # Running the file is the only way to reserve or evaluate scenarios.
    main()  # Follow the explicit action selected in Terminal.
