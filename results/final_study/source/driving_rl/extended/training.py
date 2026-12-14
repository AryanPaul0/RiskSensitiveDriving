"""One simulator interaction loop, durable logs, and full-state resumption.

Resume snapshots contain Python objects and a pickled simulator: load only local
snapshots you trust. They are intended for the same software stack and machine.
The old study's checkpoints are deliberately not accepted as exact-resume files.
"""

import csv  # Make csv available for this file's calculations and workflow.
import hashlib  # Make hashlib available for this file's calculations and workflow.
import json  # Make json available for this file's calculations and workflow.
import pickle  # Make pickle available for this file's calculations and workflow.
import random  # Make random available for this file's calculations and workflow.
import signal  # Make signal available for this file's calculations and workflow.
import time  # Make time available for this file's calculations and workflow.
from pathlib import Path  # Make Path available for this file's calculations and workflow.
import numpy as np  # Make numpy available for this file's calculations and workflow.
import torch  # Make torch available for this file's calculations and workflow.
from driving_rl.agents import ReplayBuffer  # Make ReplayBuffer available for this file's calculations and workflow.
from driving_rl.envs import make_env, flatten, reset_training_episode, seed_everything  # Make make_env, flatten, reset_training_episode, seed_everything available for this file's calculations and workflow.
from driving_rl.experiment import versions  # Make versions available for this file's calculations and workflow.
from driving_rl.source_integrity import executable_signature  # Make executable_signature available for this file's calculations and workflow.
from .actor import PolicyLearner  # Make PolicyLearner available for this file's calculations and workflow.
from .value import ValueLearner  # Make ValueLearner available for this file's calculations and workflow.
from .settings import validate  # Make validate available for this file's calculations and workflow.
from .evaluation import evaluate, summarize  # Make evaluate, summarize available for this file's calculations and workflow.


def save_json(path, value):  # Define the save json operation used by this workflow.
    path = Path(path)  # Set path to Path applied to path.
    path.parent.mkdir(parents=True, exist_ok=True)  # The result of path.parent.mkdir.
    temporary = path.with_name(path.name + ".tmp")  # Set temporary to path.with name applied to (path.name plus '.tmp').
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")  # Temporary.write text applied to (json.dumps applied to value plus '\n').
    temporary.replace(path)  # Temporary.replace applied to path.


def make_learner(config):  # Define the make learner operation used by this workflow.
    if config["algorithm"] in ("a2c", "ppo"):  # Use this branch when the entries of config selected by 'algorithm' belongs to 'a2c', 'ppo'.
        return PolicyLearner(config)  # Return PolicyLearner applied to config.
    return ValueLearner(config)  # Return ValueLearner applied to config.


def source_manifest():  # Record executable instructions, so comment edits do not prevent a restart.
    """Record executable instructions, so comment edits do not prevent a restart."""  # Describe this operation for readers and help().
    root = Path(__file__).resolve().parents[1]  # Set root to the entries of Path( file ).resolve().parents selected by 1.
    names = [root / "agents.py", root / "envs.py", root / "experiment.py"]  # Set names to the path to 'agents.py' inside root, the path to 'envs.py' inside root, the path to 'experiment.py' inside root.
    names.extend(sorted((root / "extended").glob("*.py")))  # Add all entries from sorted applied to (root / 'extended').glob applied to '*.py' to names.
    manifest = {str(path.relative_to(root)): executable_signature(path.read_text()) for path in names}  # Set manifest to executable signature applied to the result of path.read text for each path in names.
    manifest["run_extended_study.py"] = executable_signature((root.parent / "run_extended_study.py").read_text())  # Set the entries of manifest selected by 'run_extended_study.py' to executable signature applied to the result of (root.parent / 'run extended study.py').read text.
    return manifest  # Return manifest.


def random_state():  # Define the random state operation used by this workflow.
    return {"python": random.getstate(), "numpy": np.random.get_state(), "torch": torch.get_rng_state(), "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None}  # Return the named settings or measurements assembled below.


def restore_random_state(saved):  # Define the restore random state operation used by this workflow.
    random.setstate(saved["python"])  # Random.setstate applied to the entries of saved selected by 'python'.
    np.random.set_state(saved["numpy"])  # Np.random.set state applied to the entries of saved selected by 'numpy'.
    torch.set_rng_state(saved["torch"])
    if saved.get("cuda") is not None: torch.cuda.set_rng_state_all(saved["cuda"])  # Restore GPU sampling when resuming this cloud environment.  # Torch.set rng state applied to the entries of saved selected by 'torch'.


def atomic_torch_save(path, payload):  # Define the atomic torch save operation used by this workflow.
    path = Path(path)  # Set path to Path applied to path.
    temporary = path.with_name(path.name + ".tmp")  # Set temporary to path.with name applied to (path.name plus '.tmp').
    torch.save(payload, temporary)  # Torch.save applied to payload, temporary.
    temporary.replace(path)  # Temporary.replace applied to path.


def snapshot(output, learner, state, env, rng, density_rng, lightweight=False, name="resume.pt"):  # Keep full replay only in resume.pt; archived policy snapshots stay small.
    """Keep full replay only in resume.pt; archived policy snapshots stay small."""  # Describe this operation for readers and help().
    learned = learner.state()  # Set learned to the result of learner.state.
    if lightweight:  # Use this branch when lightweight.
        learned = dict(learned)  # Set learned to dict applied to learned.
        learned.pop("optimizer", None)  # Learned.pop applied to 'optimizer', none.
    payload = {"format": "extended-driving-v1", "config": learner.config,  # Set payload to the named settings or measurements assembled below.
               "step": state["step"], "learner": learned,  # Record 'step' as the entries of state selected by 'step'.
               "sources": source_manifest(), "versions": versions(), "resumable": not lightweight}  # Record 'sources' as the result of source manifest.
    if not lightweight:  # Use this branch when not lightweight.
        payload.update({"training": state, "environment": pickle.dumps(env),  # Payload.update applied to the named settings or measurements assembled below.
                        "randomness": random_state(), "rng": rng.bit_generator.state,  # Record 'randomness' as the result of random state.
                        "density_rng": density_rng.bit_generator.state})  # Record 'density_rng' as density rng.bit generator.state.
    atomic_torch_save(Path(output) / name, payload)  # Atomic torch save applied to (path applied to output divided by name), payload.


def read_checkpoint(path):  # Define the read checkpoint operation used by this workflow.
    saved = torch.load(path, map_location="cpu", weights_only=False)  # Full simulator/replay snapshots require trusted Python-object deserialization.
    if saved.get("format") != "extended-driving-v1":  # Use this branch when saved.get applied to 'format' differs from 'extended-driving-v1'.
        raise ValueError("This is not an extended-study checkpoint")  # Reject this invalid case instead of continuing with misleading experiment results.
    return saved  # Return saved.


def load_policy(path):  # Define the load policy operation used by this workflow.
    saved = read_checkpoint(path)  # Set saved to read checkpoint applied to path.
    learner = make_learner(saved["config"])  # Set learner to make learner applied to the entries of saved selected by 'config'.
    learner.restore(saved["learner"])  # Learner.restore applied to the entries of saved selected by 'learner'.
    return learner, saved  # Return learner, saved.


def write_logs(output, state):  # Rewrite histories atomically; resuming discards any log rows after the saved state.
    """Rewrite histories atomically; resuming discards any log rows after the saved state."""  # Describe this operation for readers and help().
    for name in ["training", "updates", "evaluations"]:  # Process each name from 'training', 'updates', 'evaluations'.
        rows = state[name]  # Set rows to the entries of state selected by name.
        path = Path(output) / (name + ".csv")  # Set path to (Path applied to output divided by (name plus '.csv')).
        if not rows:  # Use this branch when not rows.
            continue  # Skip this case and move on to the next loop item.
        fields = []  # Set fields to .
        for row in rows:  # Process each row from rows.
            for key in row:  # Process each key from row.
                if key not in fields:  # Use this branch when key does not belong to fields.
                    fields.append(key)  # Add key to fields.
        temporary = path.with_suffix(".csv.tmp")  # Set temporary to path.with suffix applied to '.csv.tmp'.
        with temporary.open("w", newline="") as file:  # Keep this temporary context active during the enclosed work, then clean it up.
            writer = csv.DictWriter(file, fieldnames=fields)  # Set writer to csv.DictWriter applied to file.
            writer.writeheader()  # The result of writer.writeheader.
            writer.writerows(rows)  # Writer.writerows applied to rows.
        temporary.replace(path)  # Temporary.replace applied to path.


def development_check(learner, state):  # Evaluation must not consume any random draws belonging to training.
    """Evaluation must not consume any random draws belonging to training."""  # Describe this operation for readers and help().
    saved = random_state()  # Set saved to the result of random state.
    config = learner.config  # Set config to learner.config.
    try:  # Run this work with the error handling or resource cleanup specified below.
        rows = evaluate(learner, config["eval_densities"], config["eval_seed_start"], config["eval_episodes"])  # Set rows to evaluate applied to learner, the entries of config selected by 'eval_densities', the entries of config selected by 'eval_seed_start', the entries of config selected by 'eval_episodes'.
        for row in summarize(rows):  # Process each row from summarize applied to rows.
            state["evaluations"].append({"step": state["step"], **row})  # Add the named settings or measurements assembled below to the entries of state selected by 'evaluations'.
    finally:  # Always release resources here, including after an error or interruption.
        restore_random_state(saved)  # Restore random state applied to saved.


def train(config, output, resume=False, stop_at=None):  # Run the configured budget; stop_at pauses without flushing an incomplete rollout.
    """Run the configured budget; stop_at pauses without flushing an incomplete rollout."""  # Describe this operation for readers and help().
    validate(config)  # Validate applied to config.
    output = Path(output)  # Set output to Path applied to output.
    if not resume and output.exists() and any(output.iterdir()):  # Use this branch when not resume and the result of output.exists and any applied to the result of output.iterdir.
        raise ValueError(f"Refusing to overwrite {output}; use --resume")  # Reject this invalid case instead of continuing with misleading experiment results.
    output.mkdir(parents=True, exist_ok=True)  # The result of output.mkdir.
    seed_everything(config["seed"])  # Initialize repeatable random streams using the entries of config selected by 'seed'.
    learner = make_learner(config)  # Set learner to make learner applied to config.
    rng = np.random.default_rng(config["seed"])  # Set rng to a separate reproducible random generator seeded with the entries of config selected by 'seed'.
    density_rng = np.random.default_rng(np.random.SeedSequence([config["seed"], 8675309]))  # Set density rng to a separate reproducible random generator seeded with np.random.SeedSequence applied to the entries of config selected by 'seed', 8675309.
    if resume:  # Use this branch when resume.
        saved = read_checkpoint(output / "resume.pt")  # Set saved to read checkpoint applied to the path to 'resume.pt' inside output.
        if not saved["resumable"] or saved["sources"] != source_manifest() or saved["versions"] != versions():  # Use this branch when not the entries of saved selected by 'resumable' or the entries of saved selected by 'sources' differs from the result of source manifest or the entries of saved selected by 'versions' differs from the result of versions.
            raise ValueError("Exact resume requires matching code, versions, and a full snapshot")  # Reject this invalid case instead of continuing with misleading experiment results.
        original = dict(saved["config"])  # Set original to dict applied to the entries of saved selected by 'config'.
        requested = dict(config)  # Set requested to dict applied to config.
        old_steps = original.pop("steps")  # Set old steps to original.pop applied to 'steps'.
        new_steps = requested.pop("steps")  # Set new steps to requested.pop applied to 'steps'.
        if original != requested or new_steps < old_steps:  # Use this branch when original differs from requested or new steps is below old steps.
            raise ValueError("Only increasing the step budget is allowed on resume")  # Reject this invalid case instead of continuing with misleading experiment results.
        learner.restore(saved["learner"])  # Extending a completed on-policy run starts a fresh rollout after its final update.
        state = saved["training"]  # Set state to the entries of saved selected by 'training'.
        env = pickle.loads(saved["environment"])  # Set env to pickle.loads applied to the entries of saved selected by 'environment'.
        rng.bit_generator.state = saved["rng"]  # Set rng.bit generator.state to the entries of saved selected by 'rng'.
        density_rng.bit_generator.state = saved["density_rng"]  # Set density rng.bit generator.state to the entries of saved selected by 'density_rng'.
        restore_random_state(saved["randomness"])  # Restore random state applied to the entries of saved selected by 'randomness'.
    else:  # Handle the alternative when the earlier condition (resume) is false.
        env = make_env()  # Set env to a highway simulator configured with.
        observation, _, density = reset_training_episode(env, density_rng, config["densities"], config["seed"])  # Set the currently observed traffic features, the unused result, the traffic-density setting to a fresh driving episode and sampled density from env, density rng, the entries of config selected by 'densities', the entries of config selected by 'seed'.
        state = {"step": 0, "episode": 0, "observation": flatten(observation), "density": density,  # Set state to the named settings or measurements assembled below.
                 "replay": ReplayBuffer(config["buffer_size"]), "rollout": [],  # Record 'replay' as ReplayBuffer applied to the entries of config selected by 'buffer_size'.
                 "episode_return": 0.0, "episode_length": 0, "episode_speed": 0.0, "episode_distance": 0.0,  # Record 'episode_return' as 0.0.
                 "training": [], "updates": [], "evaluations": [], "elapsed_seconds": 0.0, "updates_count": 0}  # Record 'training' as .
    save_json(output / "config.json", config)  # Save the following results/settings as json: the path to 'config.json' inside output, config.
    save_json(output / "provenance.json", {"sources": source_manifest(), "versions": versions(),  # Save the following results/settings as json: the path to 'provenance.json' inside output, the named settings or measurements assembled below.
               "confirmation_scenarios_used": False, "policy_evaluation": "deterministic greedy actions; IQN midpoint grid",  # Record 'confirmation_scenarios_used' as False.
               "trainable_parameters": sum(parameter.numel() for parameter in learner.online.parameters())})  # Record 'trainable_parameters' as sum applied to the result of parameter.numel for each parameter in the result of learner.online.parameters.
    is_policy = config["algorithm"] in ("a2c", "ppo")  # Set is policy to the entries of config selected by 'algorithm' belongs to 'a2c', 'ppo'.
    started = time.perf_counter()  # Set started to the high-resolution elapsed-time clock reading.
    old_elapsed = state["elapsed_seconds"]  # Set old elapsed to the entries of state selected by 'elapsed_seconds'.
    limit = config["steps"] if stop_at is None else min(stop_at, config["steps"])  # Set limit to the entries of config selected by 'steps' when stop at is None, otherwise min applied to stop at, the entries of config selected by 'steps'.
    if limit < state["step"]:  # Use this branch when limit is below the entries of state selected by 'step'.
        env.close()  # The result of env.close.
        raise ValueError("Pause step precedes saved progress")  # Reject this invalid case instead of continuing with misleading experiment results.
    write_logs(output, state)  # Write logs applied to output, state.
    interrupted = False  # Set interrupted to False.
    safe_exit = False  # Set safe exit to False.
    previous_handler = signal.getsignal(signal.SIGINT)  # Set previous handler to signal.getsignal applied to signal.SIGINT.
    def request_pause(signum, frame):  # Define the request pause operation used by this workflow.
        nonlocal interrupted  # Defer Ctrl-C until the current transition/update finishes consistently.
        interrupted = True  # Set interrupted to True.
    signal.signal(signal.SIGINT, request_pause)  # Turn Ctrl-C into a deferred pause so the current simulator transition and gradient update finish before saving.
    try:  # Run this work with the error handling or resource cleanup specified below.
        while state["step"] < limit and not interrupted:  # Keep processing while the entries of state selected by 'step' is below limit and not interrupted.
            step = state["step"] + 1  # Set step to (the entries of state selected by 'step' plus 1).
            observation = state["observation"]  # Set the currently observed traffic features to the entries of state selected by 'observation'.
            if is_policy:  # Use this branch when is policy.
                action, log_probability, value = learner.decision(observation)  # Set action, log probability, value to learner.decision applied to the currently observed traffic features.
                epsilon = None  # Set the probability of taking a random action to None.
            else:  # Handle the alternative when the earlier condition (is policy) is false.
                progress = min(1.0, (step - 1) / config["exploration_steps"])  # Set progress to min applied to 1.0, ((step minus 1) divided by the entries of config selected by 'exploration_steps').
                epsilon = 1 + progress * (config["final_epsilon"] - 1)  # Set the probability of taking a random action to (1 plus (progress times (the entries of config selected by 'final_epsilon' minus 1))).
                action = int(rng.integers(5)) if rng.random() < epsilon else learner.act(observation, training=True)  # Use uniform random exploration with probability epsilon; otherwise use the configured mean/tail selector, including sampled taus for IQN.
            before = env.unwrapped.vehicle.position.copy()  # Set before to an independent copy of env.unwrapped.vehicle.position.
            next_observation, reward, terminal, cutoff, _ = env.step(action)  # Set the traffic features after the action, reward, terminal, cutoff, the unused result to env.step applied to action.
            next_observation = flatten(next_observation)  # Set the traffic features after the action to the 40 network inputs flattened from the traffic features after the action.
            if is_policy:  # Use this branch when is policy.
                state["rollout"].append({"observation": observation.copy(), "action": action,  # Add the named settings or measurements assembled below to the entries of state selected by 'rollout'.
                     "log_probability": log_probability, "value": value, "reward": float(reward),  # Record 'log_probability' as log probability.
                     "next_value": 0.0 if terminal else learner.value(next_observation),  # Record 'next_value' as 0.0 when terminal, otherwise learner.value applied to the traffic features after the action.
                     "terminated": bool(terminal), "ended": bool(terminal or cutoff)})  # Record 'terminated' as terminal as a true/false value.
            else:  # Handle the alternative when the earlier condition (is policy) is false.
                state["replay"].add(observation, action, reward, next_observation, terminal)  # Store the actual final next observation and true-terminal flag; cutoffs must retain the bootstrap term.
            state["step"] = step  # Set the entries of state selected by 'step' to step.
            state["observation"] = next_observation  # Carry the observed next traffic features forward to the next interaction unless this episode ends.
            state["episode_return"] += float(reward)  # Accumulate the undiscounted episode score for learning curves; the network's training targets separately use gamma.
            state["episode_length"] += 1  # Count decisions in this episode, including the final crash or cutoff transition.
            state["episode_speed"] += float(env.unwrapped.vehicle.speed)  # Increase the entries of state selected by 'episode_speed' using env.unwrapped.vehicle.speed as a floating-point value.
            state["episode_distance"] += float(np.linalg.norm(env.unwrapped.vehicle.position - before))  # Increase the entries of state selected by 'episode_distance' using np.linalg.norm applied to (env.unwrapped.vehicle.position minus before) as a floating-point value.
            metrics = None  # Set metrics to None.
            if is_policy and (len(state["rollout"]) >= config["rollout_steps"] or step == config["steps"]):  # Use this branch when is policy and the number of entries in state['rollout'] is at least the entries of config selected by 'rollout_steps' or step equals the entries of config selected by 'steps'.
                metrics = learner.update(state["rollout"])  # Set metrics to learner.update applied to the entries of state selected by 'rollout'.
                state["rollout"] = []  # Set the entries of state selected by 'rollout' to .
            elif not is_policy and step >= config["learning_starts"] and len(state["replay"]) >= config["batch_size"] and step % config["train_frequency"] == 0:  # Use this branch when not is policy and step is at least the entries of config selected by 'learning_starts' and the number of entries in the entries of state selected by 'replay' is at least the entries of config selected by 'batch_size' and (step modulo the entries of config selected by 'train_frequency') equals 0.
                metrics = learner.update(state["replay"].sample(config["batch_size"], rng))  # Set metrics to learner.update applied to state['replay'].sample applied to the entries of config selected by 'batch_size', rng.
            if metrics is not None:  # Use this branch when metrics is not None.
                if not all(np.isfinite(value) for value in metrics.values()):  # Use this branch when not all applied to a true/false check for finite numerical values in value for each value in the result of metrics.values.
                    raise FloatingPointError("A learning update produced nonfinite metrics")  # Reject this invalid case instead of continuing with misleading experiment results.
                state["updates_count"] += 1  # Increase the entries of state selected by 'updates_count' using 1.
                if is_policy or state["updates_count"] % 100 == 0:  # Use this branch when is policy or (the entries of state selected by 'updates_count' modulo 100) equals 0.
                    state["updates"].append({"step": step, "update": state["updates_count"], **metrics})  # Add the named settings or measurements assembled below to the entries of state selected by 'updates'.
            if not is_policy and step % config["target_interval"] == 0:  # Use this branch when not is policy and (step modulo the entries of config selected by 'target_interval') equals 0.
                learner.sync()  # Refresh target weights only on the scheduled interaction steps; hold them fixed between copies.
            if terminal or cutoff:  # Use this branch when terminal or cutoff.
                state["episode"] += 1  # Increase the entries of state selected by 'episode' using 1.
                state["training"].append({"step": step, "episode": state["episode"], "density": state["density"],  # Add the named settings or measurements assembled below to the entries of state selected by 'training'.
                     "return": state["episode_return"], "length": state["episode_length"],  # Record 'return' as the entries of state selected by 'episode_return'.
                     "crashed": int(env.unwrapped.vehicle.crashed), "epsilon": epsilon,  # Record 'crashed' as env.unwrapped.vehicle.crashed as a whole-number value.
                     "mean_speed_m_s": state["episode_speed"] / state["episode_length"],  # Record 'mean_speed_m_s' as (the entries of state selected by 'episode_speed' divided by the entries of state selected by 'episode_length').
                     "distance_m": state["episode_distance"]})  # Record 'distance_m' as the entries of state selected by 'episode_distance'.
                observation, _, state["density"] = reset_training_episode(env, density_rng, config["densities"])  # Set the currently observed traffic features, the unused result, the entries of state selected by 'density' to a fresh driving episode and sampled density from env, density rng, the entries of config selected by 'densities'.
                state["observation"] = flatten(observation)  # Set the entries of state selected by 'observation' to the 40 network inputs flattened from the currently observed traffic features.
                for key in ["episode_return", "episode_length", "episode_speed", "episode_distance"]:  # Process each key from 'episode_return', 'episode_length', 'episode_speed', 'episode_distance'.
                    state[key] = 0  # Set the entries of state selected by key to 0.
            if step % config["eval_interval"] == 0 or step == config["steps"]:  # Use this branch when (step modulo the entries of config selected by 'eval_interval') equals 0 or step equals the entries of config selected by 'steps'.
                development_check(learner, state)  # Evaluate the frozen current policy without epsilon exploration, while preserving every training random stream.
            if step % 1000 == 0:  # Use this branch when (step modulo 1000) equals 0.
                state["elapsed_seconds"] = old_elapsed + time.perf_counter() - started  # Set the entries of state selected by 'elapsed_seconds' to ((old elapsed plus the high-resolution elapsed-time clock reading) minus started).
                write_logs(output, state)  # Write logs applied to output, state.
                save_json(output / "progress.json", {"step": step, "goal": config["steps"], "episodes": state["episode"],  # Save the following results/settings as json: the path to 'progress.json' inside output, the named settings or measurements assembled below.
                          "elapsed_seconds": state["elapsed_seconds"], "steps_per_second": step / max(state["elapsed_seconds"], 1e-9)})  # Record 'elapsed_seconds' as the entries of state selected by 'elapsed_seconds'.
                print(f'{config["name"]} seed={config["seed"]} step={step}/{config["steps"]}', flush=True)  # Print applied to f"{config['name']} seed={config['seed']} step={step}/{config['steps']}".
            if step % config["checkpoint_interval"] == 0:  # Use this branch when (step modulo the entries of config selected by 'checkpoint_interval') equals 0.
                state["elapsed_seconds"] = old_elapsed + time.perf_counter() - started  # Set the entries of state selected by 'elapsed_seconds' to ((old elapsed plus the high-resolution elapsed-time clock reading) minus started).
                snapshot(output, learner, state, env, rng, density_rng)  # Snapshot applied to output, learner, state, env, rng, density rng.
                snapshot(output, learner, state, env, rng, density_rng, lightweight=True, name=f"checkpoint_{step}.pt")  # Snapshot applied to output, learner, state, env, rng, density rng.
        safe_exit = True  # The loop ended at a consistent boundary; it is now safe to save a fully resumable state.
    finally:  # Always release resources here, including after an error or interruption.
        signal.signal(signal.SIGINT, previous_handler)  # Signal.signal applied to signal.sigint, previous handler.
        state["elapsed_seconds"] = old_elapsed + time.perf_counter() - started  # Set the entries of state selected by 'elapsed_seconds' to ((old elapsed plus the high-resolution elapsed-time clock reading) minus started).
        if safe_exit:  # Preserve a usable state on a deliberate stop; other failures leave the last known-good snapshot.
            snapshot(output, learner, state, env, rng, density_rng)  # Snapshot applied to output, learner, state, env, rng, density rng.
            write_logs(output, state)  # Write logs applied to output, state.
            complete = state["step"] >= config["steps"]  # Set complete to the entries of state selected by 'step' is at least the entries of config selected by 'steps'.
            snapshot(output, learner, state, env, rng, density_rng, lightweight=True,  # Snapshot applied to output, learner, state, env, rng, density rng.
                     name="final.pt" if complete else "paused.pt")  # Include 'final.pt' when complete, otherwise 'paused.pt' in the surrounding operation.
            save_json(output / "summary.json", {"steps": state["step"], "goal": config["steps"], "complete": complete,  # Save the following results/settings as json: the path to 'summary.json' inside output, the named settings or measurements assembled below.
                       "episodes": state["episode"], "updates": state["updates_count"], "elapsed_seconds": state["elapsed_seconds"],  # Record 'episodes' as the entries of state selected by 'episode'.
                       "status": "complete" if complete else "paused", "interrupted": interrupted})  # Record 'status' as 'complete' when complete, otherwise 'paused'.
        env.close()  # The result of env.close.
    return state  # Return state.
