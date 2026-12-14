"""Continue only unfinished experiments; record cross-platform imports explicitly."""  # Describe this operation for readers and help().

import argparse  # Select one Slurm array entry or a short actor-device probe. Make argparse available for this file's calculations and workflow.
import ast  # Reconcile Python 3.13's source-fingerprint formatting with Delta's Python version. Make ast available for this file's calculations and workflow.
import copy  # Validate optimizer compatibility on a disposable learner. Make copy available for this file's calculations and workflow.
import hashlib  # Verify incoming Kaggle snapshots against the download inventory. Make hashlib available for this file's calculations and workflow.
import json  # Read the remaining-work manifest and preserve migration evidence. Make json available for this file's calculations and workflow.
import os  # Select CPU/CUDA before importing the learner modules. Make os available for this file's calculations and workflow.
from pathlib import Path  # Keep incoming snapshots separate from new Delta output. Make Path available for this file's calculations and workflow.
import pickle  # Restore our own trusted simulator snapshots after version checks. Make pickle available for this file's calculations and workflow.
import subprocess  # Benchmark actor inference in isolated CPU/CUDA processes. Make subprocess available for this file's calculations and workflow.
import sys  # Use the same prepared Python environment for probes and training. Make sys available for this file's calculations and workflow.
import time  # Measure action-selection overhead on the allocated node. Make time available for this file's calculations and workflow.
import numpy as np  # Recreate independent traffic and replay random generators. Make numpy available for this file's calculations and workflow.
import torch  # Restore model weights and validate finite predictions. Make torch available for this file's calculations and workflow.

ROOT = Path(__file__).resolve().parent  # Locate the uploaded, self-contained project. Set ROOT to Path( file ).resolve().parent.


def compatible_sources(recorded, current):  # Verify actual source identity without mistaking a Python AST formatting change for an algorithm change. Define the compatible sources operation used by this workflow.
    if recorded == current:  # Prefer the normal exact fingerprint check. Use this branch when recorded equals current.
        return True  # No cross-version fingerprint conversion is needed. Return True.
    converted = {}  # Reproduce Python 3.13's omission of empty AST fields on older interpreters. Set converted to the named settings or measurements assembled below.
    for name in current:  # Check every recorded implementation module, not just the neural network. Process each name from current.
        path = ROOT / name if name == "run_extended_study.py" else ROOT / "driving_rl" / name  # Locate the corresponding source file. Set path to (ROOT divided by name) when name equals 'run_extended_study.py', otherwise (the path to 'driving_rl' inside ROOT divided by name).
        tree = ast.parse(path.read_text())  # Parse the instructions without executing them. Set tree to ast.parse applied to the result of path.read text.
        for node in ast.walk(tree):  # Apply the existing teaching-docstring exclusion rule. Process each node from ast.walk applied to tree.
            if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)) and node.body and isinstance(node.body[0], ast.Expr) and isinstance(node.body[0].value, ast.Constant) and isinstance(node.body[0].value.value, str):  # Use this branch when isinstance applied to node, ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef and node.body and isinstance applied to the entries of node.body selected by 0, ast.Expr and isinstance applied to node.body[0].value, ast.Constant and isinstance applied to node.body[0].value.value, str.
                node.body = node.body[1:]  # Keep explanations out of executable fingerprints. Set node.body to the entries of node.body selected by 1:.
        for node in ast.walk(tree):  # Normalize only the representation of empty list fields. Process each node from ast.walk applied to tree.
            for field, value in list(ast.iter_fields(node)):  # Process each field, value from list applied to ast.iter fields applied to node.
                if isinstance(value, list) and not value:  # Use this branch when isinstance applied to value, list and not value.
                    delattr(node, field)  # Python 3.13 omits these fields by default in ast.dump. Delattr applied to node, field.
        converted[name] = hashlib.sha256(ast.dump(tree, include_attributes=False).encode()).hexdigest()  # Retain all nonempty instructions, constants, and ordering. Set the entries of converted selected by name to the result of hashlib.sha256(ast.dump(tree, include attributes=False).encode()).hexdigest.
    return converted == recorded  # Reject any actual source difference after normalization. Return converted equals recorded.


def actor_probe(name, device):  # Measure the frequent actor/value calls rather than assuming a GPU is faster. Define the actor probe operation used by this workflow.
    os.environ["DRIVING_DEVICE"] = device  # Set the backend before importing the model factory. Set the entries of os.environ selected by 'DRIVING_DEVICE' to device.
    from driving_rl.envs import seed_everything  # Use reproducible synthetic observations and one CPU thread. Make seed_everything available for this file's calculations and workflow.
    from driving_rl.extended.settings import configuration  # Match the real network architecture. Make configuration available for this file's calculations and workflow.
    from driving_rl.extended.training import make_learner  # Exercise the actual action-selection implementation. Make make_learner available for this file's calculations and workflow.
    seed_everything(0)  # Keep the disposable probe separate from experiment seeds. Initialize repeatable random streams using 0.
    learner = make_learner(configuration(name))  # Build an untrained timing fixture, not a candidate policy. Set learner to make learner applied to configuration applied to name.
    observation = np.zeros(40, dtype=np.float32)  # Avoid consuming any driving evaluation scenarios. Set the currently observed traffic features to np.zeros applied to 40.
    learner.decision(observation)  # Warm up device initialization before timing. Learner.decision applied to the currently observed traffic features.
    learner.value(observation)  # Warm up the second forward pass used during collection. Learner.value applied to the currently observed traffic features.
    started = time.perf_counter()  # Time the two calls that happen at each actor-critic interaction. Set started to the high-resolution elapsed-time clock reading.
    for index in range(64):  # Use a short engineering probe without changing the experiment budget. Process each index from range applied to 64.
        learner.decision(observation)  # Include sampling and scalar extraction overhead. Learner.decision applied to the currently observed traffic features.
        learner.value(observation)  # Include next-state value inference overhead. Learner.value applied to the currently observed traffic features.
    return time.perf_counter() - started  # Smaller elapsed time means less actor inference overhead. Return (the high-resolution elapsed-time clock reading minus started).


def choose_device(task):  # Use measured node timings while keeping the learning objectives unchanged. Define the choose device operation used by this workflow.
    if task["name"] in ("a2c", "ppo"):  # Use this branch when the entries of task selected by 'name' belongs to 'a2c', 'ppo'.
        times = {}  # Actor inference is different enough to measure independently. Set times to the named settings or measurements assembled below.
        for device in ["cpu", "cuda"]:  # Process each device from 'cpu', 'cuda'.
            result = subprocess.run([sys.executable, __file__, "--probe", task["name"], "--device", device], capture_output=True, text=True, check=True)  # Isolate the model's module-level backend in each probe. Set result to subprocess.run applied to the listed settings or measurements in their recorded order.
            times[device] = float(result.stdout.strip().splitlines()[-1])  # Read the engineering time, never a reward metric. Set the entries of times selected by device to the entries of the result of result.stdout.strip().splitlines selected by -1 as a floating-point value.
        return min(times, key=times.get), times  # Select based on speed rather than model performance. Return min applied to times, times.
    benchmark = Path(os.environ["DELTA_BENCHMARK"])  # Reuse the completed Slurm benchmark supplied at submission. Set benchmark to Path applied to the entries of os.environ selected by 'DELTA_BENCHMARK'.
    data = json.loads(benchmark.read_text())  # Keep the raw measurements available for auditing. Set data to json.loads applied to the result of benchmark.read text.
    prototype = "ddqn" if task["name"].split("_")[0] in ("dqn", "ddqn") else "iqn_mean"  # Match scalar versus distributional update costs. Set prototype to 'ddqn' when the entries of task['name'].split applied to ' ' selected by 0 belongs to 'dqn', 'ddqn', otherwise 'iqn_mean'.
    rates = {}  # Compare measured throughput for the relevant workload. Set rates to the named settings or measurements assembled below.
    for measurement in data["measurements"]:  # Process each measurement from the entries of data selected by 'measurements'.
        for run in measurement["runs"]:  # Process each run from the entries of measurement selected by 'runs'.
            if run["name"] == prototype:  # Use this branch when the entries of run selected by 'name' equals prototype.
                rates[measurement["device"]] = run["steps_per_second"]  # Higher throughput is the resource-selection criterion. Set the entries of rates selected by measurement['device'] to the entries of run selected by 'steps_per_second'.
    return max(rates, key=rates.get), rates  # Select CPU or CUDA without changing the interaction budget. Return max applied to rates, rates.


def import_snapshot(task, output, device):  # Create a documented portable continuation, never claim bit-for-bit cross-platform resumption. Define the import snapshot operation used by this workflow.
    from driving_rl.envs import flatten  # Validate the saved traffic features against the restored simulator. Make flatten available for this file's calculations and workflow.
    from driving_rl.extended.training import read_checkpoint, make_learner, source_manifest, versions, snapshot, save_json  # Reuse normal checkpoint serialization after compatibility checks. Make read_checkpoint, make_learner, source_manifest, versions, snapshot, save_json available for this file's calculations and workflow.
    incoming = ROOT / task["incoming"]  # Keep the original downloaded checkpoint immutable. Set incoming to (ROOT divided by the entries of task selected by 'incoming').
    if hashlib.sha256(incoming.read_bytes()).hexdigest() != task["sha256"]:  # Use this branch when the result of hashlib.sha256(incoming.read bytes()).hexdigest differs from the entries of task selected by 'sha256'.
        raise ValueError("An incoming checkpoint changed")  # Refuse to continue an unidentified experiment. Reject this invalid case instead of continuing with misleading experiment results.
    saved = read_checkpoint(incoming)  # These are the user's trusted Kaggle-generated snapshots. Set saved to read checkpoint applied to incoming.
    if not compatible_sources(saved["sources"], source_manifest()):  # Use this branch when not compatible sources applied to the entries of saved selected by 'sources', the result of source manifest.
        raise ValueError("Kaggle and Delta algorithm instructions differ")  # Do not disguise an algorithm change as a hardware migration. Reject this invalid case instead of continuing with misleading experiment results.
    current = versions()  # Record the actual software used for continuation. Set current to the result of versions.
    for package in ["gymnasium", "highway-env", "numpy"]:  # Process each package from 'gymnasium', 'highway-env', 'numpy'.
        if current[package] != saved["versions"][package]:  # Use this branch when the entries of current selected by package differs from the entries of the entries of saved selected by 'versions' selected by package.
            raise ValueError(f"{package} must match Kaggle before restoring simulator state")  # Require the pinned environment instead of silently changing dynamics. Reject this invalid case instead of continuing with misleading experiment results.
    config = dict(saved["config"])  # Retain the original algorithm, seed, rewards, and training budget. Set config to dict applied to the entries of saved selected by 'config'.
    if config["name"] != task["name"] or config["seed"] != task["seed"] or saved["step"] != task["saved_steps"]:  # Use this branch when the entries of config selected by 'name' differs from the entries of task selected by 'name' or the entries of config selected by 'seed' differs from the entries of task selected by 'seed' or the entries of saved selected by 'step' differs from the entries of task selected by 'saved_steps'.
        raise ValueError("Incoming checkpoint identity differs from the task manifest")  # Pair saved work with exactly its intended continuation. Reject this invalid case instead of continuing with misleading experiment results.
    config["execution_device"] = device  # Record the selected Delta backend explicitly. Set the entries of config selected by 'execution_device' to device.
    state = saved["training"]  # Preserve histories, pending rollout, replay, episode counters, and observations. Set state to the entries of saved selected by 'training'.
    environment = pickle.loads(saved["environment"])  # Restore the in-progress driving episode under matching simulator libraries. Set environment to pickle.loads applied to the entries of saved selected by 'environment'.
    try:  # Run this work with the error handling or resource cleanup specified below.
        np.testing.assert_allclose(flatten(environment.unwrapped.observation_type.observe()), state["observation"], rtol=0, atol=1e-6)  # Verify that the saved observation still describes the restored traffic. Np.testing.assert allclose applied to the 40 network inputs flattened from the result of environment.unwrapped.observation type.observe, the entries of state selected by 'observation'.
        probe = make_learner(config)  # Test newer-to-older PyTorch state compatibility on a disposable model. Set probe to make learner applied to config.
        probe.restore(copy.deepcopy(saved["learner"]))  # Do not mutate the original optimizer state during the probe. Probe.restore applied to copy.deepcopy applied to the entries of saved selected by 'learner'.
        if state["rollout"]:  # Use this branch when the entries of state selected by 'rollout'.
            metrics = probe.update(copy.deepcopy(state["rollout"]))  # Ensure the restored actor optimizer can execute an update on its saved rollout. Set metrics to probe.update applied to copy.deepcopy applied to the entries of state selected by 'rollout'.
            if not all(np.isfinite(value) for value in metrics.values()):  # Use this branch when not all applied to a true/false check for finite numerical values in value for each value in the result of metrics.values.
                raise ValueError("The portable optimizer probe produced nonfinite values")  # Stop before altering a saved experiment. Reject this invalid case instead of continuing with misleading experiment results.
        learner = make_learner(config)  # Create the actual continuation learner after testing compatibility. Set learner to make learner applied to config.
        learner.restore(saved["learner"])  # Keep original network weights and optimizer moments, not the probe's update. Learner.restore applied to the entries of saved selected by 'learner'.
        seed = int(np.random.SeedSequence([config["seed"], saved["step"], 20261129]).generate_state(1)[0])  # Define an explicit reproducible new torch stream for the hardware boundary. Set seed to the entries of np.random.SeedSequence([config['seed'], saved['step'], 20261129]).generate state applied to 1 selected by 0 as a whole-number value.
        import random  # Preserve the simulator's Python random stream separately from PyTorch. Make random available for this file's calculations and workflow.
        random.setstate(saved["randomness"]["python"])  # Keep the old simulation random state. Random.setstate applied to the entries of the entries of saved selected by 'randomness' selected by 'python'.
        np.random.set_state(saved["randomness"]["numpy"])  # Keep NumPy's existing simulation state. Np.random.set state applied to the entries of the entries of saved selected by 'randomness' selected by 'numpy'.
        torch.manual_seed(seed)  # CPU and CUDA generators cannot promise the same sequence across hardware versions. Torch.manual seed applied to seed.
        if torch.cuda.is_available():  # Use this branch when the result of torch.cuda.is available.
            torch.cuda.manual_seed_all(seed)  # Initialize the GPUs actually allocated on this node, not Kaggle's device count. Torch.cuda.manual seed all applied to seed.
        migration = {"kind": "portable_continuation", "boundary_step": saved["step"], "origin_sha256": task["sha256"], "origin_versions": saved["versions"], "delta_versions": current, "device": device, "post_migration_torch_seed": seed, "not_bitwise_equivalent": True}  # Preserve the provenance needed to explain this continuation honestly. Set migration to the named settings or measurements assembled below.
        config["continuation"] = migration  # Carry the hardware boundary into subsequent lightweight policy checkpoints. Set the entries of config selected by 'continuation' to migration.
        rng, density_rng = np.random.default_rng(), np.random.default_rng()  # Recreate the dedicated replay/exploration and density streams. Set rng, density rng to a separate reproducible random generator seeded with, a separate reproducible random generator seeded with.
        rng.bit_generator.state = saved["rng"]  # Continue the existing independent replay/exploration stream. Set rng.bit generator.state to the entries of saved selected by 'rng'.
        density_rng.bit_generator.state = saved["density_rng"]  # Continue the existing density schedule. Set density rng.bit generator.state to the entries of saved selected by 'density_rng'.
        output.mkdir(parents=True, exist_ok=True)  # Write only to a new Delta result folder. The result of output.mkdir.
        snapshot(output, learner, state, environment, rng, density_rng)  # Save the converted state using the current environment's normal checkpoint format. Snapshot applied to output, learner, state, environment, rng, density rng.
        save_json(output / "migration.json", migration)  # Keep the original software and boundary step visible outside the checkpoint too. Save the following results/settings as json: the path to 'migration.json' inside output, migration.
        return config  # Resume normally after this one explicit import operation. Return config.
    finally:  # Always release resources here, including after an error or interruption.
        environment.close()  # Release the compatibility-check simulator after serializing it. The result of environment.close.


def main():  # Run exactly one unfinished experiment from the frozen task list. Define the main operation used by this workflow.
    parser = argparse.ArgumentParser(description=__doc__)  # Expose array selection and timing probes clearly. Set parser to the result of argparse.ArgumentParser.
    parser.add_argument("--index", type=int)  # Slurm supplies one array task index per experiment. Parser.add argument applied to '--index'.
    parser.add_argument("--probe", choices=["a2c", "ppo"])  # Restrict microbenchmarks to actor-critic inference. Parser.add argument applied to '--probe'.
    parser.add_argument("--device", choices=["cpu", "cuda"])  # Used only by disposable timing probes. Parser.add argument applied to '--device'.
    parser.add_argument("--until", type=int)  # Allow a short, explicitly bounded continuation check. Parser.add argument applied to '--until'.
    args = parser.parse_args()  # Read the requested operation without launching any other experiment. Set args to the result of parser.parse args.
    if args.probe:  # Use this branch when args.probe.
        print(actor_probe(args.probe, args.device), flush=True)  # Return one parseable timing measurement. Print applied to actor probe applied to args.probe, args.device.
        return  # Never start real training in the probe subprocess. Finish this operation without producing another result.
    if not os.environ.get("SLURM_JOB_ID"):  # Use this branch when not os.environ.get applied to 'SLURM_JOB_ID'.
        raise RuntimeError("Submit remaining.slurm; do not train on the login node")  # Respect Delta's compute-node workflow. Reject this invalid case instead of continuing with misleading experiment results.
    tasks = json.loads((ROOT / "remaining_tasks.json").read_text())  # Use the inspected Kaggle inventory rather than rerunning completed models. Set tasks to json.loads applied to the result of (ROOT / 'remaining tasks.json').read text.
    if args.index is None or not 0 <= args.index < len(tasks):  # Use this branch when args.index is None or not 0 is at most args.index is below the number of entries in tasks.
        raise ValueError("Invalid remaining-work index")  # Avoid selecting an unintended model. Reject this invalid case instead of continuing with misleading experiment results.
    task = tasks[args.index]  # Assign one job to one missing or partial run. Set task to the entries of tasks selected by args.index.
    output = ROOT / "results/delta_remaining" / f'{task["name"]}_seed{task["seed"]}'  # Keep every continuation isolated. Set output to (the path to 'results/delta_remaining' inside ROOT divided by f"{task['name']} seed{task['seed']}").
    resume = (output / "resume.pt").exists()  # Preserve a chosen backend when restarting a Delta checkpoint. Set resume to the result of (output / 'resume.pt').exists.
    if resume:  # Use this branch when resume.
        existing = torch.load(output / "resume.pt", map_location="cpu", weights_only=False)  # Read only this study's own trusted checkpoint. Set existing to torch.load applied to the path to 'resume.pt' inside output.
        device, measurements = existing["config"]["execution_device"], {"preserved_for_exact_delta_resume": True}  # Do not let timing noise remigrate a resumed job. Set device, measurements to the entries of the entries of existing selected by 'config' selected by 'execution_device', the named settings or measurements assembled below.
    else:  # Handle the alternative when the earlier condition (resume) is false.
        device, measurements = choose_device(task)  # Pick the backend before learner modules read DRIVING_DEVICE. Set device, measurements to choose device applied to task.
    os.environ["DRIVING_DEVICE"] = device  # Apply the measured execution backend. Set the entries of os.environ selected by 'DRIVING_DEVICE' to device.
    from driving_rl.extended.training import train, read_checkpoint, save_json  # Import the device-aware training machinery only now. Make train, read_checkpoint, save_json available for this file's calculations and workflow.
    from driving_rl.extended.settings import configuration  # Build the standard configuration for unstarted runs. Make configuration available for this file's calculations and workflow.
    if resume:  # Use this branch when resume.
        config = read_checkpoint(output / "resume.pt")["config"]  # Keep the recorded backend and settings on subsequent restarts. Set config to the entries of read checkpoint applied to the path to 'resume.pt' inside output selected by 'config'.
        if config["execution_device"] != device:  # Use this branch when the entries of config selected by 'execution_device' differs from device.
            raise ValueError("Measured backend changed; rerun with matching resources before exact Delta resume")  # Do not silently remigrate an existing Delta run. Reject this invalid case instead of continuing with misleading experiment results.
    elif task.get("incoming"):  # Use this branch when task.get applied to 'incoming'.
        config = import_snapshot(task, output, device)  # Preserve Kaggle progress through the audited import path. Set config to import snapshot applied to task, output, device.
        resume = True  # The converted checkpoint is ready for normal same-environment resume. Set resume to True.
    else:  # Handle the alternative when the earlier condition (task.get applied to 'incoming') is false.
        config = configuration(task["name"], task["seed"], 300000)  # Start only the ten seed-2 runs and four missing density controls from scratch. Set config to configuration applied to the entries of task selected by 'name', the entries of task selected by 'seed', 300000.
    print("DELTA TASK", json.dumps({"index": args.index, **task, "device": device, "device_measurements": measurements}), flush=True)  # Stream task identity and backend selection into the job log. Print applied to 'delta task', json.dumps applied to the named settings or measurements assembled below.
    result = train(config, output, resume=resume, stop_at=args.until)  # Spend interactions only on this unfinished run. Set result to train applied to config, output.
    save_json(output / "delta_task.json", {"task": task, "device": device, "final_step": result["step"]})  # Retain a compact completion/continuation record. Save the following results/settings as json: the path to 'delta_task.json' inside output, the named settings or measurements assembled below.


if __name__ == "__main__":  # Do not launch jobs when importing the helper for checks. Run this workflow when launched from Terminal; importing its helpers must not launch experiments.
    main()  # Run one selected array entry. The result of main.
