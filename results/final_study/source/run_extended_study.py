"""Run the extended driving study without changing the original experiments.

Start with `plan` or `pilot`; `batch` launches the long training jobs.
Only `freeze` reserves confirmation scenarios, and only `confirm` evaluates them.
"""

import argparse  # Make argparse available for this file's calculations and workflow.
import json  # Make json available for this file's calculations and workflow.
import signal  # Make signal available for this file's calculations and workflow.
from pathlib import Path  # Make Path available for this file's calculations and workflow.
import subprocess  # Make subprocess available for this file's calculations and workflow.
import sys  # Make sys available for this file's calculations and workflow.
import time  # Make time available for this file's calculations and workflow.

from driving_rl.extended.settings import MAIN, CONTROLS, configuration, validate  # Make MAIN, CONTROLS, configuration, validate available for this file's calculations and workflow.
from driving_rl.extended.training import train, save_json, source_manifest, read_checkpoint  # Make train, save_json, source_manifest, read_checkpoint available for this file's calculations and workflow.
from driving_rl.extended.report import report  # Make report available for this file's calculations and workflow.
from driving_rl.extended.confirmation import freeze, evaluate_protocol  # Make freeze, evaluate_protocol available for this file's calculations and workflow.
from driving_rl.extended.recording import record  # Make record available for this file's calculations and workflow.

ROOT = Path(__file__).resolve().parent  # Set ROOT to Path( file ).resolve().parent.


def selected_names(args):  # Define the selected names operation used by this workflow.
    names = list(args.names or MAIN)  # Set names to list applied to args.names or MAIN.
    if getattr(args, "include_controls", False):  # Use this branch when getattr applied to args, 'include_controls', False.
        names.extend(CONTROLS[:2])  # Add all entries from the entries of controls selected by :2 to names.
    if getattr(args, "include_behavior_control", False):  # Use this branch when getattr applied to args, 'include_behavior_control', False.
        names.append("qr_behavior_only")  # Add 'qr_behavior_only' to names.
    if len(set(names)) != len(names) or len(set(args.seeds)) != len(args.seeds):  # Use this branch when the number of entries in set applied to names differs from the number of entries in names or the number of entries in set applied to args.seeds differs from the number of entries in args.seeds.
        raise ValueError("Experiment names and seeds must be unique")  # Reject this invalid case instead of continuing with misleading experiment results.
    return names  # Return names.


def plan(args):  # Define the plan operation used by this workflow.
    root = Path(args.root)  # Set root to Path applied to args.root.
    names = selected_names(args)  # Set names to selected names applied to args.
    configs = [configuration(name, seed, args.steps) for name in names for seed in args.seeds]  # Set configs to configuration applied to name, seed, args.steps for each name in names.
    design = {"format": "extended-study-v1", "sources": source_manifest(), "configurations": configs,  # Set design to the named settings or measurements assembled below.
              "total_training_interactions": args.steps * len(configs),  # Record 'total_training_interactions' as (args.steps times the number of entries in configs).
              "comparison_budgets": [step for step in [100000, 200000, 300000, 500000, 1000000] if step <= args.steps],  # Record 'comparison_budgets' as step for each step in 100000, 200000, 300000, 500000, 1000000, keeping only cases where step is at most args.steps.
              "evaluation": "Same reward, 40 inputs, five discrete actions, gamma .9 and interaction budgets. Final evaluation is frozen separately.",  # Record 'evaluation' as the report text.
              "risk_training": "Behavior and bootstrap next-action selection use the configured alpha; distribution regression and target samples cover the full return distribution.",  # Record 'risk_training' as the report text.
              "actor_critic": "A2C: one full-rollout update; PPO: four shuffled minibatch epochs. Neither uses replay or epsilon-greedy exploration.",  # Record 'actor_critic' as the report text.
              "fresh_confirmation": "No confirmation scenarios are reserved or consumed by this training plan.",  # Record 'fresh_confirmation' as the report text.
              "plateau": "Descriptive normal-traffic reward-change threshold .2 across two groups of three recent development checkpoints; not proof of convergence."}  # Record 'plateau' as the report text.
    path = root / "design.json"  # Set path to the path to 'design.json' inside root.
    if path.exists() and json.loads(path.read_text()) != design:  # Use this branch when the result of path.exists and json.loads applied to the result of path.read text differs from design.
        raise ValueError("Study settings changed; choose a new output root")  # Reject this invalid case instead of continuing with misleading experiment results.
    save_json(path, design)  # Save the following results/settings as json: path, design.
    print(f'{len(configs)} runs; {design["total_training_interactions"]:,} training interactions; design: {path}', flush=True)  # Print applied to f"{len(configs)} runs; {design['total training interactions']:,} training interactions; design: {path}".
    return design  # Return design.


def train_command(args):  # Define the train command operation used by this workflow.
    output = Path(args.out)  # Set output to Path applied to args.out.
    if args.resume:  # Use this branch when args.resume.
        config = dict(read_checkpoint(output / "resume.pt")["config"])  # Set config to dict applied to the entries of read checkpoint applied to the path to 'resume.pt' inside output selected by 'config'.
        if args.name is not None and args.name != config["name"]:  # Use this branch when args.name is not None and args.name differs from the entries of config selected by 'name'.
            raise ValueError("Cannot change learner while resuming")  # Reject this invalid case instead of continuing with misleading experiment results.
        if args.steps is not None:  # Use this branch when args.steps is not None.
            config["steps"] = args.steps  # Set the entries of config selected by 'steps' to args.steps.
    else:  # Handle the alternative when the earlier condition (args.resume) is false.
        config = configuration(args.name or "qr_cautious", args.seed, args.steps or 300000)  # Set config to configuration applied to args.name or 'qr_cautious', args.seed, args.steps or 300000.
    for key in ["eval_interval", "eval_episodes", "checkpoint_interval", "rollout_steps", "learning_starts"]:  # Process each key from 'eval_interval', 'eval_episodes', 'checkpoint_interval', 'rollout_steps', 'learning_starts'.
        value = getattr(args, key)  # Set value to getattr applied to args, key.
        if value is not None:  # Use this branch when value is not None.
            config[key] = value  # Set the entries of config selected by key to value.
    validate(config)  # Validate applied to config.
    return train(config, output, resume=args.resume, stop_at=args.until)  # Return train applied to config, output.


def batch(args):  # Define the batch operation used by this workflow.
    design = plan(args)  # Set design to plan applied to args.
    root = Path(args.root).resolve()  # Set root to the result of Path(args.root).resolve.
    def prepare(config):  # Define the prepare operation used by this workflow.
        directory = root / f'{config["name"]}_seed{config["seed"]}'  # Set directory to (root divided by f"{config['name']} seed{config['seed']}").
        if directory.exists() and any(directory.iterdir()):  # Use this branch when the result of directory.exists and any applied to the result of directory.iterdir.
            if not args.resume:  # Use this branch when not args.resume.
                raise ValueError(f"Existing run {directory}; add --resume")  # Reject this invalid case instead of continuing with misleading experiment results.
            saved = read_checkpoint(directory / "resume.pt")  # Set saved to read checkpoint applied to the path to 'resume.pt' inside directory.
            if saved["config"] != config or saved["sources"] != source_manifest():  # Use this branch when the entries of saved selected by 'config' differs from config or the entries of saved selected by 'sources' differs from the result of source manifest.
                raise ValueError(f"Saved configuration/source differs: {directory}")  # Reject this invalid case instead of continuing with misleading experiment results.
            if saved["step"] >= config["steps"] and (directory / "final.pt").exists():  # Use this branch when the entries of saved selected by 'step' is at least the entries of config selected by 'steps' and the result of (directory / 'final.pt').exists.
                return None, directory  # Return None, directory.
            command = [sys.executable, str(Path(__file__).resolve()), "train", "--out", str(directory), "--resume"]  # Set command to the listed settings or measurements in their recorded order.
        else:  # Handle the alternative when the earlier condition (the result of directory.exists and any applied to the result of directory.iterdir) is false.
            command = [sys.executable, str(Path(__file__).resolve()), "train", "--name", config["name"],  # Set command to the listed settings or measurements in their recorded order.
                       "--seed", str(config["seed"]), "--steps", str(config["steps"]), "--out", str(directory)]  # Include '--seed', the entries of config selected by 'seed' as a text value, '--steps', the entries of config selected by 'steps' as a text value, '--out', directory as a text value in the surrounding operation.
        return command, directory  # Return command, directory.
    pending = list(design["configurations"])  # Keep a small explicit queue so Ctrl-C pauses active jobs without starting queued jobs.
    active = []  # Set active to .
    results = []  # Set results to .
    failed = None  # Set failed to None.
    try:  # Run this work with the error handling or resource cleanup specified below.
        while pending or active:  # Keep processing while pending or active.
            while pending and len(active) < args.jobs:  # Keep processing while pending and the number of entries in active is below args.jobs.
                config = pending.pop(0)  # Set config to pending.pop applied to 0.
                command, directory = prepare(config)  # Set command, directory to prepare applied to config.
                if command is None:  # Use this branch when command is None.
                    results.append({"name": config["name"], "seed": config["seed"], "status": "already_complete"})  # Add the named settings or measurements assembled below to results.
                    continue  # Skip this case and move on to the next loop item.
                log = root / f'{config["name"]}_seed{config["seed"]}.log'  # Set log to (root divided by f"{config['name']} seed{config['seed']}.log").
                stream = log.open("a")  # Set stream to log.open applied to 'a'.
                try:  # Run this work with the error handling or resource cleanup specified below.
                    process = subprocess.Popen(command, cwd=ROOT, stdout=stream, stderr=subprocess.STDOUT)  # Set process to subprocess.Popen applied to command.
                finally:  # Always release resources here, including after an error or interruption.
                    stream.close()  # The result of stream.close.
                active.append((process, config, directory, log))  # Add process, config, directory, log to active.
            for item in list(active):  # Process each item from list applied to active.
                process, config, directory, log = item  # Set process, config, directory, log to item.
                if process.poll() is None:  # Use this branch when the result of process.poll is None.
                    continue  # Skip this case and move on to the next loop item.
                active.remove(item)  # Active.remove applied to item.
                if process.returncode != 0:  # Use this branch when process.returncode differs from 0.
                    raise RuntimeError(f"Training failed; inspect {log}")  # Reject this invalid case instead of continuing with misleading experiment results.
                summary = json.loads((directory / "summary.json").read_text())  # Set summary to json.loads applied to the result of (directory / 'summary.json').read text.
                results.append({"name": config["name"], "seed": config["seed"], "status": summary["status"]})  # Add the named settings or measurements assembled below to results.
                if not summary["complete"]:  # Use this branch when not the entries of summary selected by 'complete'.
                    raise InterruptedError("A worker paused; queued training has not been launched")  # Reject this invalid case instead of continuing with misleading experiment results.
                save_json(root / "batch_summary.json", results)  # Save the following results/settings as json: the path to 'batch_summary.json' inside root, results.
            time.sleep(0.2)  # Time.sleep applied to 0.2.
    except (KeyboardInterrupt, Exception) as error:  # Handle this error or interruption through the recovery block below.
        failed = error  # Set failed to error.
        for process, config, directory, log in active:  # Process each process, config, directory, log from active.
            if process.poll() is None:  # Use this branch when the result of process.poll is None.
                process.send_signal(signal.SIGINT)  # Process.send signal applied to signal.sigint.
        for process, config, directory, log in active:  # Process each process, config, directory, log from active.
            process.wait()  # The result of process.wait.
            results.append({"name": config["name"], "seed": config["seed"], "status": "stopped; inspect worker summary"})  # Add the named settings or measurements assembled below to results.
    save_json(root / "batch_summary.json", results)  # Save the following results/settings as json: the path to 'batch_summary.json' inside root, results.
    if failed is not None:  # Use this branch when failed is not None.
        raise failed  # Reject this invalid case instead of continuing with misleading experiment results.
    report(root, root / "report")  # Report applied to root, the path to 'report' inside root.


def pilot(args):  # Short engineering runs estimate throughput; they are not performance comparisons.
    """Short engineering runs estimate throughput; they are not performance comparisons."""  # Describe this operation for readers and help().
    root = Path(args.root)  # Set root to Path applied to args.root.
    root.mkdir(parents=True, exist_ok=True)  # The result of root.mkdir.
    results = []  # Set results to .
    for name in args.names or MAIN:  # Process each name from args.names or MAIN.
        config = configuration(name, 0, args.steps)  # Set config to configuration applied to name, 0, args.steps.
        config.update({"eval_interval": args.steps, "eval_episodes": 1, "eval_densities": [1.0, 2.0],  # Config.update applied to the named settings or measurements assembled below.
                       "checkpoint_interval": args.steps, "rollout_steps": 64,  # Record 'checkpoint_interval' as args.steps.
                       "learning_starts": 64, "exploration_steps": max(1, args.steps // 2)})  # Record 'learning_starts' as 64.
        started = time.perf_counter()  # Set started to the high-resolution elapsed-time clock reading.
        state = train(config, root / f"{name}_seed0")  # Set state to train applied to config, (root divided by f'{name} seed0').
        seconds = time.perf_counter() - started  # Set seconds to (the high-resolution elapsed-time clock reading minus started).
        results.append({"name": name, "steps": state["step"], "updates": state["updates_count"], "seconds": seconds,  # Add the named settings or measurements assembled below to results.
                        "steps_per_second": args.steps / seconds,  # Record 'steps_per_second' as (args.steps divided by seconds).
                        "linear_300k_seconds": seconds * 300000 / args.steps,  # Record 'linear_300k_seconds' as ((seconds times 300000) divided by args.steps).
                        "estimate_scope": "Short cold engineering run including final evaluation/checkpoint; long runs, periodic evaluation and concurrency can change throughput."})  # Record 'estimate_scope' as the report text.
        results[-1]["trainable_parameters"] = json.loads((root / f"{name}_seed0/provenance.json").read_text())["trainable_parameters"]  # Set the entries of the entries of results selected by -1 selected by 'trainable_parameters' to the entries of json.loads applied to the result of (root / f'{name} seed0/provenance.json').read text selected by 'trainable_parameters'.
        save_json(root / "runtime_estimates.json", results)  # Save the following results/settings as json: the path to 'runtime_estimates.json' inside root, results.
        print(json.dumps(results[-1]), flush=True)  # Print applied to json.dumps applied to the entries of results selected by -1.
    report(root, root / "report")  # Report applied to root, the path to 'report' inside root.


def main():  # Define the main operation used by this workflow.
    parser = argparse.ArgumentParser(description=__doc__)  # Set parser to the result of argparse.ArgumentParser.
    sub = parser.add_subparsers(dest="command", required=True)  # Set sub to the result of parser.add subparsers.
    for name in ["plan", "batch"]:  # Process each name from 'plan', 'batch'.
        command = sub.add_parser(name)  # Set command to sub.add parser applied to name.
        command.add_argument("--root", default="results/extended_study")  # Command.add argument applied to '--root'.
        command.add_argument("--steps", type=int, default=300000)  # Command.add argument applied to '--steps'.
        command.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])  # Command.add argument applied to '--seeds'.
        command.add_argument("--names", nargs="+", choices=MAIN + CONTROLS)  # Command.add argument applied to '--names'.
        command.add_argument("--include-controls", action="store_true")  # Command.add argument applied to '--include-controls'.
        command.add_argument("--include-behavior-control", action="store_true")  # Command.add argument applied to '--include-behavior-control'.
        if name == "batch":  # Use this branch when name equals 'batch'.
            command.add_argument("--jobs", type=int, default=2)  # Command.add argument applied to '--jobs'.
            command.add_argument("--resume", action="store_true")  # Command.add argument applied to '--resume'.
    command = sub.add_parser("train")  # Set command to sub.add parser applied to 'train'.
    command.add_argument("--name", choices=MAIN + CONTROLS)  # Command.add argument applied to '--name'.
    command.add_argument("--seed", type=int, default=0)  # Command.add argument applied to '--seed'.
    command.add_argument("--steps", type=int)  # Command.add argument applied to '--steps'.
    command.add_argument("--out", required=True)  # Command.add argument applied to '--out'.
    command.add_argument("--resume", action="store_true")  # Command.add argument applied to '--resume'.
    command.add_argument("--until", type=int)  # Command.add argument applied to '--until'.
    for option in ["eval-interval", "eval-episodes", "checkpoint-interval", "rollout-steps", "learning-starts"]:  # Process each option from 'eval-interval', 'eval-episodes', 'checkpoint-interval', 'rollout-steps', 'learning-starts'.
        command.add_argument("--" + option, type=int)  # Command.add argument applied to ('--' plus option).
    command = sub.add_parser("pilot")  # Set command to sub.add parser applied to 'pilot'.
    command.add_argument("--root", default="results/extended_pilot")  # Command.add argument applied to '--root'.
    command.add_argument("--steps", type=int, default=2048)  # Command.add argument applied to '--steps'.
    command.add_argument("--names", nargs="+", choices=MAIN + CONTROLS)  # Command.add argument applied to '--names'.
    command = sub.add_parser("report")  # Set command to sub.add parser applied to 'report'.
    command.add_argument("--root", default="results/extended_study")  # Command.add argument applied to '--root'.
    command.add_argument("--out", default="results/extended_study/report")  # Command.add argument applied to '--out'.
    command.add_argument("--legacy", action="store_true")  # Command.add argument applied to '--legacy'.
    command = sub.add_parser("freeze")  # Set command to sub.add parser applied to 'freeze'.
    command.add_argument("--root", default="results/extended_study")  # Command.add argument applied to '--root'.
    command.add_argument("--out", default="results/extended_study/confirmation_protocol.json")  # Command.add argument applied to '--out'.
    command.add_argument("--names", nargs="+", choices=MAIN + CONTROLS, default=MAIN)  # Command.add argument applied to '--names'.
    command.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])  # Command.add argument applied to '--seeds'.
    command.add_argument("--budgets", type=int, nargs="+", default=[100000, 200000, 300000])  # Command.add argument applied to '--budgets'.
    command.add_argument("--seed-start", type=int, required=True)  # Command.add argument applied to '--seed-start'.
    command.add_argument("--episodes", type=int, default=100)  # Command.add argument applied to '--episodes'.
    command = sub.add_parser("confirm")  # Set command to sub.add parser applied to 'confirm'.
    command.add_argument("--protocol", default="results/extended_study/confirmation_protocol.json")  # Command.add argument applied to '--protocol'.
    command.add_argument("--out", default="results/extended_study/confirmation")  # Command.add argument applied to '--out'.
    command = sub.add_parser("record")  # Set command to sub.add parser applied to 'record'.
    command.add_argument("--checkpoint", required=True)  # Command.add argument applied to '--checkpoint'.
    command.add_argument("--out", required=True)  # Command.add argument applied to '--out'.
    command.add_argument("--density", type=float, default=1.0)  # Command.add argument applied to '--density'.
    command.add_argument("--scenario", type=int, default=18002)  # Command.add argument applied to '--scenario'.
    command.add_argument("--alpha", type=float)  # Command.add argument applied to '--alpha'.
    command.add_argument("--speed-cap", type=float)  # Command.add argument applied to '--speed-cap'.
    args = parser.parse_args()  # Set args to the result of parser.parse args.
    if hasattr(args, "jobs") and args.jobs < 1:  # Use this branch when hasattr applied to args, 'jobs' and args.jobs is below 1.
        parser.error("--jobs must be positive")  # Parser.error applied to '--jobs must be positive'.
    if args.command == "plan":  # Use this branch when args.command equals 'plan'.
        plan(args)  # Plan applied to args.
    elif args.command == "train":  # Use this branch when args.command equals 'train'.
        train_command(args)  # Train command applied to args.
    elif args.command == "batch":  # Use this branch when args.command equals 'batch'.
        batch(args)  # Batch applied to args.
    elif args.command == "pilot":  # Use this branch when args.command equals 'pilot'.
        pilot(args)  # Pilot applied to args.
    elif args.command == "report":  # Use this branch when args.command equals 'report'.
        report(ROOT if args.legacy else args.root, args.out, args.legacy)  # Report applied to root when args.legacy, otherwise args.root, args.out, args.legacy.
    elif args.command == "freeze":  # Use this branch when args.command equals 'freeze'.
        freeze(args.root, args.out, args.names, args.seeds, args.budgets, args.seed_start, args.episodes, ROOT / "results/scenario_usage.json")  # Freeze applied to args.root, args.out, args.names, args.seeds, args.budgets, args.seed start, args.episodes, the path to 'results/scenario_usage.json' inside root.
    elif args.command == "confirm":  # Use this branch when args.command equals 'confirm'.
        evaluate_protocol(args.protocol, args.out)  # Evaluate protocol applied to args.protocol, args.out.
    elif args.command == "record":  # Use this branch when args.command equals 'record'.
        record(args.checkpoint, args.out, args.density, args.scenario, args.alpha, args.speed_cap)  # Record applied to args.checkpoint, args.out, args.density, args.scenario, args.alpha, args.speed cap.


if __name__ == "__main__":  # Run this workflow when launched from Terminal; importing its helpers must not launch experiments.
    main()  # The result of main.
