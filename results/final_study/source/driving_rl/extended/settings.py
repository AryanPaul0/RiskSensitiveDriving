"""Explicit experiment settings shared by every new learner."""  # Describe this operation for readers and help().

import os
import math  # Make math available for this file's calculations and workflow.

MAIN = ["dqn", "ddqn", "qr_mean", "qr_cautious", "iqn_mean", "iqn_cautious", "a2c", "ppo"]  # Set MAIN to the listed settings or measurements in their recorded order.
CONTROLS = ["ddqn_fixed", "qr_cautious_fixed", "qr_behavior_only"]  # Set CONTROLS to 'ddqn_fixed', 'qr_cautious_fixed', 'qr_behavior_only'.


def configuration(name, seed=0, steps=300000):  # Choose one named experiment, then record every setting needed to repeat it.
    """Choose one named experiment, then record every setting needed to repeat it."""  # Describe this operation for readers and help().
    if name not in MAIN + CONTROLS:  # Use this branch when name does not belong to (MAIN plus CONTROLS).
        raise ValueError(f"Unknown experiment: {name}")  # Reject this invalid case instead of continuing with misleading experiment results.
    algorithm = name.split("_")[0]  # Set algorithm to the entries of name.split applied to '_' selected by 0.
    if algorithm == "qr":  # Use this branch when algorithm equals 'qr'.
        algorithm = "qrdqn"  # Set algorithm to 'qrdqn'.
    config = {  # Set config to the named settings or measurements assembled below.
        "name": name, "algorithm": algorithm, "seed": seed, "steps": steps,  # Record 'name' as name.
        "observation_dim": 40, "n_actions": 5, "hidden": 128,  # Record 'observation_dim' as 40.
        "quantiles": 32, "cosines": 64, "gamma": 0.9,  # Record 'quantiles' as 32.
        "learning_rate": 0.0003 if algorithm in ("a2c", "ppo") else 0.0005,  # Record 'learning_rate' as 0.0003 when algorithm belongs to 'a2c', 'ppo', otherwise 0.0005.
        "buffer_size": 30000, "batch_size": 64, "learning_starts": 500,  # Record 'buffer_size' as 30000.
        "train_frequency": 1, "target_interval": 250,  # Record 'train_frequency' as 1.
        "exploration_steps": 12000, "final_epsilon": 0.05,  # Record 'exploration_steps' as 12000.
        "densities": [1.0] if name.endswith("_fixed") else [1.0, 1.5, 2.0],  # Record 'densities' as 1.0 when name.endswith applied to '_fixed', otherwise 1.0, 1.5, 2.0.
        "double": algorithm != "dqn",  # Record 'double' as algorithm differs from 'dqn'.
        "behavior_alpha": 0.25 if "cautious" in name or name == "qr_behavior_only" else 1.0,  # Record 'behavior_alpha' as 0.25 when 'cautious' belongs to name or name equals 'qr_behavior_only', otherwise 1.0.
        "target_alpha": 0.25 if "cautious" in name else 1.0,  # Record 'target_alpha' as 0.25 when 'cautious' belongs to name, otherwise 1.0.
        "rollout_steps": 256, "gae_lambda": 0.95, "ppo_epochs": 4,  # Record 'rollout_steps' as 256.
        "clip_ratio": 0.2, "entropy_coefficient": 0.01,  # Record 'clip_ratio' as 0.2.
        "value_coefficient": 0.5, "max_grad_norm": 0.5 if algorithm in ("a2c", "ppo") else 10.0,  # Record 'value_coefficient' as 0.5.
        "checkpoint_interval": 10000, "eval_interval": 10000,  # Record 'checkpoint_interval' as 10000.
        "eval_episodes": 5, "eval_seed_start": 14000,  # Record 'eval_episodes' as 5.
        "eval_densities": [1.0, 1.5, 2.0, 2.5],  # Record 'eval_densities' as 1.0, 1.5, 2.0, 2.5.
        "reward_collision": -2.0, "reward_speed": 0.4,  # Record 'reward_collision' as negative 2.0.
    }  # Finish assembling the grouped values above.
    config['execution_device'] = os.environ.get('DRIVING_DEVICE', 'cpu')  # Record the backend in every checkpoint.
    validate(config)  # Validate applied to config.
    return config  # Return config.


def validate(config):  # Reject invalid numbers before a long experiment starts.
    """Reject invalid numbers before a long experiment starts."""  # Describe this operation for readers and help().
    positive = ["steps", "hidden", "quantiles", "cosines", "buffer_size", "batch_size",  # Set positive to the listed settings or measurements in their recorded order.
                "train_frequency", "target_interval", "exploration_steps", "rollout_steps",  # Include 'train_frequency', 'target_interval', 'exploration_steps', 'rollout_steps' in the surrounding operation.
                "ppo_epochs", "checkpoint_interval", "eval_interval", "eval_episodes"]  # Include 'ppo_epochs', 'checkpoint_interval', 'eval_interval', 'eval_episodes' in the surrounding operation.
    for key in positive:  # Process each key from positive.
        value = config[key]  # Set value to the entries of config selected by key.
        if not isinstance(value, int) or isinstance(value, bool) or value < 1:  # Use this branch when not isinstance applied to value, int or isinstance applied to value, bool or value is below 1.
            raise ValueError(f"{key} must be a positive integer")  # Reject this invalid case instead of continuing with misleading experiment results.
    for key in ["gamma", "gae_lambda", "final_epsilon"]:  # Process each key from 'gamma', 'gae_lambda', 'final_epsilon'.
        if not math.isfinite(config[key]) or not 0 <= config[key] <= 1:  # Use this branch when not math.isfinite applied to the entries of config selected by key or not 0 is at most the entries of config selected by key is at most 1.
            raise ValueError(f"{key} must be in [0,1]")  # Reject this invalid case instead of continuing with misleading experiment results.
    for key in ["learning_rate", "max_grad_norm", "clip_ratio"]:  # Process each key from 'learning_rate', 'max_grad_norm', 'clip_ratio'.
        if not math.isfinite(config[key]) or config[key] <= 0:  # Use this branch when not math.isfinite applied to the entries of config selected by key or the entries of config selected by key is at most 0.
            raise ValueError(f"{key} must be finite and positive")  # Reject this invalid case instead of continuing with misleading experiment results.
    for key in ["behavior_alpha", "target_alpha"]:  # Process each key from 'behavior_alpha', 'target_alpha'.
        if not math.isfinite(config[key]) or not 0 < config[key] <= 1:  # Use this branch when not math.isfinite applied to the entries of config selected by key or not 0 is below the entries of config selected by key is at most 1.
            raise ValueError(f"{key} must be in (0,1]")  # Reject this invalid case instead of continuing with misleading experiment results.
    for key in ["densities", "eval_densities"]:  # Process each key from 'densities', 'eval_densities'.
        if not config[key] or any(not math.isfinite(d) or d <= 0 for d in config[key]):  # Use this branch when not the entries of config selected by key or any applied to not math.isfinite(d) or d <= 0 for each d in the entries of config selected by key.
            raise ValueError(f"{key} needs positive finite densities")  # Reject this invalid case instead of continuing with misleading experiment results.
    if config["batch_size"] > config["buffer_size"]:  # Use this branch when the entries of config selected by 'batch_size' is above the entries of config selected by 'buffer_size'.
        raise ValueError("The replay buffer must hold a minibatch")  # Reject this invalid case instead of continuing with misleading experiment results.
    if config["observation_dim"] != 40 or config["n_actions"] != 5:  # Use this branch when the entries of config selected by 'observation_dim' differs from 40 or the entries of config selected by 'n_actions' differs from 5.
        raise ValueError("This study fixes 40 observed features and five discrete actions")  # Reject this invalid case instead of continuing with misleading experiment results.
    if config["seed"] < 0 or config["learning_starts"] < 0:  # Use this branch when the entries of config selected by 'seed' is below 0 or the entries of config selected by 'learning_starts' is below 0.
        raise ValueError("Seed and learning-start step must be nonnegative")  # Reject this invalid case instead of continuing with misleading experiment results.
    if config["algorithm"] not in ("dqn", "ddqn", "qrdqn", "iqn", "a2c", "ppo"):  # Use this branch when the entries of config selected by 'algorithm' does not belong to the listed settings or measurements in their recorded order.
        raise ValueError("Unsupported learning algorithm")  # Reject this invalid case instead of continuing with misleading experiment results.
    if config["algorithm"] in ("dqn", "ddqn", "qrdqn") and config["hidden"] != 128:  # Use this branch when the entries of config selected by 'algorithm' belongs to 'dqn', 'ddqn', 'qrdqn' and the entries of config selected by 'hidden' differs from 128.
        raise ValueError("The reused fixed-quantile network has 128-unit hidden layers")  # Reject this invalid case instead of continuing with misleading experiment results.
    for key in ["entropy_coefficient", "value_coefficient"]:  # Process each key from 'entropy_coefficient', 'value_coefficient'.
        if not math.isfinite(config[key]) or config[key] < 0:  # Use this branch when not math.isfinite applied to the entries of config selected by key or the entries of config selected by key is below 0.
            raise ValueError(f"{key} must be finite and nonnegative")  # Reject this invalid case instead of continuing with misleading experiment results.
    if config["eval_seed_start"] < 10000 or config["eval_seed_start"] + config["eval_episodes"] > 20000:  # Use this branch when the entries of config selected by 'eval_seed_start' is below 10000 or (the entries of config selected by 'eval_seed_start' plus the entries of config selected by 'eval_episodes') is above 20000.
        raise ValueError("Development evaluation must stay inside [10000,20000)")  # Reject this invalid case instead of continuing with misleading experiment results.
    if config["algorithm"] in ("dqn", "ddqn", "a2c", "ppo") and (config["behavior_alpha"] != 1 or config["target_alpha"] != 1):  # Use this branch when the entries of config selected by 'algorithm' belongs to 'dqn', 'ddqn', 'a2c', 'ppo' and the entries of config selected by 'behavior_alpha' differs from 1 or the entries of config selected by 'target_alpha' differs from 1.
        raise ValueError("Tail scoring requires a distributional learner")  # Reject this invalid case instead of continuing with misleading experiment results.
