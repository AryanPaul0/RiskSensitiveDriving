"""Frozen-policy development checks and paired final evaluation."""  # Describe this operation for readers and help().

import numpy as np  # Make numpy available for this file's calculations and workflow.
from driving_rl.envs import make_env, flatten, govern_action  # Make make_env, flatten, govern_action available for this file's calculations and workflow.


def evaluate(learner, densities, seed_start, episodes, alpha=None, speed_cap=None):  # Reuse initial traffic seeds across policies without consuming confirmation data implicitly.
    """Reuse initial traffic seeds across policies without consuming confirmation data implicitly."""  # Describe this operation for readers and help().
    rows = []  # Set rows to .
    for density in densities:  # Process each the traffic-density setting from densities.
        env = make_env(density=density)  # Set env to a highway simulator configured with.
        try:  # Run this work with the error handling or resource cleanup specified below.
            for scenario in range(seed_start, seed_start + episodes):  # Process each the starting-traffic seed from range applied to seed start, (seed start plus episodes).
                observation, _ = env.reset(seed=scenario)  # Set the currently observed traffic features, the unused result to the result of env.reset.
                total = speed = distance = 0.0  # Set total, speed, distance to 0.0.
                length = 0  # Set length to 0.
                while True:  # Keep processing while True.
                    action = learner.act(flatten(observation), alpha=alpha, training=False)  # Set action to learner.act applied to the 40 network inputs flattened from the currently observed traffic features.
                    if speed_cap is not None:  # Use this branch when speed cap is not None.
                        action = govern_action(env, observation, action, speed_cap)  # Set action to govern action applied to env, the currently observed traffic features, action, speed cap.
                    before = env.unwrapped.vehicle.position.copy()  # Set before to an independent copy of env.unwrapped.vehicle.position.
                    observation, reward, terminal, cutoff, _ = env.step(action)  # Set the currently observed traffic features, reward, terminal, cutoff, the unused result to env.step applied to action.
                    total += float(reward)  # Increase total using reward as a floating-point value.
                    speed += float(env.unwrapped.vehicle.speed)  # Increase speed using env.unwrapped.vehicle.speed as a floating-point value.
                    distance += float(np.linalg.norm(env.unwrapped.vehicle.position - before))  # Increase distance using np.linalg.norm applied to (env.unwrapped.vehicle.position minus before) as a floating-point value.
                    length += 1  # Increase length using 1.
                    if terminal or cutoff:  # Use this branch when terminal or cutoff.
                        rows.append({"density": float(density), "seed": scenario, "return": total,  # Add the named settings or measurements assembled below to rows.
                                     "length": length, "crashed": int(env.unwrapped.vehicle.crashed),  # Record 'length' as length.
                                     "mean_speed_m_s": speed / length, "distance_m": distance,  # Record 'mean_speed_m_s' as (speed divided by length).
                                     "terminated": bool(terminal), "truncated": bool(cutoff)})  # Record 'terminated' as terminal as a true/false value.
                        break  # Stop this loop now that its stopping condition has been reached.
        finally:  # Always release resources here, including after an error or interruption.
            env.close()  # The result of env.close.
    return rows  # Return rows.


def summarize(rows):  # Summarize measured driving outcomes separately for each traffic density.
    """Summarize measured driving outcomes separately for each traffic density."""  # Describe this operation for readers and help().
    output = []  # Set output to .
    for density in sorted(set(row["density"] for row in rows)):  # Process each the traffic-density setting from sorted applied to set applied to the entries of row selected by 'density' for each row in rows.
        selected = [row for row in rows if row["density"] == density]  # Set the selected next-action return predictions to row for each row in rows, keeping only cases where the entries of row selected by 'density' equals the traffic-density setting.
        returns = np.array([row["return"] for row in selected])  # Set returns to the entries of row selected by 'return' for each row in the selected next-action return predictions as a numerical array/tensor for batch calculations.
        tail_count = max(1, int(np.ceil(0.1 * len(returns))))  # Set tail count to max applied to 1, np.ceil applied to (0.1 times len(returns)) as a whole-number value.
        output.append({"density": density, "episodes": len(selected),  # Add the named settings or measurements assembled below to output.
                       "crash_rate": float(np.mean([row["crashed"] for row in selected])),  # Record 'crash_rate' as the average of the entries of row selected by 'crashed' for each row in the selected next-action return predictions as a floating-point value.
                       "mean_return": float(returns.mean()),  # Record 'mean_return' as the average of returns as a floating-point value.
                       "worst_10_percent_mean_return": float(np.sort(returns)[:tail_count].mean()),  # Record 'worst_10_percent_mean_return' as the average of the entries of the values sorted from lowest to highest in returns selected by :tail_count as a floating-point value.
                       "mean_speed_m_s": float(np.mean([row["mean_speed_m_s"] for row in selected])),  # Record 'mean_speed_m_s' as the average of the entries of row selected by 'mean_speed_m_s' for each row in the selected next-action return predictions as a floating-point value.
                       "mean_distance_m": float(np.mean([row["distance_m"] for row in selected]))})  # Record 'mean_distance_m' as the average of the entries of row selected by 'distance_m' for each row in the selected next-action return predictions as a floating-point value.
    return output  # Return output.
