"""Evaluate two predetermined sanity checks on the final study's shared scenarios."""
import json  # Preserve baseline definitions and raw outcomes before plotting them.
from pathlib import Path  # Save only project outputs.
import numpy as np  # Keep random actions independent of simulator random draws.
from driving_rl.envs import make_env, heuristic_action, seed_everything  # The heuristic explicitly reads extra simulator state.
from driving_rl.extended.evaluation import summarize  # Use the same metric definitions as learned policies.
from driving_rl.extended.training import save_json  # Save complete result files atomically.

ROOT = Path(__file__).resolve().parent / 'results/final_study'  # Keep sanity checks alongside the final comparison.


def main():  # Baselines never update a network or select a new checkpoint.
    seed_everything(0)  # Limit PyTorch threading even though these baselines need no neural network.
    protocol = json.loads((ROOT / 'protocol.json').read_text())  # Reuse the already fixed scenario IDs and traffic densities.
    plan = {'scenarios': [protocol['seed_start'], protocol['seed_start'] + protocol['episodes'] - 1], 'densities': protocol['densities'], 'random': 'Uniform independent choice over five actions; action RNG seeded separately from simulator.', 'following_rule': 'Stay in lane, slow below max(15m, 1.8 seconds of travel) front gap, otherwise accelerate toward 25 m/s. Privileged full-state sanity check: sees more information than the learned policies.', 'scope': 'Predetermined secondary sanity checks; not additional independent training seeds.'}  # Fix interpretation before reading outcomes.
    path = ROOT / 'baseline_protocol.json'  # Do not alter the sealed primary policy comparison.
    if path.exists() and json.loads(path.read_text()) != plan:  # Refuse a changed rule under an old baseline filename.
        raise ValueError('Baseline plan differs')  # Do not mix different definitions in one report.
    save_json(path, plan)  # Record the baseline definitions before generating episodes.
    for name in ['random', 'following_rule']:  # Neither baseline is tuned on the final results.
        output = ROOT / 'evaluation' / f'baseline_{name}.json'  # Keep baseline outcomes out of the 51 model-job cache names.
        if output.exists():  # Preserve complete existing results on a repeated command.
            continue  # No new episodes are necessary for this unchanged fixed baseline.
        rows = []  # Keep individual scenario outcomes for later transparent summaries.
        for density in protocol['densities']:  # The same traffic conditions apply to every learned and fixed policy.
            env = make_env(density=density)  # Use the identical reward and episode cutoff.
            try:  # Close the simulator after each density, even if an error occurs.
                for scenario in range(protocol['seed_start'], protocol['seed_start'] + protocol['episodes']):  # Reuse the matched starting traffic.
                    observation, _ = env.reset(seed=scenario)  # Do not modify simulator random streams after reset.
                    rng = np.random.default_rng(np.random.SeedSequence([scenario, 6271]))  # A policy action draw must not change other drivers' random draws.
                    total = speed = distance = 0.0  # Accumulate the same episode measurements as learned-policy evaluation.
                    length = 0  # Count issued decisions, including the terminal decision.
                    while True:  # Continue until a collision or the fixed evaluation window ends.
                        action = int(rng.integers(5)) if name == 'random' else heuristic_action(env)  # Label the heuristic's privileged state access in every report.
                        before = env.unwrapped.vehicle.position.copy()  # Measure actual traveled displacement.
                        observation, reward, terminal, cutoff, _ = env.step(action)  # Let HighwayEnv provide traffic dynamics and rewards.
                        total += float(reward)  # Episode return is undiscounted for reporting, like the learned-policy results.
                        speed += float(env.unwrapped.vehicle.speed)  # Average the post-decision speeds over the episode.
                        distance += float(np.linalg.norm(env.unwrapped.vehicle.position - before))  # Count actual traveled distance before termination.
                        length += 1  # Advance the decision count once per simulated second.
                        if terminal or cutoff:  # Stop at the same collision or 30-second cutoff as the learned policies.
                            rows.append({'density': density, 'seed': scenario, 'return': total, 'length': length, 'crashed': int(env.unwrapped.vehicle.crashed), 'mean_speed_m_s': speed / length, 'distance_m': distance, 'terminated': bool(terminal), 'truncated': bool(cutoff)})  # Preserve raw outcomes rather than only a favorable average.
                            break  # Start the next independently seeded scenario.
            finally:  # Release the offscreen simulator resources reliably.
                env.close()  # The next density starts with a new environment.
        save_json(output, {'name': name, 'protocol': plan, 'episodes': rows, 'summary': summarize(rows)})  # Save a complete sanity-check evaluation.
        print('BASELINE SAVED', name, flush=True)  # Announce completion without inspecting or selecting favorable scenarios.


if __name__ == '__main__':  # Importing this file must not generate final-test episodes.
    main()  # Run the two fixed baseline definitions only when explicitly launched.
