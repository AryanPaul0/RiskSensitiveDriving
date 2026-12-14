"""Inspect a new learner's recorded decisions without pretending to simulate alternatives."""  # Describe this operation for readers and help().

import json  # Make json available for this file's calculations and workflow.
from pathlib import Path  # Make Path available for this file's calculations and workflow.
import imageio.v2 as imageio  # Make imageio.v2 available for this file's calculations and workflow.
import numpy as np  # Make numpy available for this file's calculations and workflow.
from PIL import Image  # Make Image available for this file's calculations and workflow.
import torch  # Make torch available for this file's calculations and workflow.
from driving_rl.envs import make_env, flatten, govern_action, render_frame  # Make make_env, flatten, govern_action, render_frame available for this file's calculations and workflow.
from .training import load_policy, save_json  # Make load_policy, save_json available for this file's calculations and workflow.


def record(checkpoint, output, density=1.0, scenario=18002, alpha=None, speed_cap=None):  # Define the record operation used by this workflow.
    if not 10000 <= scenario < 20000:  # Use this branch when not 10000 is at most the starting-traffic seed is below 20000.
        raise ValueError("Recordings must use development scenarios only")  # Reject this invalid case instead of continuing with misleading experiment results.
    output = Path(output)  # Set output to Path applied to output.
    if output.exists() and any(output.iterdir()):  # Use this branch when the result of output.exists and any applied to the result of output.iterdir.
        raise ValueError("Choose a new recording folder")  # Reject this invalid case instead of continuing with misleading experiment results.
    output.mkdir(parents=True, exist_ok=True)  # The result of output.mkdir.
    learner, saved = load_policy(checkpoint)  # Set learner, saved to load policy applied to checkpoint.
    config = saved["config"]  # Set config to the entries of saved selected by 'config'.
    if alpha is None:  # Use this branch when the fraction of low-return predictions used to score actions is None.
        alpha = config["behavior_alpha"]  # Set the fraction of low-return predictions used to score actions to the entries of config selected by 'behavior_alpha'.
    if not 0 < alpha <= 1:  # Use this branch when not 0 is below the fraction of low-return predictions used to score actions is at most 1.
        raise ValueError("Risk fraction must be in (0,1]")  # Reject this invalid case instead of continuing with misleading experiment results.
    policy = config["algorithm"] in ("a2c", "ppo")  # Set policy to the entries of config selected by 'algorithm' belongs to 'a2c', 'ppo'.
    if policy and alpha != 1:  # Use this branch when policy and the fraction of low-return predictions used to score actions differs from 1.
        raise ValueError("A scalar actor-critic has no return quantiles for tail scoring")  # Reject this invalid case instead of continuing with misleading experiment results.
    env = make_env(density=density, render=True)  # Set env to a highway simulator configured with.
    frames, states = [], []  # Set frames, states to , .
    rewards = []  # Set the observed rewards to .
    observation, _ = env.reset(seed=scenario)  # Set the currently observed traffic features, the unused result to the result of env.reset.
    try:  # Run this work with the error handling or resource cleanup specified below.
        while True:  # Keep processing while True.
            frame = render_frame(env)  # Set frame to render frame applied to env.
            frames.append(frame)  # Add frame to frames.
            filename = f"frame_{len(states):03d}.png"  # Set filename to f'frame {len(states):03d}.png'.
            Image.fromarray(frame).save(output / filename)  # Image.fromarray(frame).save applied to (output divided by filename).
            inputs = torch.tensor(flatten(observation)).unsqueeze(0)  # Set inputs to torch.tensor(flatten(observation)).unsqueeze applied to 0.
            with torch.no_grad():  # Treat predictions in this block as fixed learning targets or inference results; do not backpropagate through them.
                if policy:  # Use this branch when policy.
                    distribution, value = learner.online(inputs)  # Set distribution, value to learner.online applied to inputs.
                    values = distribution.probs[0].tolist()  # Set values to the entries of distribution.probs selected by 0 as a list that can be saved in JSON.
                    quantiles = None  # Set quantiles to None.
                    critic = float(value.item())  # Set critic to value extracted as a plain scalar as a floating-point value.
                else:  # Handle the alternative when the earlier condition (policy) is false.
                    if learner.is_iqn:  # Use this branch when learner.is iqn.
                        quantiles = learner.online(inputs, learner.grid(1))[0].tolist()  # Set quantiles to the entries of learner.online applied to inputs, learner.grid applied to 1 selected by 0 as a list that can be saved in JSON.
                    else:  # Handle the alternative when the earlier condition (learner.is iqn) is false.
                        quantiles = learner.online(inputs)[0].tolist()  # Set quantiles to the entries of learner.online applied to inputs selected by 0 as a list that can be saved in JSON.
                    values = learner.scores(inputs, alpha)[0].tolist()  # Set values to the entries of learner.scores applied to inputs, the fraction of low-return predictions used to score actions selected by 0 as a list that can be saved in JSON.
                    critic = None  # Set critic to None.
            action = learner.act(flatten(observation), alpha, training=False)  # Set action to learner.act applied to the 40 network inputs flattened from the currently observed traffic features, the fraction of low-return predictions used to score actions.
            applied = action if speed_cap is None else govern_action(env, observation, action, speed_cap)  # Set applied to action when speed cap is None, otherwise govern action applied to env, the currently observed traffic features, action, speed cap.
            states.append({"frame": filename, "time": len(rewards), "action": applied, "proposed": action,  # Add the named settings or measurements assembled below to states.
                           "speed": float(env.unwrapped.vehicle.speed), "scores": values,  # Record 'speed' as env.unwrapped.vehicle.speed as a floating-point value.
                           "quantiles": quantiles, "critic": critic, "observation": np.asarray(observation).tolist()})  # Record 'quantiles' as quantiles.
            observation, reward, terminal, cutoff, _ = env.step(applied)  # Set the currently observed traffic features, reward, terminal, cutoff, the unused result to env.step applied to applied.
            rewards.append(float(reward))  # Add reward as a floating-point value to the observed rewards.
            if terminal or cutoff:  # Use this branch when terminal or cutoff.
                frame = render_frame(env)  # Set frame to render frame applied to env.
                frames.append(frame)  # Add frame to frames.
                filename = f"frame_{len(states):03d}.png"  # Set filename to f'frame {len(states):03d}.png'.
                Image.fromarray(frame).save(output / filename)  # Image.fromarray(frame).save applied to (output divided by filename).
                states.append({"frame": filename, "time": len(rewards), "action": None,  # Add the named settings or measurements assembled below to states.
                               "speed": float(env.unwrapped.vehicle.speed), "scores": None, "quantiles": None})  # Record 'speed' as env.unwrapped.vehicle.speed as a floating-point value.
                result = {"name": config["name"], "step": saved["step"], "scenario": scenario,  # Set result to the named settings or measurements assembled below.
                          "density": density, "alpha": alpha, "speed_cap": speed_cap,  # Record 'density' as the traffic-density setting.
                          "actor_critic": policy, "crashed": bool(env.unwrapped.vehicle.crashed),  # Record 'actor_critic' as policy.
                          "reward": sum(rewards), "states": states,  # Record 'reward' as sum applied to the observed rewards.
                          "scope": "One predetermined development recording; no counterfactual outcomes or confirmation evidence."}  # Record 'scope' as the report text.
                break  # Stop this loop now that its stopping condition has been reached.
    finally:  # Always release resources here, including after an error or interruption.
        env.close()  # The result of env.close.
    save_json(output / "recording.json", result)  # Save the following results/settings as json: the path to 'recording.json' inside output, result.
    imageio.mimsave(output / "driving.gif", frames, duration=1000, loop=0)  # Imageio.mimsave applied to the path to 'driving.gif' inside output, frames.
    payload = json.dumps(result).replace("<", "\\u003c")  # Set payload to json.dumps(result).replace applied to '<', '\\u003c'.
    page = '''<!doctype html><html><head><meta charset="utf-8"><title>Inside the new learner</title>
<style>body{font:17px/1.6 system-ui;max-width:1100px;margin:auto;padding:30px;background:#f4f7fb;color:#172a40}img,svg,input{width:100%}td,th{padding:8px;text-align:left}section{background:white;padding:20px;margin:20px 0;border-radius:12px}svg{height:280px}table{width:100%}.actual{background:#d8f2e7}</style></head><body>
<h1 id="title"></h1><p id="outcome"></p><p>This is one saved development trajectory. Scores are predictions, not crash probabilities. Actor-critics show action probabilities instead. Changing the frame never changes the recorded action.</p>
<section><img id="frame" alt="Saved highway frame"><input id="time" type="range" min="0" value="0" step="1"><p id="status"></p></section>
<section><h2>Action scores in this observation</h2><table><thead><tr><th>Action</th><th>Score / probability</th><th>Recorded choice</th></tr></thead><tbody id="scores"></tbody></table><p id="critic"></p><svg id="curve" viewBox="0 0 1000 280" aria-label="Raw return quantiles"></svg><p>For distributional learners, the horizontal axis is quantile fraction and the vertical axis is predicted return. Curves preserve output order and do not hide crossings. DQN supplies only one mean per action.</p></section>
<script>
const data = __DATA__; // Read the recorded states, not a live simulator.
const actions = ['Lane left','Maintain','Lane right','Faster','Slower']; // Name the five maneuver indices.
const colors = ['#2474bb','#9170b6','#16836f','#d36b21','#c53b48']; // Keep action colors consistent across frames.
function element(id) { return document.getElementById(id); } // Find the display for this measurement.
element('title').textContent = data.name + ' at ' + data.step + ' training steps'; // Identify the actual checkpoint.
element('outcome').textContent = 'Scenario ' + data.scenario + ', density ' + data.density + ': ' + (data.crashed ? 'collision recorded' : 'time cutoff without collision') + '. Episode reward ' + data.reward.toFixed(2); // Report this example's measured outcome.
element('time').max = data.states.length - 1; // Stop at the saved final frame.
function update() { // Display one saved observation and its decision.
  const state = data.states[Number(element('time').value)]; // Read the chosen recorded second.
  element('frame').src = state.frame; // Show its saved simulator image.
  element('status').textContent = 't=' + state.time + ' s; speed ' + state.speed.toFixed(2) + ' m/s; ' + (state.action === null ? 'ended' : 'network proposed ' + actions[state.proposed] + ', applied ' + actions[state.action]); // Distinguish proposals from governor overrides.
  const body = element('scores'); body.replaceChildren(); // Remove the previous frame's action scores.
  element('curve').replaceChildren(); element('critic').textContent = ''; // Never carry old predictions into a terminal frame.
  if (!state.scores) return; // The terminal frame has no issued decision.
  for (let a = 0; a < 5; a += 1) { // Show the score of every available action.
    const row = document.createElement('tr'); // Create one maneuver row.
    if (a === state.action) row.className = 'actual'; // Mark the maneuver actually executed.
    for (const text of [actions[a], state.scores[a].toFixed(4), a === state.action ? 'Applied' : '']) { // Keep labels, values, and actual action together.
      const cell = document.createElement('td'); cell.textContent = text; row.appendChild(cell); // Display the measurement as text.
    } // Finish this maneuver's cells.
    body.appendChild(row); // Add this action to the comparison.
  } // Finish the five-action table.
  if (data.actor_critic) { element('critic').textContent = 'Critic expected return: ' + state.critic.toFixed(3); return; } // A scalar critic is not a return distribution.
  if (state.quantiles[0].length === 1) return; // Do not draw DQN means as quantile curves.
  let low = Infinity, high = -Infinity; // Find the numerical plotting bounds.
  for (const values of state.quantiles) for (const value of values) { low = Math.min(low,value); high = Math.max(high,value); } // Include every action and head.
  high = Math.max(high, low + .01); // Keep the vertical scale defined even for constant predictions.
  for (let a = 0; a < 5; a += 1) { // Draw each action's raw quantile order.
    const values = state.quantiles[a]; const points = []; // Collect plotting coordinates for this action.
    for (let i = 0; i < values.length; i += 1) points.push((40 + 920*(i+.5)/values.length) + ',' + (20 + 220*(high-values[i])/(high-low))); // Map assigned fractions and predicted returns into the chart.
    const line = document.createElementNS('http://www.w3.org/2000/svg','polyline'); // Create a line without rasterizing the predictions.
    line.setAttribute('points',points.join(' ')); line.setAttribute('fill','none'); line.setAttribute('stroke',colors[a]); element('curve').appendChild(line); // Plot the recorded numerical values.
  } // Finish the five return curves.
} // Finish this frame's explanation.
element('time').addEventListener('input',update); update(); // Refresh when the reader scrubs through saved time.
</script></body></html>'''
    (output / "index.html").write_text(page.replace("__DATA__", payload))  # (output / 'index.html').write text applied to page.replace applied to '__data__', payload.
    return result  # Return result.
