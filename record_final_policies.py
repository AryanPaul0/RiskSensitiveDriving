"""Record predetermined development demonstrations for the finished dashboard."""
import json  # Save a portable index of actual recorded rollouts.
from pathlib import Path  # Keep recordings with the final report assets.
import sys  # Use the same archived learner implementation as final evaluation.

ROOT = Path(__file__).resolve().parent  # Find the completed model artifacts.
FINAL = ROOT / 'results/final_study'  # Preserve the final analysis as one output tree.
sys.path.insert(0, str(FINAL / 'source'))  # Playback uses the original scientific implementation.
from driving_rl.envs import seed_everything  # Keep inference deterministic without training anything.
from driving_rl.extended.recording import record  # Reuse audited offscreen rendering and per-action prediction logging.


def main():  # Demonstration scenarios are fixed independently of final-test outcomes.
    seed_everything(0)  # Make model construction and CPU inference repeatable.
    choices = [('dqn','DQN','dqn',None),('ddqn','Double DQN','ddqn',None),('ddqn_governed','Double DQN + governor','ddqn',25.0),('qr_mean','QR-DQN · mean-trained','qr_mean',None),('qr_cautious','QR-DQN · cautiously trained','qr_cautious',None),('iqn_mean','IQN · mean-trained','iqn_mean',None),('iqn_cautious','IQN · cautiously trained','iqn_cautious',None),('a2c','A2C','a2c',None),('ppo','PPO','ppo',None)]  # Show all main model families and the prespecified simple governor.
    manifest = []  # Store the exact rollout selected by each dashboard control.
    for policy,label,name,cap in choices:  # No policy is omitted because its demonstration looks unfavorable.
        alphas = [0.25,0.5,1.0] if name.startswith(('qr','iqn')) else [1.0]  # Only distributional policies support the risk-fraction selector.
        for alpha in alphas:  # Each risk setting gets its own genuinely simulated recording.
            relative = f'recordings/{policy}_alpha{alpha:g}'  # Keep static browser paths independent of the machine's home directory.
            directory = FINAL / 'report' / relative  # Save frames next to their portable HTML dashboard.
            path = directory / 'recording.json'  # Reuse only a complete previously recorded rollout.
            if not path.exists():  # Do not rerender unchanged demonstrations unnecessarily.
                record(FINAL/'models'/f'{name}_seed0/final.pt',directory,density=2.0,scenario=18002,alpha=alpha,speed_cap=cap)  # Same training seed, development traffic seed, and density across all examples.
            result=json.loads(path.read_text())  # Include the actual saved states and outcomes in the final dashboard.
            assert result['scenario']==18002 and result['density']==2.0 and result['alpha']==alpha and result['speed_cap']==cap  # Refuse an unrelated cached demonstration.
            manifest.append({'policy':policy,'label':label,'alpha':alpha,'directory':relative,'recording':result})  # The risk selector can only display a rollout that really exists.
            print('RECORDED',relative,flush=True)  # Mark completion after numerical data and frames are available.
    (FINAL/'report/recordings.json').write_text(json.dumps(manifest,indent=2)+'\n')  # A single file preserves the complete playback index.


if __name__=='__main__':  # Importing this module must not run the simulator.
    main()  # Record development examples only when explicitly requested.
