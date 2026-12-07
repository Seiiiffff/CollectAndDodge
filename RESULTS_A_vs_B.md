# Results: run A (2x128) vs run B (3x256)

Both runs: PPO, 1.5M steps, 9 parallel arenas, same rewards. Only the network size differs
(`Training/config_A_baseline.yaml` vs `Training/config_B_big_network.yaml`).
Values are the average of the last 10 checks (one check every 20,000 steps).

| | Start | Run A (2x128) | Run B (3x256) |
|---|---|---|---|
| Reward per episode | -1.2 | 16.6 | **19.4** |
| Goals per episode | 0 | 13.8 | **16.0** |
| Hit by a ball | 100% | 83% | **75%** |

## What the curves show
- Both runs learn the same way at first. Between about 150k and 600k steps the reward jumps from negative to about +15.
- After about 700k steps run B pulls ahead, so the bigger network helped.
- Run B is the model used in the project (`B_big_network.onnx`).

## Honest conclusion
- The agent learned **collecting** very well.
- It learned **dodging** only partly: it is still hit in most episodes (83% / 75%), but it survives about 4-5x longer than at the start.
- One possible reason (our guess, not tested): the -1 hit penalty is small next to +1 per goal, so being hit costs little compared with what the agent gains by collecting.

## Ideas to improve dodging
1. **Train longer** (more than 1.5M steps).
2. **Curriculum** (config D): start with slow balls and speed them up when reward is good.
3. **Bigger hit penalty** (for example -5) in `CollectDodgeAgent.cs`.
4. **Config E** (`Training/config_E_low_learning_rate.yaml`): B with a lower learning rate (1e-4) and more exploration (beta 0.01). Written, not trained yet.

Configs C (curiosity) and D (curriculum) are also ready but not trained yet.
