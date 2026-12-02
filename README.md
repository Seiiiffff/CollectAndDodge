# Collect & Dodge: Unity ML-Agents project
**Reinforcement Learning course project, University of Debrecen. Team: Seif + Ayham.**

A blue cube agent lives in a 3D arena. It must **collect the yellow goal** and **dodge or jump over the red balls** that roll across the arena. It learns this by itself with **PPO** (reinforcement learning).

> **Trained models:** download `B_big_network.onnx` (the better one) from **[Releases → v1.1](https://github.com/Seiiiffff/CollectAndDodge/releases/tag/v1.1)** (and `A_baseline.onnx` from [v1.0](https://github.com/Seiiiffff/CollectAndDodge/releases/tag/v1.0) if you want it) and put it in `Assets/RLProject/Models/`. Then in Unity: **RL Project → 4. Use Trained Model**, then **RL Project → 5. Open Test Scene and Play**.

---

## 0. What you need to do (short version)

| Who | What |
|---|---|
| **Seif** | Let training run A finish → copy the model into the project → upload to GitHub → add Ayham as collaborator (done ✅) |
| **Ayham** | Download the project from GitHub → open in Unity → read "How it works" → make his commits |
| **Both** | Make 3–5 commits each, train B (and C/D if there is time), take TensorBoard screenshots, read "How it works" + "Teacher questions" |

---

## 1. Versions we use (important: they must match)

| Thing | Version |
|---|---|
| Unity | **6000.3.1f1** (Unity 6.3 LTS), template 3D (Built-in) |
| ML-Agents Unity package | **com.unity.ml-agents 4.0.3** (already in `Packages/manifest.json`) |
| Python | **3.10.12** (in a conda environment called `mlagents`) |
| ml-agents Python | **1.1.0** |
| PyTorch | **2.2.2** (NOT newer, newer versions crash when saving the model) |
| grpcio | **1.48.1** from conda (1.48.2 can't be compiled on new Macs) |

---

## 2. Python setup on a Mac (M1/M2/M3/M4), the version that works

Paste these one block at a time in Terminal. This is exactly what worked on Seif's Mac.

**a) Install Miniconda + Python 3.10.12**
```bash
curl -L -o ~/miniconda.sh https://repo.anaconda.com/miniconda/Miniconda3-latest-MacOSX-arm64.sh
bash ~/miniconda.sh -b -p ~/miniconda3
eval "$(~/miniconda3/bin/conda shell.zsh hook)"
~/miniconda3/bin/conda init zsh
conda create -n mlagents -c conda-forge --override-channels python=3.10.12 -y
conda activate mlagents
```

**b) Install ML-Agents (with the fixes)**
```bash
conda install -c conda-forge --override-channels "grpcio<=1.48.2" -y
pip install uv
echo "grpcio<=1.48.2" > ~/grpc-override.txt
uv pip install --python "$(which python)" mlagents==1.1.0 tensorboard --override ~/grpc-override.txt
pip install "setuptools<70"
pip install "torch==2.2.2"
mlagents-learn --help
```
If the last line prints a long help text, it works. Red "dependency conflict" warnings about grpcio / setuptools are OK.

**Why the fixes (if the teacher asks):**
- `grpcio` 1.48.2 is too old to compile on new Macs → we use the ready-made 1.48.1 from conda.
- New `setuptools` removed `pkg_resources`, which ML-Agents uses → `setuptools<70`.
- New PyTorch needs `onnxscript` to save models → `torch==2.2.2`.

**On Windows (Ayham, if he has Windows):** usually simpler:
```bash
conda create -n mlagents python=3.10.12 -y
conda activate mlagents
pip install mlagents==1.1.0 tensorboard
pip install "setuptools<70" "torch==2.2.2"
mlagents-learn --help
```

**Every new Terminal window:** run `conda activate mlagents` first.

---

## 3. Open the project in Unity

1. Unity Hub → **Add** → **Add project from disk** → choose the `CollectAndDodge` folder.
2. Open it with **Unity 6000.3.1f1**. The first time takes a few minutes.
3. Scenes are in `Assets/RLProject/Scenes/`:
   - **Training.unity**: 9 environments, used for training
   - **Test.unity**: 1 environment, used to watch the trained agent
4. If the scenes are missing or broken: top menu **RL Project → 1. Build Training Scene** and **RL Project → 2. Build Test Scene**.

**Play it yourself (test):** open Test.unity, click `Environment_0 → Agent`, and in the Inspector set **Behavior Parameters → Behavior Type = Heuristic Only**, then press Play.
W/S = forward/back, A/D = sideways, Q/E = turn, Space = jump. **Set it back to Default afterwards!**

---

## 4. Train

```bash
conda activate mlagents
cd ~/CollectAndDodge
mlagents-learn Training/config_A_baseline.yaml --run-id=A_baseline
```
When it says **"Start training by pressing the Play button"**, open **Training.unity** and press **Play within 60 seconds** (otherwise it times out and you have to start again).

Every 20,000 steps it prints `Mean Reward`. It should go up. One run (1.5M steps) takes **about 25–30 min** on an M-chip Mac.

| Run | Command | What it tests |
|---|---|---|
| A | `mlagents-learn Training/config_A_baseline.yaml --run-id=A_baseline` | Baseline: 2 layers × 128 neurons |
| B | `mlagents-learn Training/config_B_big_network.yaml --run-id=B_big_network` | Bigger network: 3 × 256 |
| C | `mlagents-learn Training/config_C_curiosity.yaml --run-id=C_curiosity` | + curiosity reward |
| D | `mlagents-learn Training/config_D_curriculum.yaml --run-id=D_curriculum` | Curriculum: balls start slow, get faster |

- Training stopped or crashed? Continue with `--resume` at the end of the command.
- Start a run again from zero: `--force`.
- Stop early: **Ctrl + C** in Terminal (the model is still saved).

**Results (1.5M steps each, average of the last 10 checks):**

| | Start | Run A (2×128) | Run B (3×256) |
|---|---|---|---|
| Reward per episode | −1.2 | 16.6 | **19.4** |
| Goals per episode | 0 | 13.8 | **16.0** |
| Hit by a ball | 100% | 83% | **75%** |

Run B (bigger network) is better, so its model `B_big_network.onnx` is the one used in the project.

---

## 5. TensorBoard (compare the runs)

In a **second** Terminal window:
```bash
conda activate mlagents
cd ~/CollectAndDodge
tensorboard --logdir results
```
Open **http://localhost:6006** in a browser. Take screenshots of:
- `Environment/Cumulative Reward`: goes up = it learns
- `Environment/Episode Length`
- `Custom/GoalsPerEpisode`: our own graph: goals per episode
- `Custom/HitByBallRate`: our own graph: how often it gets hit (should go down)
- `Losses/Policy Loss`, `Losses/Value Loss`, `Policy/Entropy`

Tick all runs (A, B, C, D) on the left so they are on the same graph.

---

## 6. Watch the trained agent

1. Make a folder `Assets/RLProject/Models` (in Unity's Project window: right click → Create → Folder).
2. Copy `results/A_baseline/CollectAndDodge.onnx` into it (drag it from Finder into that folder in Unity).
3. Open **Test.unity** → click `Environment_0 → Agent` → **Behavior Parameters**:
   - **Model** → drag `CollectAndDodge.onnx` in
   - **Behavior Type** → **Inference Only**
4. Press Play and watch it collect goals and dodge.

To show the trained agent in **all 9** environments: open `Assets/RLProject/Prefabs/Environment.prefab`, put the model on the Agent there, then open Training.unity and press Play **without** the Terminal trainer running.

---

## 7. GitHub

The `.gitignore` is already set, so `Library/`, `Temp/`, `results/` etc. are NOT uploaded (they're huge and Unity recreates them).

**Easiest: GitHub Desktop app** (https://desktop.github.com)

**Seif (once):**
1. GitHub Desktop → **File → Add Local Repository** → choose `~/CollectAndDodge` → it says "not a git repository" → click **create a repository** → Create.
2. Click **Publish repository** (untick "Keep this code private" if the teacher needs to see it, or keep it private and add the teacher).
3. On github.com → your repo → **Settings → Collaborators → Add people** → add Ayham (`ay3nu`) (done ✅).

**Ayham:**
1. Accept the invite email.
2. GitHub Desktop → **File → Clone repository** → choose the repo.
3. Open it with Unity Hub (**Add → Add project from disk**).

**Making a commit (both):** change something → GitHub Desktop shows the changes → write a summary → **Commit to main** → **Push origin**. Always **Fetch/Pull first** before you start working, so you don't overwrite each other.

### Suggested commits (3–5 each)

**Seif**
1. "Add agent script (observations, 4 continuous actions, rewards)": `CollectDodgeAgent.cs`
2. "Add ball spawner and rolling balls": `BallSpawner.cs`, `ObstacleBall.cs`
3. "Add editor tool that builds scenes with 9 parallel environments": `EnvironmentBuilder.cs` + scenes
4. "Add trained model from run A": `Assets/RLProject/Models/A_baseline.onnx`

**Ayham**
1. "Add baseline and big-network YAML configs": configs A + B
2. "Add curiosity and curriculum YAML configs": configs C + D
3. "Add trained model from run B": B's `.onnx`
4. "Add TensorBoard screenshots and results": `Docs/` folder with screenshots + update this README's results
5. (optional) small tuning, e.g. try a different `learning_rate` and add a config E

Tip: it's fine to upload the project first in one commit and then make each person's changes as separate commits (for example Ayham adds configs C/D, the models and the screenshots).

---

## 8. How it works (READ THIS, the teacher may ask either of you)

### The environment
- 20 × 20 m arena with 4 walls (3D).
- **Agent**: blue cube with a white "eye" in front.
- **Goal**: yellow sphere. When touched, it moves to a new random place.
- **Balls**: red, spawn every ~1.5 s at a random edge, roll straight across. **Half of them are aimed at the agent.**
- **9 copies** of the arena train at the same time (parallel environments) → 9× more experience per second.

### Observations (what the agent "sees")
1. **RayPerceptionSensor3D**: 17 rays all around the agent (360°). Each ray tells *what* it hits (Goal / Obstacle / Wall) and *how far* it is.
2. **7 numbers** (in `CollectObservations`):
   - own speed (x, z, y): 3
   - is it on the ground (1/0): 1
   - direction to the goal from the agent's view (x, z): 2
   - distance to the goal: 1

### Actions (4 continuous, each between −1 and 1)
| # | Meaning |
|---|---|
| 0 | move forward / backward |
| 1 | move right / left |
| 2 | turn right / left |
| 3 | jump (if > 0.5 and on the ground) |

The agent decides every **5 physics steps** (`DecisionRequester`) and repeats the action in between.

### Rewards
| Event | Reward | Why |
|---|---|---|
| Touch the goal | **+1** | the main task |
| Hit by a ball | **−1** and episode ends | dodging is the second task |
| Bump into a wall | −0.1 | don't run into walls |
| Each jump | −0.01 | don't jump all the time |
| Getting closer to the goal | small + | **reward shaping**, makes learning faster |
| Every step | −1/3000 | hurry up |

An episode ends when the agent is hit or after **3000 steps** (`MaxStep`).

### Algorithm
**PPO** (Proximal Policy Optimization), the same as in the CartPole and Treasure labs. The neural network takes the observations and outputs the 4 actions.

### The 4 experiments
- **A vs B**: does a bigger network (3 × 256 instead of 2 × 128) learn better or just slower?
- **C**: curiosity gives extra reward for new situations, so does it help exploring?
- **D**: curriculum: start easy (slow balls), get harder when reward > threshold.

### Files
| File | What it does |
|---|---|
| `Assets/RLProject/Scripts/CollectDodgeAgent.cs` | the agent: observations, actions, rewards, keyboard control |
| `Assets/RLProject/Scripts/BallSpawner.cs` | spawns balls; reads curriculum values from YAML |
| `Assets/RLProject/Scripts/ObstacleBall.cs` | moves one ball, deletes it when it leaves the arena |
| `Assets/RLProject/Editor/EnvironmentBuilder.cs` | the **RL Project** menu: builds tags, prefabs, scenes |
| `Training/config_*.yaml` | our own PPO settings (4 experiments) |

---

## 9. Teacher questions: quick answers

- **Why continuous actions?** Movement speed and turning are smooth values, not just left/right. We have 4 → "3+ dimensional action space".
- **Why ray sensors and vector observations?** Rays see balls and walls around it; the vector gives exact info about itself and the goal.
- **Why parallel environments?** More experience per second → faster training.
- **What is gamma 0.99?** How much future rewards count. 0.99 = it plans ahead (dodging now to collect goals later).
- **Why reward shaping?** With only +1 for the goal, the agent rarely finds it at the start. The small "closer = better" reward guides it.
- **What does `normalize: true` do?** Scales observations so the network learns more stably.
- **What did TensorBoard show?** Cumulative reward going up from about −1.2 to +16.6 (A) and +19.4 (B) → it learned to collect goals (~14–16 per episode); dodging improved only partly (hit in 100% → 83% / 75% of episodes).
- **Did the bigger network help?** Yes, run B beat run A on reward, goals and hits.

---

## 10. Problems we already solved

| Error | Fix |
|---|---|
| `command not found: mlagents-learn` | `conda activate mlagents` first |
| `Failed to build 'grpcio'` | section 2b (conda grpcio + uv override) |
| `No module named 'pkg_resources'` | `pip install "setuptools<70"` |
| `No module named 'onnxscript'` (crash when saving) | `pip install "torch==2.2.2"`, then run again with `--resume` |
| `UnityTimeOutException` | you pressed Play too late, so run the command again and press Play within 60 s |
