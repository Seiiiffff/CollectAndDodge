# Compatibility notes (tested by Ayham)

## Opening the project with a newer Unity editor
The project was built with Unity 6000.3.1f1. I did not have that version installed (about 9 GB), so I tried the newer **6000.6.9f1** on a copy of the project.

- Unity Hub asks "Change Editor version?" and re-imports the project. This took a couple of minutes.
- The project opened without errors, with ML-Agents 4.0.3 and the Input System as in `Packages/manifest.json`.
- Only one warning appeared: `EnvironmentBuilder.cs(134,22): warning CS0618: Object.FindFirstObjectByType<T>() is obsolete ... Use FindAnyObjectByType`. It is harmless, but the call could be changed in a later commit.
- The **RL Project** menu is there with all five entries.
- **RL Project -> 4. Use Trained Model** set `B_big_network.onnx` on the agent.
- **RL Project -> 5. Open Test Scene and Play** started the Test scene. The Console says "Couldn't connect to trainer ... Will perform inference instead", which is expected because no trainer is running. The agent moved around the arena and the goal and the balls changed position.

## Gotcha: "Use Trained Model" picks the newest .onnx
The menu uses the **newest** `.onnx` file in `Assets/RLProject/Models/`. After copying or unzipping the project all files can get the same date, so it may pick run A instead of run B. If the Console message does not say `B_big_network.onnx`, drag `B_big_network.onnx` onto Behavior Parameters -> Model of the Agent by hand (Behavior Type = Inference Only).
