using System.Collections.Generic;
using UnityEditor;
using UnityEditor.SceneManagement;
using UnityEngine;
using UnityEngine.Rendering;
using Unity.MLAgents;
using Unity.MLAgents.Actuators;
using Unity.MLAgents.Policies;
using Unity.MLAgents.Sensors;

// =====================================================================
//  EnvironmentBuilder  (Editor only)
//  Adds a menu "RL Project" at the top of Unity. One click builds:
//    - the tags (Goal, Obstacle, Wall)
//    - materials (colours)
//    - Ball prefab + Environment prefab (floor, walls, agent, goal, spawner)
//    - Training scene with 9 environments side by side (parallel training)
//    - Test scene with 1 environment (to watch the trained model)
// =====================================================================
public static class EnvironmentBuilder
{
    private const string Root = "Assets/RLProject";
    private const string BehaviorName = "CollectAndDodge";
    private const float ArenaSize = 20f;   // inside size of the arena (20 x 20 m)
    private const float EnvSpacing = 40f;  // distance between parallel environments

    private static string EnvPrefabPath => Root + "/Prefabs/Environment.prefab";
    private static string BallPrefabPath => Root + "/Prefabs/Ball.prefab";

    [MenuItem("RL Project/1. Build Training Scene (9 parallel environments)")]
    public static void BuildTrainingScene() { BuildScene("Training", 3); }

    [MenuItem("RL Project/2. Build Test Scene (1 environment)")]
    public static void BuildTestScene() { BuildScene("Test", 1); }

    [MenuItem("RL Project/3. Rebuild Environment Prefab (resets prefab settings!)")]
    public static void RebuildPrefab()
    {
        AssetDatabase.DeleteAsset(EnvPrefabPath);
        AssetDatabase.DeleteAsset(BallPrefabPath);
        PrepareProject();
        CreateEnvironmentPrefab();
        Debug.Log("[RL Project] Environment prefab rebuilt. Now build the scenes again (menu 1 and 2).");
    }

    // Puts the newest .onnx file from Assets/RLProject/Models on the agent in the
    // Environment prefab (all 9 training copies + the test scene use this prefab).
    // Behavior Type stays "Default": with the trainer running it still trains,
    // without the trainer it uses this model (inference).
    [MenuItem("RL Project/4. Use Trained Model (newest .onnx in Models folder)")]
    public static void UseTrainedModel()
    {
        EnsureFolder(Root, "Models");
        string newestPath = null;
        System.DateTime newestTime = System.DateTime.MinValue;
        foreach (string guid in AssetDatabase.FindAssets("", new[] { Root + "/Models" }))
        {
            string path = AssetDatabase.GUIDToAssetPath(guid);
            if (!path.EndsWith(".onnx")) continue;
            System.DateTime time = System.IO.File.GetLastWriteTime(path);
            if (time > newestTime) { newestTime = time; newestPath = path; }
        }
        if (newestPath == null)
        {
            Debug.LogWarning("[RL Project] No .onnx file in " + Root + "/Models. Copy one from the results folder first.");
            return;
        }

        Object model = AssetDatabase.LoadMainAssetAtPath(newestPath);
        GameObject prefabRoot = PrefabUtility.LoadPrefabContents(EnvPrefabPath);
        var behavior = prefabRoot.GetComponentInChildren<BehaviorParameters>();

        var so = new SerializedObject(behavior);
        SerializedProperty modelProp = so.FindProperty("m_Model");
        if (modelProp == null)
        {
            // Fallback: find any object field with "Model" in its name
            var it = so.GetIterator();
            while (it.Next(true))
            {
                if (it.propertyType == SerializedPropertyType.ObjectReference && it.name.Contains("Model"))
                { modelProp = it.Copy(); break; }
            }
        }
        if (modelProp == null)
        {
            Debug.LogError("[RL Project] Could not find the Model field. Drag the .onnx onto Behavior Parameters > Model by hand.");
            PrefabUtility.UnloadPrefabContents(prefabRoot);
            return;
        }
        modelProp.objectReferenceValue = model;
        so.ApplyModifiedPropertiesWithoutUndo();
        PrefabUtility.SaveAsPrefabAsset(prefabRoot, EnvPrefabPath);
        PrefabUtility.UnloadPrefabContents(prefabRoot);
        Debug.Log("[RL Project] Model set on the agent: " + newestPath);
    }

    // Opens the Test scene and presses Play (to watch the trained agent)
    [MenuItem("RL Project/5. Open Test Scene and Play")]
    public static void OpenTestAndPlay()
    {
        if (!EditorSceneManager.SaveCurrentModifiedScenesIfUserWantsTo()) return;
        EditorSceneManager.OpenScene(Root + "/Scenes/Test.unity");
        EditorApplication.EnterPlaymode();
    }

    // ---------------------------------------------------------------

    private static void BuildScene(string sceneName, int grid)
    {
        if (!EditorSceneManager.SaveCurrentModifiedScenesIfUserWantsTo()) return;

        PrepareProject();

        // Reuse the prefab if it exists (so a model you put on it is kept)
        GameObject envPrefab = AssetDatabase.LoadAssetAtPath<GameObject>(EnvPrefabPath);
        if (envPrefab == null) envPrefab = CreateEnvironmentPrefab();

        var scene = EditorSceneManager.NewScene(NewSceneSetup.DefaultGameObjects, NewSceneMode.Single);

        int index = 0;
        for (int x = 0; x < grid; x++)
        {
            for (int z = 0; z < grid; z++)
            {
                var env = (GameObject)PrefabUtility.InstantiatePrefab(envPrefab);
                env.name = "Environment_" + index;
                env.transform.position = new Vector3(x * EnvSpacing, 0f, z * EnvSpacing);
                index++;
            }
        }

        // Camera that looks at all the environments
        Camera cam = Object.FindFirstObjectByType<Camera>();
        if (cam != null)
        {
            float centre = (grid - 1) * EnvSpacing / 2f;
            if (grid == 1)
                cam.transform.position = new Vector3(0f, 20f, -20f);
            else
                cam.transform.position = new Vector3(centre, 95f, centre - 80f);
            cam.transform.LookAt(new Vector3(centre, 0f, centre));
            cam.farClipPlane = 500f;
        }

        string scenePath = Root + "/Scenes/" + sceneName + ".unity";
        EditorSceneManager.SaveScene(scene, scenePath);
        Debug.Log("[RL Project] Built " + scenePath + " with " + index + " environment(s).");
    }

    private static void PrepareProject()
    {
        EnsureTags("Goal", "Obstacle", "Wall");
        EnsureFolder(Root, "Materials");
        EnsureFolder(Root, "Prefabs");
        EnsureFolder(Root, "Scenes");
    }

    // Builds the Environment prefab: floor, 4 walls, agent, goal, ball spawner
    private static GameObject CreateEnvironmentPrefab()
    {
        Material floorMat = GetMaterial("Floor", new Color(0.55f, 0.6f, 0.55f));
        Material wallMat  = GetMaterial("Wall",  new Color(0.3f, 0.3f, 0.35f));
        Material agentMat = GetMaterial("Agent", new Color(0.15f, 0.4f, 0.95f));
        Material eyeMat   = GetMaterial("AgentEye", Color.white);
        Material goalMat  = GetMaterial("Goal",  new Color(1f, 0.85f, 0.1f));
        Material ballMat  = GetMaterial("Ball",  new Color(0.9f, 0.15f, 0.15f));

        GameObject ballPrefab = AssetDatabase.LoadAssetAtPath<GameObject>(BallPrefabPath);
        if (ballPrefab == null) ballPrefab = CreateBallPrefab(ballMat);

        float h = ArenaSize / 2f; // 10
        var env = new GameObject("Environment");

        // Floor
        var floor = GameObject.CreatePrimitive(PrimitiveType.Cube);
        floor.name = "Floor";
        floor.transform.SetParent(env.transform, false);
        floor.transform.localPosition = new Vector3(0f, -0.25f, 0f);
        floor.transform.localScale = new Vector3(ArenaSize + 1f, 0.5f, ArenaSize + 1f);
        floor.GetComponent<Renderer>().sharedMaterial = floorMat;

        // Walls (3 m high so the agent can't jump out)
        CreateWall(env, "Wall_North", new Vector3(0f, 1.5f,  h + 0.25f), new Vector3(ArenaSize + 1f, 3f, 0.5f), wallMat);
        CreateWall(env, "Wall_South", new Vector3(0f, 1.5f, -h - 0.25f), new Vector3(ArenaSize + 1f, 3f, 0.5f), wallMat);
        CreateWall(env, "Wall_East",  new Vector3( h + 0.25f, 1.5f, 0f), new Vector3(0.5f, 3f, ArenaSize + 1f), wallMat);
        CreateWall(env, "Wall_West",  new Vector3(-h - 0.25f, 1.5f, 0f), new Vector3(0.5f, 3f, ArenaSize + 1f), wallMat);

        // Goal (yellow sphere, trigger)
        var goal = GameObject.CreatePrimitive(PrimitiveType.Sphere);
        goal.name = "Goal";
        goal.tag = "Goal";
        goal.transform.SetParent(env.transform, false);
        goal.transform.localPosition = new Vector3(5f, 0.5f, 5f);
        goal.transform.localScale = Vector3.one * 0.8f;
        goal.GetComponent<Collider>().isTrigger = true;
        goal.GetComponent<Renderer>().sharedMaterial = goalMat;

        // Agent (blue cube with a white "eye" so you can see where it looks)
        var agent = GameObject.CreatePrimitive(PrimitiveType.Cube);
        agent.name = "Agent";
        agent.transform.SetParent(env.transform, false);
        agent.transform.localPosition = new Vector3(0f, 0.5f, 0f);
        agent.GetComponent<Renderer>().sharedMaterial = agentMat;

        var eye = GameObject.CreatePrimitive(PrimitiveType.Cube);
        eye.name = "Eye";
        eye.transform.SetParent(agent.transform, false);
        eye.transform.localPosition = new Vector3(0f, 0.2f, 0.5f);
        eye.transform.localScale = new Vector3(0.6f, 0.2f, 0.1f);
        eye.GetComponent<Renderer>().sharedMaterial = eyeMat;
        Object.DestroyImmediate(eye.GetComponent<Collider>());

        var rb = agent.AddComponent<Rigidbody>();
        rb.mass = 1f;
        rb.constraints = RigidbodyConstraints.FreezeRotation;
        rb.interpolation = RigidbodyInterpolation.Interpolate;
        rb.collisionDetectionMode = CollisionDetectionMode.Continuous;

        // Agent script (this also adds Behavior Parameters automatically)
        var agentScript = agent.AddComponent<CollectDodgeAgent>();
        agentScript.MaxStep = 3000;

        var behavior = agent.GetComponent<BehaviorParameters>();
        behavior.BehaviorName = BehaviorName;
        behavior.BrainParameters.VectorObservationSize = 7;           // see CollectObservations
        behavior.BrainParameters.ActionSpec = ActionSpec.MakeContinuous(4); // 4 continuous actions

        // Ask for a decision every 5 physics steps
        var decision = agent.AddComponent<DecisionRequester>();
        decision.DecisionPeriod = 5;
        decision.TakeActionsBetweenDecisions = true;

        // Ray sensor: 17 rays all around the agent
        var rays = agent.AddComponent<RayPerceptionSensorComponent3D>();
        rays.SensorName = "RaySensor";
        rays.DetectableTags = new List<string> { "Goal", "Obstacle", "Wall" };
        rays.RaysPerDirection = 8;
        rays.MaxRayDegrees = 180f;
        rays.SphereCastRadius = 0.3f;
        rays.RayLength = 25f;
        rays.StartVerticalOffset = 0f;
        rays.EndVerticalOffset = 0f;

        // Ball spawner
        var spawnerGO = new GameObject("BallSpawner");
        spawnerGO.transform.SetParent(env.transform, false);
        var spawner = spawnerGO.AddComponent<BallSpawner>();
        spawner.ballPrefab = ballPrefab;
        spawner.agent = agent.transform;
        spawner.arenaHalfSize = h - 0.5f; // 9.5

        // Connect the references
        agentScript.goal = goal.transform;
        agentScript.spawner = spawner;
        agentScript.arenaHalfSize = h - 1f; // 9

        GameObject prefab = PrefabUtility.SaveAsPrefabAsset(env, EnvPrefabPath);
        Object.DestroyImmediate(env);
        AssetDatabase.SaveAssets();
        return prefab;
    }

    private static GameObject CreateBallPrefab(Material mat)
    {
        var ball = GameObject.CreatePrimitive(PrimitiveType.Sphere); // diameter 1
        ball.name = "Ball";
        ball.tag = "Obstacle";
        ball.GetComponent<Renderer>().sharedMaterial = mat;
        var rb = ball.AddComponent<Rigidbody>();
        rb.isKinematic = true;
        rb.useGravity = false;
        rb.interpolation = RigidbodyInterpolation.Interpolate;
        ball.AddComponent<ObstacleBall>();

        GameObject prefab = PrefabUtility.SaveAsPrefabAsset(ball, BallPrefabPath);
        Object.DestroyImmediate(ball);
        return prefab;
    }

    private static void CreateWall(GameObject parent, string name, Vector3 pos, Vector3 scale, Material mat)
    {
        var wall = GameObject.CreatePrimitive(PrimitiveType.Cube);
        wall.name = name;
        wall.tag = "Wall";
        wall.transform.SetParent(parent.transform, false);
        wall.transform.localPosition = pos;
        wall.transform.localScale = scale;
        wall.GetComponent<Renderer>().sharedMaterial = mat;
    }

    // Makes a coloured material that works in the Built-in AND URP render pipeline
    private static Material GetMaterial(string name, Color color)
    {
        string path = Root + "/Materials/" + name + ".mat";
        var existing = AssetDatabase.LoadAssetAtPath<Material>(path);
        if (existing != null) return existing;

        Shader shader = null;
        if (GraphicsSettings.currentRenderPipeline != null)
            shader = Shader.Find("Universal Render Pipeline/Lit");
        if (shader == null) shader = Shader.Find("Standard");

        var mat = new Material(shader);
        if (mat.HasProperty("_BaseColor")) mat.SetColor("_BaseColor", color);
        if (mat.HasProperty("_Color")) mat.SetColor("_Color", color);
        AssetDatabase.CreateAsset(mat, path);
        return mat;
    }

    private static void EnsureFolder(string parent, string name)
    {
        if (!AssetDatabase.IsValidFolder(parent + "/" + name))
            AssetDatabase.CreateFolder(parent, name);
    }

    private static void EnsureTags(params string[] names)
    {
        var tagManager = new SerializedObject(
            AssetDatabase.LoadAllAssetsAtPath("ProjectSettings/TagManager.asset")[0]);
        SerializedProperty tags = tagManager.FindProperty("tags");

        foreach (string tag in names)
        {
            bool found = false;
            for (int i = 0; i < tags.arraySize; i++)
            {
                if (tags.GetArrayElementAtIndex(i).stringValue == tag) { found = true; break; }
            }
            if (!found)
            {
                tags.InsertArrayElementAtIndex(tags.arraySize);
                tags.GetArrayElementAtIndex(tags.arraySize - 1).stringValue = tag;
            }
        }
        tagManager.ApplyModifiedPropertiesWithoutUndo();
        AssetDatabase.SaveAssets();
    }
}
