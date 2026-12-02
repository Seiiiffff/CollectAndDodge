using System.Collections.Generic;
using Unity.MLAgents;
using UnityEngine;

// =====================================================================
//  BallSpawner
//  Every few seconds it spawns a red ball at a random edge of the arena.
//  The ball rolls across the arena. Half of the time it is aimed at the
//  agent, so the agent must dodge or jump.
//
//  Speed and spawn time can be changed from the YAML file
//  (environment_parameters: ball_speed, spawn_interval) -> curriculum.
//  If the YAML doesn't set them, the values below are used.
// =====================================================================
public class BallSpawner : MonoBehaviour
{
    public GameObject ballPrefab;
    public Transform agent;

    public float arenaHalfSize = 9.5f;   // balls start on this edge
    public float spawnInterval = 1.5f;   // seconds between balls
    public float ballSpeed = 4f;         // metres per second
    [Range(0f, 1f)] public float aimAtAgentChance = 0.5f;

    private float timer;
    private readonly List<GameObject> balls = new List<GameObject>();

    private void FixedUpdate()
    {
        // Read values from the YAML curriculum (or use the defaults)
        var parameters = Academy.Instance.EnvironmentParameters;
        float speed = parameters.GetWithDefault("ball_speed", ballSpeed);
        float interval = parameters.GetWithDefault("spawn_interval", spawnInterval);

        timer += Time.fixedDeltaTime;
        if (timer >= interval)
        {
            timer = 0f;
            SpawnBall(speed);
        }

        // Forget balls that were already destroyed
        balls.RemoveAll(b => b == null);
    }

    private void SpawnBall(float speed)
    {
        Transform envRoot = transform.parent; // the Environment object
        float h = arenaHalfSize;
        float along = Random.Range(-h, h);

        // Pick one of the 4 edges
        Vector3 start;
        switch (Random.Range(0, 4))
        {
            case 0:  start = new Vector3(along, 0.5f,  h); break;
            case 1:  start = new Vector3(along, 0.5f, -h); break;
            case 2:  start = new Vector3( h, 0.5f, along); break;
            default: start = new Vector3(-h, 0.5f, along); break;
        }

        // Don't spawn a ball right on top of the agent (that would be unfair)
        Vector3 agentPos = agent.localPosition;
        if (Vector3.Distance(new Vector3(start.x, 0f, start.z),
                             new Vector3(agentPos.x, 0f, agentPos.z)) < 3f)
            return;

        // Aim at the agent, or at a random point in the middle
        Vector3 target = Random.value < aimAtAgentChance
            ? agentPos
            : new Vector3(Random.Range(-5f, 5f), 0.5f, Random.Range(-5f, 5f));

        Vector3 direction = target - start;
        direction.y = 0f;
        if (direction.sqrMagnitude < 0.01f) direction = -start; // fallback: to the centre
        direction.y = 0f;
        direction.Normalize();

        GameObject ball = Instantiate(ballPrefab, envRoot);
        ball.transform.localPosition = start;
        ball.GetComponent<ObstacleBall>().Launch(
            envRoot.TransformDirection(direction) * speed, envRoot, h + 0.6f);
        balls.Add(ball);
    }

    // Called by the agent at the start of every episode
    public void ClearBalls()
    {
        foreach (var b in balls)
        {
            if (b != null) Destroy(b);
        }
        balls.Clear();
        timer = 0f;
    }
}
