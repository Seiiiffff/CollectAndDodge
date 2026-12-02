using Unity.MLAgents;
using Unity.MLAgents.Actuators;
using Unity.MLAgents.Sensors;
using UnityEngine;
#if ENABLE_INPUT_SYSTEM
using UnityEngine.InputSystem;
#endif

// =====================================================================
//  CollectDodgeAgent
//  The blue cube. Its job:
//    1) touch the yellow goal (+1 reward, then the goal moves somewhere new)
//    2) do NOT get hit by the red rolling balls (-1 reward, episode ends)
//
//  Actions (4 CONTINUOUS actions, each in [-1, 1]):
//    [0] move forward / backward
//    [1] move right / left (strafe)
//    [2] turn right / left
//    [3] jump  (jumps when the value is > 0.5 and the agent is on the ground)
//
//  Observations:
//    - 7 hand-coded numbers (see CollectObservations)
//    - a RayPerceptionSensor3D (added by the builder) that "sees"
//      the Goal, Obstacle (balls) and Wall tags all around the agent
// =====================================================================
[RequireComponent(typeof(Rigidbody))]
public class CollectDodgeAgent : Agent
{
    [Header("References (the builder fills these in)")]
    public Transform goal;
    public BallSpawner spawner;

    [Header("Movement")]
    public float moveSpeed = 6f;     // metres per second
    public float turnSpeed = 180f;   // degrees per second
    public float jumpSpeed = 6.5f;   // upward speed when jumping

    [Header("Arena")]
    public float arenaHalfSize = 9f; // agent and goal spawn inside [-9, 9]

    private Rigidbody rb;
    private float previousDistance;  // distance to goal in the last step

    // Numbers we send to TensorBoard (Custom/...) at the end of each episode
    private int goalsThisEpisode;
    private bool hitThisEpisode;
    private bool firstEpisode = true;

    // Called once when the agent is created
    public override void Initialize()
    {
        rb = GetComponent<Rigidbody>();
    }

    // Called at the start of every episode (= reset the environment)
    public override void OnEpisodeBegin()
    {
        // Send the stats of the episode that just finished to TensorBoard
        if (!firstEpisode)
        {
            var stats = Academy.Instance.StatsRecorder;
            stats.Add("Custom/GoalsPerEpisode", goalsThisEpisode);
            stats.Add("Custom/HitByBallRate", hitThisEpisode ? 1f : 0f);
        }
        firstEpisode = false;
        goalsThisEpisode = 0;
        hitThisEpisode = false;

        // Remove all balls of THIS environment
        spawner.ClearBalls();

        // Put the agent at a random place with a random rotation
        rb.linearVelocity = Vector3.zero;
        rb.angularVelocity = Vector3.zero;
        transform.localPosition = RandomPoint(0.5f);
        transform.localRotation = Quaternion.Euler(0f, Random.Range(0f, 360f), 0f);

        // Put the goal at a random place (not too close to the agent)
        MoveGoal();
    }

    // The "eyes" of the agent (besides the ray sensor). 7 numbers in total.
    public override void CollectObservations(VectorSensor sensor)
    {
        // Own speed, seen from the agent's point of view (3 numbers)
        Vector3 localVelocity = transform.InverseTransformDirection(rb.linearVelocity);
        sensor.AddObservation(localVelocity.x / moveSpeed);
        sensor.AddObservation(localVelocity.z / moveSpeed);
        sensor.AddObservation(localVelocity.y / jumpSpeed);

        // Is the agent standing on the ground? (1 number: 1 or 0)
        sensor.AddObservation(IsGrounded() ? 1f : 0f);

        // Direction to the goal, seen from the agent (2 numbers)
        Vector3 toGoal = goal.position - transform.position;
        toGoal.y = 0f;
        Vector3 localDirection = transform.InverseTransformDirection(toGoal.normalized);
        sensor.AddObservation(localDirection.x);
        sensor.AddObservation(localDirection.z);

        // Distance to the goal, scaled to about [0, 1] (1 number)
        float maxDistance = arenaHalfSize * 2f * 1.415f;
        sensor.AddObservation(toGoal.magnitude / maxDistance);
    }

    // Do the actions the neural network chose
    public override void OnActionReceived(ActionBuffers actions)
    {
        var a = actions.ContinuousActions;
        float forward = Mathf.Clamp(a[0], -1f, 1f);
        float strafe  = Mathf.Clamp(a[1], -1f, 1f);
        float turn    = Mathf.Clamp(a[2], -1f, 1f);
        float jump    = Mathf.Clamp(a[3], -1f, 1f);

        // 1) Move (keep the vertical speed so gravity / jumping still works)
        Vector3 move = transform.forward * forward + transform.right * strafe;
        if (move.sqrMagnitude > 1f) move.Normalize();
        Vector3 velocity = move * moveSpeed;
        velocity.y = rb.linearVelocity.y;
        rb.linearVelocity = velocity;

        // 2) Turn around the Y axis
        rb.MoveRotation(rb.rotation * Quaternion.Euler(0f, turn * turnSpeed * Time.fixedDeltaTime, 0f));

        // 3) Jump (only from the ground). Small cost so it doesn't jump all the time.
        if (jump > 0.5f && IsGrounded())
        {
            rb.linearVelocity = new Vector3(rb.linearVelocity.x, jumpSpeed, rb.linearVelocity.z);
            AddReward(-0.01f);
        }

        // Reward shaping: a tiny reward for getting closer to the goal
        float distance = FlatDistanceToGoal();
        AddReward(0.03f * (previousDistance - distance));
        previousDistance = distance;

        // Small time penalty each step, so the agent hurries up
        if (MaxStep > 0) AddReward(-1f / MaxStep);

        // Safety: if the agent somehow falls off the platform
        if (transform.localPosition.y < -2f)
        {
            AddReward(-1f);
            EndEpisode();
        }
    }

    // Lets YOU control the agent (Behavior Type = Heuristic Only) to test the scene
    //   W/S or Up/Down = forward/back, A/D or Left/Right = strafe,
    //   Q/E = turn, Space = jump
    public override void Heuristic(in ActionBuffers actionsOut)
    {
        var a = actionsOut.ContinuousActions;
#if ENABLE_INPUT_SYSTEM
        // New Input System (default in Unity 6)
        var kb = Keyboard.current;
        if (kb == null) return;
        a[0] = (kb.wKey.isPressed || kb.upArrowKey.isPressed ? 1f : 0f)
             - (kb.sKey.isPressed || kb.downArrowKey.isPressed ? 1f : 0f);
        a[1] = (kb.dKey.isPressed || kb.rightArrowKey.isPressed ? 1f : 0f)
             - (kb.aKey.isPressed || kb.leftArrowKey.isPressed ? 1f : 0f);
        a[2] = (kb.eKey.isPressed ? 1f : 0f) - (kb.qKey.isPressed ? 1f : 0f);
        a[3] = kb.spaceKey.isPressed ? 1f : -1f;
#else
        // Old Input Manager
        a[0] = Input.GetAxisRaw("Vertical");
        a[1] = Input.GetAxisRaw("Horizontal");
        a[2] = 0f;
        if (Input.GetKey(KeyCode.Q)) a[2] = -1f;
        if (Input.GetKey(KeyCode.E)) a[2] = +1f;
        a[3] = Input.GetKey(KeyCode.Space) ? 1f : -1f;
#endif
    }

    // Hit by something solid
    private void OnCollisionEnter(Collision collision)
    {
        if (collision.collider.CompareTag("Obstacle"))
        {
            // Hit by a ball: big penalty and the episode ends
            hitThisEpisode = true;
            AddReward(-1f);
            EndEpisode();
        }
        else if (collision.collider.CompareTag("Wall"))
        {
            // Bumping into a wall: small penalty
            AddReward(-0.1f);
        }
    }

    // Touched a trigger (the goal is a trigger)
    private void OnTriggerEnter(Collider other)
    {
        if (other.CompareTag("Goal"))
        {
            AddReward(1f);
            goalsThisEpisode++;
            MoveGoal(); // a new goal appears, the episode continues
        }
    }

    // ----------------- helper functions -----------------

    private bool IsGrounded()
    {
        // Short ray down from the centre of the cube (cube half height = 0.5)
        return Physics.Raycast(transform.position, Vector3.down, 0.6f,
                               ~0, QueryTriggerInteraction.Ignore);
    }

    private Vector3 RandomPoint(float y)
    {
        return new Vector3(Random.Range(-arenaHalfSize, arenaHalfSize), y,
                           Random.Range(-arenaHalfSize, arenaHalfSize));
    }

    private void MoveGoal()
    {
        // Try a few random spots and keep one that is at least 4 m from the agent
        Vector3 spot = RandomPoint(0.5f);
        for (int i = 0; i < 20; i++)
        {
            spot = RandomPoint(0.5f);
            Vector3 diff = spot - transform.localPosition;
            diff.y = 0f;
            if (diff.magnitude >= 4f) break;
        }
        goal.localPosition = spot;
        previousDistance = FlatDistanceToGoal();
    }

    private float FlatDistanceToGoal()
    {
        Vector3 d = goal.localPosition - transform.localPosition;
        d.y = 0f;
        return d.magnitude;
    }
}
