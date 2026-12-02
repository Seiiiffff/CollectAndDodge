using UnityEngine;

// =====================================================================
//  ObstacleBall
//  A red ball that rolls in a straight line at a constant speed.
//  It is "kinematic": physics does not push it, we move it ourselves.
//  When it leaves the arena it destroys itself.
// =====================================================================
[RequireComponent(typeof(Rigidbody))]
public class ObstacleBall : MonoBehaviour
{
    private Rigidbody rb;
    private Vector3 velocity;   // world-space velocity
    private Transform envRoot;  // the Environment this ball belongs to
    private float limit;        // destroy when |x| or |z| is bigger than this
    private const float Radius = 0.5f;

    private void Awake()
    {
        rb = GetComponent<Rigidbody>();
        rb.isKinematic = true;
        rb.useGravity = false;
    }

    public void Launch(Vector3 worldVelocity, Transform environmentRoot, float destroyLimit)
    {
        velocity = worldVelocity;
        envRoot = environmentRoot;
        limit = destroyLimit;
        Destroy(gameObject, 15f); // safety: never live longer than 15 s
    }

    private void FixedUpdate()
    {
        if (envRoot == null) return;

        // Move forward
        rb.MovePosition(rb.position + velocity * Time.fixedDeltaTime);

        // Spin the ball so it looks like it is rolling
        if (velocity.sqrMagnitude > 0.01f)
        {
            Vector3 axis = Vector3.Cross(Vector3.up, velocity.normalized);
            float degrees = velocity.magnitude * Time.fixedDeltaTime / Radius * Mathf.Rad2Deg;
            rb.MoveRotation(Quaternion.AngleAxis(degrees, axis) * rb.rotation);
        }

        // Out of the arena? -> remove
        Vector3 local = envRoot.InverseTransformPoint(rb.position);
        if (Mathf.Abs(local.x) > limit || Mathf.Abs(local.z) > limit)
        {
            Destroy(gameObject);
        }
    }
}
