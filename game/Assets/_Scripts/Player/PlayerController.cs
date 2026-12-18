using UnityEngine;

[RequireComponent(typeof(ShipInput))]
public class PlayerController : MonoBehaviour
{
    [Header("Movement")]
    [SerializeField] private float acceleration = 0.7f;
    [SerializeField] private float maxSpeed = 2f;
    [SerializeField] private float brakeForce = 0.8f;

    [Header("Drag")]
    [SerializeField] private float thrustDrag = 0.5f;
    [SerializeField] private float coastDrag = 2.5f;

    [Header("Grip (arcade)")]
    [SerializeField] private float grip = 8f;

    [Header("Rotation")]
    [SerializeField] private float turnSpeed = 240f;
    [SerializeField] private float turnAcceleration = 2500f;
    [Range(0f, 0.8f)]
    [SerializeField] private float turnPenaltyAtMaxSpeed = 0.15f;

    [Header("Accelerators")]
    [SerializeField] private GameObject leftAccelerator;
    [SerializeField] private GameObject rightAccelerator;
    [SerializeField] private GameObject centerAccelerator;
    [SerializeField] private float acceleratorDeadzone = 0.1f;

    // TODO: Acceleration
    [SerializeField] private float accelerationForce2 = 2f;

    private ShipInput shipInput;

    private Vector2 velocity;
    private float rotationVelocity;

    public float MaxSpeed => maxSpeed;
    public Vector2 Velocity => velocity;
    /// <summary>Prędkość obrotu w stopniach/s (dodatnia = przeciwnie do wskazówek zegara, jak w Unity).</summary>
    public float AngularVelocity => rotationVelocity;
    public float TurnSpeed => turnSpeed;

    /// <summary>Zeruje ruch statku (reset epizodu).</summary>
    public void ResetState()
    {
        velocity = Vector2.zero;
        rotationVelocity = 0f;
    }

    private void Awake()
    {
        shipInput = GetComponent<ShipInput>();
    }

    private void Update()
    {
        Vector2 input = shipInput.Move;

        HandleMovement(input);
        HandleRotation(input);
        HandleAccelerators(input);

        // TODO: Accelerate
        // Strzelanie obsługuje PlayerWeaponController
    }

    private void HandleMovement(Vector2 input)
    {
        float dt = Time.deltaTime;
        Vector2 forward = transform.up;

        float thrust = Mathf.Max(0f, input.y);
        float brake = Mathf.Max(0f, -input.y);

        if (thrust > 0f)
        {
            velocity += forward * (thrust * acceleration * dt);

            float speed = velocity.magnitude;
            if (speed > 0.01f)
            {
                Vector2 aligned = forward * speed;
                float t = 1f - Mathf.Exp(-grip * thrust * dt);
                velocity = Vector2.Lerp(velocity, aligned, t);
            }
        }

        if (brake > 0f)
        {
            velocity = Vector2.MoveTowards(velocity, Vector2.zero, brakeForce * brake * dt);
        }

        float drag = thrust > 0f ? thrustDrag : coastDrag;
        velocity *= Mathf.Exp(-drag * dt);

        velocity = Vector2.ClampMagnitude(velocity, maxSpeed);

        transform.position += (Vector3)(velocity * dt);
    }

    private void HandleRotation(Vector2 input)
    {
        float dt = Time.deltaTime;

        float speedFactor = Mathf.Clamp01(velocity.magnitude / maxSpeed);
        float currentTurnSpeed = turnSpeed * (1f - turnPenaltyAtMaxSpeed * speedFactor);

        float targetRotationVelocity = -input.x * currentTurnSpeed;

        rotationVelocity = Mathf.MoveTowards(
            rotationVelocity,
            targetRotationVelocity,
            turnAcceleration * dt
        );

        transform.Rotate(0f, 0f, rotationVelocity * dt);
    }

    private void HandleAccelerators(Vector2 input)
    {
        bool thrusting = input.y > acceleratorDeadzone;
        bool turningRight = input.x > acceleratorDeadzone;
        bool turningLeft = input.x < -acceleratorDeadzone;
        bool goingStraight = thrusting && !turningRight && !turningLeft;

        // Środkowa: tylko gdy lecimy do przodu
        SetActive(centerAccelerator, thrusting);

        // Boczne: przy prostym locie obie, przy skręcie tylko ta po przeciwnej stronie
        SetActive(leftAccelerator, goingStraight || turningRight);
        SetActive(rightAccelerator, goingStraight || turningLeft);
    }

    private static void SetActive(GameObject obj, bool active)
    {
        if (obj != null && obj.activeSelf != active)
            obj.SetActive(active);
    }
}