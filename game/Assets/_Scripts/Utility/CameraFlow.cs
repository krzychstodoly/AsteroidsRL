using UnityEngine;

[RequireComponent(typeof(Camera))]
public class CameraFlow : MonoBehaviour
{
    [Header("Target")]
    [SerializeField] private Transform target;

    [Header("Follow")]
    [Tooltip("Im większe, tym kamera bardziej 'ociąga się' za graczem.")]
    [SerializeField] private float followSmoothTime = 0.25f;

    [Header("Look Ahead")]
    [Tooltip("Ile jednostek wyprzedzenia na 1 jednostkę prędkości.")]
    [SerializeField] private float lookAheadFactor = 0.4f;
    [SerializeField] private float maxLookAhead = 3f;
    [Tooltip("Jak szybko look-ahead reaguje na zmianę kierunku.")]
    [SerializeField] private float lookAheadSmoothTime = 0.5f;

    [Header("Speed Zoom")]
    [SerializeField] private bool useSpeedZoom = true;
    [SerializeField] private float minZoom = 5f;
    [SerializeField] private float maxZoom = 6.5f;
    [Tooltip("Prędkość, przy której zoom osiąga maksimum (ustaw jak maxSpeed gracza).")]
    [SerializeField] private float speedForMaxZoom = 10f;
    [SerializeField] private float zoomSmoothTime = 0.6f;

    private Camera cam;

    private Vector3 lastTargetPosition;
    private Vector2 estimatedVelocity;
    private Vector2 lookAheadOffset;

    private Vector3 followVelocity;
    private Vector2 lookAheadVelocity;
    private float zoomVelocity;

    private void Awake()
    {
        cam = GetComponent<Camera>();
    }

    private void Start()
    {
        if (target == null)
        {
            Debug.LogError("SmoothCameraFollow: brak przypisanego Target.", this);
            enabled = false;
            return;
        }

        lastTargetPosition = target.position;
        transform.position = new Vector3(target.position.x, target.position.y, transform.position.z);

        if (useSpeedZoom)
            cam.orthographicSize = minZoom;
    }

    private void LateUpdate()
    {
        float dt = Time.deltaTime;
        if (dt <= 0f) return;

        Vector3 currentTargetPosition = target.position;
        Vector2 rawVelocity = (currentTargetPosition - lastTargetPosition) / dt;
        lastTargetPosition = currentTargetPosition;

        estimatedVelocity = Vector2.Lerp(estimatedVelocity, rawVelocity, 1f - Mathf.Exp(-12f * dt));

        Vector2 desiredLookAhead = Vector2.ClampMagnitude(estimatedVelocity * lookAheadFactor, maxLookAhead);
        lookAheadOffset = Vector2.SmoothDamp(
            lookAheadOffset, desiredLookAhead, ref lookAheadVelocity, lookAheadSmoothTime);

        Vector3 desiredPosition = new Vector3(
            currentTargetPosition.x + lookAheadOffset.x,
            currentTargetPosition.y + lookAheadOffset.y,
            transform.position.z);

        transform.position = Vector3.SmoothDamp(
            transform.position, desiredPosition, ref followVelocity, followSmoothTime);

        if (useSpeedZoom && cam.orthographic)
        {
            float speedRatio = Mathf.Clamp01(estimatedVelocity.magnitude / speedForMaxZoom);
            float desiredZoom = Mathf.Lerp(minZoom, maxZoom, speedRatio);

            cam.orthographicSize = Mathf.SmoothDamp(
                cam.orthographicSize, desiredZoom, ref zoomVelocity, zoomSmoothTime);
        }
    }

    public void SnapToTarget()
    {
        if (target == null) return;

        lastTargetPosition = target.position;
        followVelocity = Vector3.zero;
        lookAheadVelocity = Vector2.zero;
        lookAheadOffset = Vector2.zero;
        estimatedVelocity = Vector2.zero;
        transform.position = new Vector3(target.position.x, target.position.y, transform.position.z);

        // zoom też wraca do startowego - inaczej spawnery (spawn tuż za krawędzią widoku)
        // startowałyby nowy epizod z innym polem widzenia niż poprzednio
        zoomVelocity = 0f;
        if (useSpeedZoom && cam != null && cam.orthographic)
            cam.orthographicSize = minZoom;
    }

#if UNITY_EDITOR
    private void OnValidate()
    {
        followSmoothTime = Mathf.Max(0.01f, followSmoothTime);
        lookAheadSmoothTime = Mathf.Max(0.01f, lookAheadSmoothTime);
        zoomSmoothTime = Mathf.Max(0.01f, zoomSmoothTime);
        maxZoom = Mathf.Max(minZoom, maxZoom);
    }
#endif
}