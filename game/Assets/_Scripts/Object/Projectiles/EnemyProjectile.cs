using System;
using UnityEngine;

/// <summary>
/// Pocisk wystrzeliwany przez asteroidę. Leci prosto, rani tylko gracza (tag),
/// przelatuje przez asteroidy. Pulą zarządza AsteroidSpawner.
/// </summary>
[DefaultExecutionOrder(30)]
public class EnemyProjectile : MonoBehaviour
{
    // wszystkie pociski aktualizowane razem, w kolejności wystrzału (patrz OrderedTicker)
    private static readonly OrderedTicker<EnemyProjectile> Live = new OrderedTicker<EnemyProjectile>();

    [RuntimeInitializeOnLoadMethod(RuntimeInitializeLoadType.SubsystemRegistration)]
    private static void ResetStatics() => Live.Clear();

    [Header("Collision")]
    [SerializeField] private float radius = 0.03f;
    [Tooltip("Warstwy sprawdzane przy trafieniu (gracz jest na Default).")]
    [SerializeField] private LayerMask hitMask = 1;
    [SerializeField] private string playerTag = "Player";

    [Header("Visual")]
    [SerializeField] private Transform visual;
    [SerializeField] private float spinSpeed = 0f;
    [SerializeField] private float pulseAmount = 0.15f;
    [SerializeField] private float pulseSpeed = 18f;
    [SerializeField] private float endShrinkTime = 0.2f;

    [Header("Effects")]
    [SerializeField] private GameObject hitEffectPrefab;
    [SerializeField] private float hitEffectScale = 0.6f;

    public Vector2 Velocity { get; private set; }
    public float Damage { get; private set; }
    public float Radius => radius;

    private float lifeLeft;
    private float age;
    private bool released;
    private Action<EnemyProjectile> releaseCallback;
    private ContactFilter2D filter;
    private readonly RaycastHit2D[] hits = new RaycastHit2D[8];
    private Vector3 visualBaseScale = Vector3.one;
    private Quaternion visualBaseRotation = Quaternion.identity;

    private void Awake()
    {
        if (visual != null)
        {
            visualBaseScale = visual.localScale;
            visualBaseRotation = visual.localRotation;
        }

        filter = new ContactFilter2D();
        filter.SetLayerMask(hitMask);
        filter.useTriggers = false;
    }

    public void Launch(Vector2 velocity, float damage, float lifetime, Action<EnemyProjectile> release)
    {
        Velocity = velocity;
        Damage = damage;
        lifeLeft = lifetime;
        releaseCallback = release;
        released = false;
        age = 0f;
        Live.Add(this);

        float angle = Mathf.Atan2(velocity.y, velocity.x) * Mathf.Rad2Deg - 90f;
        transform.rotation = Quaternion.Euler(0f, 0f, angle);
        ApplyVisuals();
    }

    private void Update()
    {
        if (!Live.TryBeginFrame(out var all)) return;
        float dt = Time.deltaTime;
        foreach (EnemyProjectile p in all)
            if (p != null && !p.released && p.isActiveAndEnabled)
                p.Tick(dt);
    }

    private void Tick(float dt)
    {
        Vector2 position = transform.position;
        float distance = Velocity.magnitude * dt;
        Vector2 direction = Velocity.sqrMagnitude > 0f ? Velocity.normalized : Vector2.up;

        if (TryHitPlayer(position, direction, distance, out RaycastHit2D hit, out Health target))
        {
            target.TakeDamage(Damage);
            SpawnHitEffect(hit.point);
            Release();
            return;
        }

        transform.position += (Vector3)(Velocity * dt);

        age += dt;
        lifeLeft -= dt;
        ApplyVisuals();

        if (lifeLeft <= 0f)
            Release();
    }

    private bool TryHitPlayer(Vector2 position, Vector2 direction, float distance,
                              out RaycastHit2D best, out Health target)
    {
        best = default;
        target = null;

        int count = Physics2D.CircleCast(position, radius, direction, filter, hits, distance);
        float bestDistance = float.MaxValue;

        for (int i = 0; i < count; i++)
        {
            Collider2D c = hits[i].collider;
            if (c == null) continue;

            Rigidbody2D body = c.attachedRigidbody;
            bool isPlayer = c.CompareTag(playerTag) || (body != null && body.CompareTag(playerTag));
            if (!isPlayer || hits[i].distance >= bestDistance) continue;

            GameObject go = body != null ? body.gameObject : c.gameObject;
            Health h = go.GetComponentInChildren<Health>();
            if (h == null) h = go.GetComponentInParent<Health>();
            if (h == null) continue;

            bestDistance = hits[i].distance;
            best = hits[i];
            target = h;
        }

        return target != null;
    }

    private void SpawnHitEffect(Vector2 point)
    {
        if (hitEffectPrefab == null) return;

        GameObject fx = Instantiate(hitEffectPrefab, point, Quaternion.identity);
        fx.transform.localScale *= hitEffectScale;
    }

    private void ApplyVisuals()
    {
        if (visual == null) return;

        float pulse = 1f + Mathf.Sin(age * pulseSpeed) * pulseAmount;
        float shrink = endShrinkTime > 0f ? Mathf.Clamp01(lifeLeft / endShrinkTime) : 1f;
        visual.localScale = visualBaseScale * (pulse * shrink);
        visual.localRotation = visualBaseRotation * Quaternion.Euler(0f, 0f, age * spinSpeed);
    }

    private void Release()
    {
        if (released) return;
        released = true;
        Live.Remove(this);
        releaseCallback?.Invoke(this);
    }

    private void OnDisable() => Live.Remove(this);
}
