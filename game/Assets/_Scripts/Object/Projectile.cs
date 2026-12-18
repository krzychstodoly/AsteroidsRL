using System;
using UnityEngine;

// stała kolejność między typami encji: asteroidy -> łowcy -> pociski wrogów -> pociski gracza
[DefaultExecutionOrder(40)]
public class Projectile : MonoBehaviour
{
    [Header("Collision")]
    [SerializeField] private float radius = 0.1f;
    [Tooltip("Z czym pocisk koliduje. Dobrze też odznaczyć warstwę strzelającego (np. Player).")]
    [SerializeField] private LayerMask hitMask = ~0;

    [Header("Visual")]
    [Tooltip("Dziecko z rdzeniem, glow i trailem. Skalowane w animacjach.")]
    [SerializeField] private Transform visual;
    [Tooltip("Opcjonalnie: glow (dziecko visual), które migocze.")]
    [SerializeField] private Transform glow;

    [Header("Spawn Punch")]
    [Tooltip("Startowa skala pocisku (1 = bez efektu). Szybko wraca do 1.")]
    [SerializeField] private float spawnPunchScale = 1.6f;
    [SerializeField] private float spawnPunchDuration = 0.08f;

    [Header("Glow Flicker")]
    [SerializeField] private float flickerAmount = 0.15f;
    [SerializeField] private float flickerSpeed = 30f;

    [Header("End of Life")]
    [Tooltip("Pod koniec życia pocisk kurczy się do zera w tym czasie.")]
    [SerializeField] private float endShrinkTime = 0.15f;

    [Header("Effects")]
    [Tooltip("Efekt trafienia (particle z Stop Action = Destroy).")]
    [SerializeField] private GameObject hitEffectPrefab;

    private GameObject hitEffectOverride;
    private float hitEffectScale = 1f;

    private float speed;
    private float damage;
    private float lifeLeft;
    private float age;
    private float noiseSeed;
    private Transform owner;
    private Action<Projectile> releaseCallback;
    private bool released;

    private ContactFilter2D filter;
    private readonly RaycastHit2D[] hits = new RaycastHit2D[8];

    private TrailRenderer trail;
    private Vector3 visualBaseScale = Vector3.one;
    private Vector3 glowBaseScale = Vector3.one;

    private void Awake()
    {
        trail = GetComponentInChildren<TrailRenderer>();

        if (visual != null) visualBaseScale = visual.localScale;
        if (glow != null) glowBaseScale = glow.localScale;

        filter = new ContactFilter2D();
        filter.SetLayerMask(hitMask);
        filter.useTriggers = false;
    }

    public void SetHitEffect(GameObject prefab, float scale)
    {
        hitEffectOverride = prefab;
        hitEffectScale = scale;
    }
    public void Launch(float speed, float damage, float lifetime, Transform owner, Action<Projectile> releaseCallback)
    {
        this.speed = speed;
        this.damage = damage;
        this.lifeLeft = lifetime;
        this.owner = owner;
        this.releaseCallback = releaseCallback;

        released = false;
        Live.Add(this);
        age = 0f;
        noiseSeed = UnityEngine.Random.value * 100f;

        ApplyVisuals();

        if (trail != null)
            trail.Clear();
    }

    // Wszystkie pociski aktualizowane razem, w kolejności wystrzału (patrz OrderedTicker).
    private void Update()
    {
        if (!Live.TryBeginFrame(out var all)) return;
        float dt = Time.deltaTime;
        foreach (Projectile p in all)
            if (p != null && !p.released && p.isActiveAndEnabled)
                p.Tick(dt);
    }

    private void Tick(float dt)
    {
        float step = speed * dt;
        Vector2 direction = transform.up;
        Vector2 position = transform.position;

        if (TryFindHit(position, direction, step, out RaycastHit2D hit))
        {
            transform.position = hit.point;

            IDamageable damageable = hit.collider.GetComponentInParent<IDamageable>();
            if (damageable != null)
                damageable.TakeDamage(damage);

            GameObject effect = hitEffectOverride != null ? hitEffectOverride : hitEffectPrefab;
            if (effect != null)
            {
                GameObject fx = Instantiate(
                    effect,
                    hit.point,
                    Quaternion.FromToRotation(Vector3.up, hit.normal));
                fx.transform.localScale *= hitEffectScale;
            }

            Release();
            return;
        }

        transform.position += (Vector3)(direction * step);

        age += dt;
        lifeLeft -= dt;
        ApplyVisuals();

        if (lifeLeft <= 0f)
            Release();
    }
    private bool TryFindHit(Vector2 position, Vector2 direction, float distance, out RaycastHit2D best)
    {
        best = default;

        int count = Physics2D.CircleCast(position, radius, direction, filter, hits, distance);

        float bestDistance = float.MaxValue;
        long bestId = long.MaxValue;
        bool found = false;

        for (int i = 0; i < count; i++)
        {
            Collider2D c = hits[i].collider;
            if (c == null) continue;

            if (owner != null && c.transform.IsChildOf(owner))
                continue;

            // Remis odległości (np. dwa odłamki w tym samym punkcie) rozstrzyga numer pojawienia się,
            // nie kolejność wyników fizyki - ta zależy od historii sesji (determinizm replayów).
            float d = hits[i].distance;
            bool closer = d < bestDistance - 1e-5f;
            bool tie = !closer && d <= bestDistance + 1e-5f;
            long id = closer || tie ? SpawnSequence.Of(c) : 0;
            if (closer || (tie && id < bestId))
            {
                bestDistance = d;
                bestId = id;
                best = hits[i];
                found = true;
            }
        }

        return found;
    }

    private void ApplyVisuals()
    {
        if (visual != null)
        {
            float punch = spawnPunchDuration > 0f
                ? Mathf.Lerp(spawnPunchScale, 1f, Mathf.Clamp01(age / spawnPunchDuration))
                : 1f;

            float shrink = endShrinkTime > 0f
                ? Mathf.Clamp01(lifeLeft / endShrinkTime)
                : 1f;

            visual.localScale = visualBaseScale * (punch * shrink);
        }

        if (glow != null)
        {
            float noise = Mathf.PerlinNoise(noiseSeed, Time.time * flickerSpeed);
            float flicker = 1f + (noise - 0.5f) * 2f * flickerAmount;
            glow.localScale = glowBaseScale * flicker;
        }
    }

    private void Release()
    {
        if (released) return;
        released = true;
        Live.Remove(this);
        releaseCallback?.Invoke(this);
    }

    // ---------- Rejestr lecących pocisków (reset epizodu) ----------

    private static readonly OrderedTicker<Projectile> Live = new OrderedTicker<Projectile>();

    [RuntimeInitializeOnLoadMethod(RuntimeInitializeLoadType.SubsystemRegistration)]
    private static void ResetStatics() => Live.Clear();

    /// <summary>Lecące pociski gracza (do zapisu stanu / replayu), w kolejności wystrzału.</summary>
    public static System.Collections.Generic.IReadOnlyList<Projectile> Active => Live.Items;

    public Vector2 Velocity => (Vector2)transform.up * speed;

    /// <summary>Usuwa wszystkie lecące pociski gracza (np. przy resecie epizodu).</summary>
    public static void ReleaseAll()
    {
        var copy = new System.Collections.Generic.List<Projectile>(Live.Items);
        foreach (Projectile p in copy)
            if (p != null) p.Release();
        Live.Clear();
    }

    private void OnDisable()
    {
        Live.Remove(this);
    }
}