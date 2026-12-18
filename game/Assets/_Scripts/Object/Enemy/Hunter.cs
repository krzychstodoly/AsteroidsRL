using UnityEngine;

/// <summary>
/// Łowca ("Evil Eye"): ściga gracza, krąży wokół niego w bliskim dystansie i strzela z wyprzedzeniem.
/// Jest szybszy od statku, więc nie da się przed nim uciec - trzeba go zestrzelić.
/// Statystyki skaluje HunterSpawner według DifficultyDirector.
/// </summary>
[RequireComponent(typeof(Health))]
[RequireComponent(typeof(Rigidbody2D))]
[RequireComponent(typeof(CircleCollider2D))]
[DefaultExecutionOrder(20)]
public class Hunter : MonoBehaviour
{
    // wszyscy łowcy aktualizowani razem, w kolejności pojawienia się (patrz OrderedTicker)
    private static readonly OrderedTicker<Hunter> Live = new OrderedTicker<Hunter>();

    [RuntimeInitializeOnLoadMethod(RuntimeInitializeLoadType.SubsystemRegistration)]
    private static void ResetStatics() => Live.Clear();

    private Health pendingRamTarget;

    /// <summary>Numer pojawienia się (deterministyczne rozstrzyganie remisów, patrz SpawnSequence).</summary>
    public long SpawnId { get; private set; }

    [Header("Visuals")]
    [SerializeField] private SpriteRenderer spriteRenderer;
    [Tooltip("Sprite zwykły i sprite podczas sygnalizacji strzału (rozszerzona źrenica).")]
    [SerializeField] private Sprite idleSprite;
    [SerializeField] private Sprite chargeSprite;
    [SerializeField] private Color chargeTint = new Color(1f, 0.45f, 0.45f, 1f);
    [SerializeField] private Color hitFlashColor = new Color(1f, 1f, 1f, 1f);
    [SerializeField] private float hitFlashTime = 0.08f;
    [SerializeField] private float wobbleDegrees = 12f;
    [SerializeField] private float wobbleSpeed = 3f;
    [SerializeField] private GameObject deathEffectPrefab;
    [SerializeField] private float deathEffectScale = 2f;

    [Header("Stats (bazowe, przed mnożnikami trudności)")]
    [SerializeField] private float baseHealth = 120f;
    [SerializeField] private float contactDamage = 25f;
    [Tooltip("Po zderzeniu z graczem łowca odskakuje z tą prędkością.")]
    [SerializeField] private float knockbackSpeed = 2.5f;

    [Header("Movement")]
    [Tooltip("Statek gracza ma max ~1.6 j/s - łowca musi być szybszy.")]
    [SerializeField] private float maxSpeed = 1.9f;
    [SerializeField] private float acceleration = 3.5f;
    [Tooltip("Dystans, na którym łowca krąży wokół gracza.")]
    [SerializeField] private float preferredDistance = 0.95f;
    [Tooltip("Prędkość krążenia wokół gracza (stopnie/s).")]
    [SerializeField] private float orbitDegreesPerSecond = 35f;
    [Tooltip("Odpychanie od innych łowców.")]
    [SerializeField] private float separationRadius = 0.6f;

    [Header("Shooting")]
    [SerializeField] private float fireInterval = 1.8f;
    [SerializeField] private float firstShotDelay = 1.2f;
    [SerializeField] private float chargeTime = 0.5f;
    [SerializeField] private float projectileSpeed = 2.2f;
    [SerializeField] private float projectileDamage = 10f;
    [SerializeField] private float projectileLifetime = 3.5f;
    [Range(0f, 1f)][SerializeField] private float leadFactor = 0.8f;
    [SerializeField] private float aimErrorDegrees = 5f;
    [Tooltip("Strzela tylko, gdy jest w widoku pomniejszonym o ten margines.")]
    [SerializeField] private float shootViewInset = 0.05f;

    [Header("Reward (RL)")]
    [SerializeField] private float reward = 10f;

    public Health Health => health;
    public Vector2 Velocity => velocity;
    public bool IsCharging { get; private set; }
    public float TimeToNextShot => fireTimer;
    public float Reward => reward;
    public float ContactDamage => contactDamage * damageMultiplier;

    private Health health;
    private CircleCollider2D circle;
    private HunterSpawner host;

    private Vector2 velocity;
    private float orbitSign = 1f;
    private float fireTimer;
    private float flashLeft;
    private float wobblePhase;
    private bool resolved;
    private Vector3 baseScale;

    private float speedMultiplier = 1f;
    private float fireRateMultiplier = 1f;
    private float damageMultiplier = 1f;
    private float projectileDamageMultiplier = 1f;
    private float projectileSpeedMultiplier = 1f;

    private void Awake()
    {
        health = GetComponent<Health>();
        circle = GetComponent<CircleCollider2D>();
        baseScale = transform.localScale;

        var body = GetComponent<Rigidbody2D>();
        body.bodyType = RigidbodyType2D.Kinematic;
        body.gravityScale = 0f;
        body.useFullKinematicContacts = true;
        body.sleepMode = RigidbodySleepMode2D.NeverSleep;
        circle.isTrigger = false;

        health.Damaged += OnDamaged;
        health.Died += OnDied;
    }

    private void OnDestroy()
    {
        if (health != null)
        {
            health.Damaged -= OnDamaged;
            health.Died -= OnDied;
        }
    }

    private void OnDisable()
    {
        Live.Remove(this);
        pendingRamTarget = null;
    }

    public void Init(HunterSpawner host, Vector2 position, float healthMul, float speedMul,
                     float fireRateMul, float contactDamageMul, float projDamageMul, float projSpeedMul)
    {
        this.host = host;
        speedMultiplier = speedMul;
        fireRateMultiplier = Mathf.Max(0.05f, fireRateMul);
        damageMultiplier = contactDamageMul;
        projectileDamageMultiplier = projDamageMul;
        projectileSpeedMultiplier = projSpeedMul;

        transform.position = new Vector3(position.x, position.y, transform.position.z);
        velocity = Vector2.zero;
        orbitSign = Random.value < 0.5f ? -1f : 1f;
        fireTimer = firstShotDelay + chargeTime;
        wobblePhase = Random.value * 10f;
        resolved = false;
        pendingRamTarget = null;
        SpawnId = SpawnSequence.Next();
        Live.Add(this);
        IsCharging = false;

        health.Initialize(baseHealth * Mathf.Max(0.01f, healthMul));
        ApplyVisual(false, 0f);
    }

    private void Update()
    {
        if (!Live.TryBeginFrame(out var all)) return;
        float dt = Time.deltaTime;
        foreach (Hunter h in all)
            if (h != null && h.isActiveAndEnabled && !h.resolved && h.host != null)
                h.Tick(dt);
    }

    private void Tick(float dt)
    {
        // zderzenie z graczem zgłoszone przez fizykę - rozstrzygane tu, w stałej kolejności
        if (pendingRamTarget != null)
            ResolveRam();

        Move(dt);
        Shoot(dt);

        wobblePhase += dt * wobbleSpeed;
        transform.rotation = Quaternion.Euler(0f, 0f, Mathf.Sin(wobblePhase) * wobbleDegrees);

        if (flashLeft > 0f) flashLeft -= dt;
    }

    // ---------- Ruch ----------

    private void Move(float dt)
    {
        Vector2 pos = transform.position;
        Vector2 playerPos = host.PlayerPosition;
        Vector2 fromPlayer = pos - playerPos;
        float dist = fromPlayer.magnitude;
        Vector2 dir = dist > 0.0001f ? fromPlayer / dist : Vector2.up;

        // Punkt na okręgu wokół gracza, przesuwany w kierunku krążenia (+ wyprzedzenie ruchu gracza)
        float orbitRad = orbitDegreesPerSecond * orbitSign * Mathf.Deg2Rad * 0.5f;
        Vector2 orbitDir = new Vector2(
            dir.x * Mathf.Cos(orbitRad) - dir.y * Mathf.Sin(orbitRad),
            dir.x * Mathf.Sin(orbitRad) + dir.y * Mathf.Cos(orbitRad));
        Vector2 desiredPos = playerPos + host.PlayerVelocity * 0.4f + orbitDir * preferredDistance;

        float speed = maxSpeed * speedMultiplier;
        Vector2 desiredVel = Vector2.ClampMagnitude((desiredPos - pos) * 3f, speed);
        desiredVel += host.Separation(this, separationRadius) * speed;
        desiredVel = Vector2.ClampMagnitude(desiredVel, speed);

        velocity = Vector2.MoveTowards(velocity, desiredVel, acceleration * speedMultiplier * dt);
        transform.position += (Vector3)(velocity * dt);
    }

    // ---------- Strzelanie ----------

    private void Shoot(float dt)
    {
        bool canShoot = host.CanShoot(transform.position, shootViewInset);
        if (!canShoot)
        {
            fireTimer = Mathf.Max(fireTimer, chargeTime + 0.3f);
            ApplyVisual(false, 0f);
            return;
        }

        fireTimer -= dt;
        if (fireTimer <= 0f)
        {
            Fire();
            fireTimer = fireInterval / fireRateMultiplier * Random.Range(0.85f, 1.15f);
            ApplyVisual(false, 0f);
            return;
        }

        bool charging = fireTimer <= chargeTime;
        ApplyVisual(charging, charging && chargeTime > 0f ? 1f - fireTimer / chargeTime : 0f);
    }

    private void Fire()
    {
        Vector2 origin = transform.position;
        float speed = projectileSpeed * projectileSpeedMultiplier;
        Vector2 aim = AsteroidSpawner.Intercept(host.PlayerPosition, host.PlayerVelocity * leadFactor, origin, speed) - origin;
        if (aim.sqrMagnitude < 0.0001f) aim = Vector2.down;

        float err = Random.Range(-aimErrorDegrees, aimErrorDegrees) * Mathf.Deg2Rad;
        Vector2 d = aim.normalized;
        d = new Vector2(d.x * Mathf.Cos(err) - d.y * Mathf.Sin(err), d.x * Mathf.Sin(err) + d.y * Mathf.Cos(err));

        host.Fire(this, origin, d * speed, projectileDamage * projectileDamageMultiplier, projectileLifetime);
    }

    private void ApplyVisual(bool charging, float progress)
    {
        IsCharging = charging;

        if (spriteRenderer != null)
        {
            spriteRenderer.sprite = charging && chargeSprite != null ? chargeSprite : idleSprite;
            Color c = charging ? Color.Lerp(Color.white, chargeTint, progress) : Color.white;
            if (flashLeft > 0f) c = hitFlashColor;
            spriteRenderer.color = c;
        }

        transform.localScale = baseScale * (1f + 0.15f * progress);
    }

    // ---------- Obrażenia / śmierć / kolizje ----------

    private void OnDamaged(float amount)
    {
        flashLeft = hitFlashTime;
        if (spriteRenderer != null) spriteRenderer.color = hitFlashColor;
        host?.OnHunterDamaged(this, amount);
    }

    private void OnDied(Health h)
    {
        if (resolved) return;
        resolved = true;

        if (deathEffectPrefab != null)
        {
            GameObject fx = Instantiate(deathEffectPrefab, transform.position, Quaternion.identity);
            fx.transform.localScale *= deathEffectScale;
        }

        host?.OnHunterKilled(this);
    }

    private void OnCollisionEnter2D(Collision2D collision) => TryRam(collision.collider);
    private void OnCollisionStay2D(Collision2D collision) => TryRam(collision.collider);

    private void TryRam(Collider2D other)
    {
        if (resolved || host == null) return;

        Rigidbody2D otherBody = other.attachedRigidbody;
        GameObject go = otherBody != null ? otherBody.gameObject : other.gameObject;
        if (!go.CompareTag("Player")) return;

        Health target = go.GetComponentInChildren<Health>();
        if (target == null) return;

        // tylko zapamiętujemy - obrażenia i odrzut w Tick (kolejność wywołań fizyki zależy od historii sesji)
        pendingRamTarget = target;
    }

    private void ResolveRam()
    {
        Health target = pendingRamTarget;
        pendingRamTarget = null;
        if (target == null) return;

        target.TakeDamage(ContactDamage);

        Vector2 away = (Vector2)transform.position - (Vector2)target.transform.position;
        velocity = (away.sqrMagnitude > 0.0001f ? away.normalized : Vector2.up) * knockbackSpeed;
    }
}
