using UnityEngine;

public interface IAsteroidHost
{
    void OnAsteroidShot(Asteroid asteroid);
    void OnAsteroidRammed(Asteroid asteroid);
    void OnAsteroidExpired(Asteroid asteroid);

    /// <summary>Czy asteroida może teraz strzelać (np. jest na ekranie, gracz żyje).</summary>
    bool CanAsteroidShoot(Asteroid asteroid);
    /// <summary>Aktualna pozycja gracza (cel strzałów).</summary>
    Vector2 PlayerPosition { get; }
    /// <summary>Prędkość gracza (do celowania z wyprzedzeniem).</summary>
    Vector2 PlayerVelocity { get; }
    /// <summary>Wystrzeliwuje jeden pocisk asteroidy w danym kierunku.</summary>
    void FireFromAsteroid(Asteroid asteroid, Vector2 origin, Vector2 direction);
}

/// <summary>Modyfikatory trudności nadawane asteroidzie w chwili spawnu.</summary>
public struct AsteroidModifiers
{
    public float healthMultiplier;
    public float contactDamageMultiplier;
    public float fireRateMultiplier;
    public bool isShooter;

    public static AsteroidModifiers Default => new AsteroidModifiers
    {
        healthMultiplier = 1f,
        contactDamageMultiplier = 1f,
        fireRateMultiplier = 1f,
        isShooter = false
    };
}

[RequireComponent(typeof(Health))]
[RequireComponent(typeof(Rigidbody2D))]
[RequireComponent(typeof(CircleCollider2D))]
[DefaultExecutionOrder(10)]
public class Asteroid : MonoBehaviour
{
    // wszystkie asteroidy aktualizowane razem, w kolejności pojawienia się (patrz OrderedTicker)
    private static readonly OrderedTicker<Asteroid> Live = new OrderedTicker<Asteroid>();

    [RuntimeInitializeOnLoadMethod(RuntimeInitializeLoadType.SubsystemRegistration)]
    private static void ResetStatics() => Live.Clear();

    private Health pendingRamTarget;

    /// <summary>Numer pojawienia się (deterministyczne rozstrzyganie remisów, patrz SpawnSequence).</summary>
    public long SpawnId { get; private set; }

    [SerializeField] private SpriteRenderer spriteRenderer;
    [SerializeField] private string playerTag = "Player";
    [Tooltip("Promień collidera jako ułamek promienia sprite'a (mniej = bardziej wybaczający hitbox).")]
    [Range(0.3f, 1f)][SerializeField] private float colliderFactor = 0.85f;
    [Tooltip("Po tylu sekundach asteroida znika (zabezpieczenie).")]
    [SerializeField] private float maxLifetime = 60f;

    [Header("Shooting")]
    [Tooltip("Minimalny czas od pojawienia się na ekranie do pierwszego strzału.")]
    [SerializeField] private float firstShotDelay = 0.3f;
    [Tooltip("Pulsowanie skali podczas sygnalizacji strzału.")]
    [SerializeField] private float chargePulse = 0.12f;

    public EnemyData Data { get; private set; }
    public Vector2 Velocity => velocity;
    public bool IsFar { get; private set; }
    public Health Health => health;

    /// <summary>Czy ta asteroida strzela do gracza.</summary>
    public bool IsShooter { get; private set; }
    /// <summary>Czy właśnie sygnalizuje strzał (rozbłysk przed salwą).</summary>
    public bool IsCharging { get; private set; }
    /// <summary>Sekundy do następnej salwy (gdy asteroida może strzelać).</summary>
    public float TimeToNextShot => fireTimer;
    /// <summary>Obrażenia przy zderzeniu z graczem (po mnożniku trudności).</summary>
    public float ContactDamage => Data != null ? Data.contactDamage * modifiers.contactDamageMultiplier : 0f;

    private Health health;
    private Rigidbody2D body;
    private CircleCollider2D circle;
    private IAsteroidHost host;
    private AsteroidModifiers modifiers = AsteroidModifiers.Default;

    private Vector3 baseScale = Vector3.one;
    private Vector3 targetScale = Vector3.one;

    private Vector2 velocity;
    private float spin;
    private float age;
    private bool resolved;

    private Vector2 burstVector;
    private float burstDuration;
    private float burstAge;
    private float startScaleMultiplier = 1f;
    private float graceLeft;

    private float fireTimer;
    private bool wasAbleToShoot;

    private void Awake()
    {
        health = GetComponent<Health>();
        body = GetComponent<Rigidbody2D>();
        circle = GetComponent<CircleCollider2D>();

        baseScale = transform.localScale;

        body.bodyType = RigidbodyType2D.Kinematic;
        body.gravityScale = 0f;
        body.useFullKinematicContacts = true;
        body.sleepMode = RigidbodySleepMode2D.NeverSleep;
        circle.isTrigger = false;

        health.Died += OnHealthDied;
    }

    private void OnDestroy()
    {
        if (health != null)
            health.Died -= OnHealthDied;
    }

    private void OnDisable()
    {
        Live.Remove(this);
        pendingRamTarget = null;
    }

    public void Init(IAsteroidHost host, EnemyData data, Sprite sprite, Vector2 position,
                     Vector2 velocity, float rotation, float spin, bool far,
                     Vector2 burst = default, float burstTime = 0f,
                     float startScale = 1f, float graceTime = 0f)
    {
        Init(host, data, sprite, position, velocity, rotation, spin, far, AsteroidModifiers.Default,
             burst, burstTime, startScale, graceTime);
    }

    public void Init(IAsteroidHost host, EnemyData data, Sprite sprite, Vector2 position,
                     Vector2 velocity, float rotation, float spin, bool far, AsteroidModifiers mods,
                     Vector2 burst = default, float burstTime = 0f,
                     float startScale = 1f, float graceTime = 0f)
    {
        this.host = host;
        Data = data;
        IsFar = far;
        this.velocity = velocity;
        this.spin = spin;
        age = 0f;
        resolved = false;
        pendingRamTarget = null;
        SpawnId = SpawnSequence.Next();
        Live.Add(this);

        modifiers = mods;
        IsShooter = mods.isShooter && data.canShoot;
        IsCharging = false;
        wasAbleToShoot = false;
        fireTimer = NextInterval();

        burstVector = burst;
        burstDuration = burstTime;
        burstAge = 0f;
        startScaleMultiplier = Mathf.Max(1f, startScale);
        graceLeft = graceTime;

        targetScale = baseScale * data.scale;

        transform.SetPositionAndRotation(
            new Vector3(position.x, position.y, transform.position.z),
            Quaternion.Euler(0f, 0f, rotation));
        transform.localScale = burstDuration > 0f ? targetScale * startScaleMultiplier : targetScale;

        spriteRenderer.sprite = sprite;
        spriteRenderer.color = IsShooter ? data.shooterTint : Color.white;

        Bounds b = sprite.bounds; // w jednostkach lokalnych (przed skalą)
        circle.offset = b.center;
        circle.radius = (b.extents.x + b.extents.y) * 0.5f * colliderFactor;

        health.Initialize(data.maxHealth * Mathf.Max(0.01f, mods.healthMultiplier));
    }

    private void Update()
    {
        if (!Live.TryBeginFrame(out var all)) return;
        float dt = Time.deltaTime;
        foreach (Asteroid a in all)
            if (a != null && a.isActiveAndEnabled && a.Data != null && !a.resolved)
                a.Tick(dt);
    }

    private void Tick(float dt)
    {
        // zderzenie z graczem zgłoszone przez fizykę - rozstrzygane tu, w stałej kolejności
        if (pendingRamTarget != null)
        {
            ResolveRam();
            return;
        }

        if (graceLeft > 0f)
            graceLeft -= dt;

        Vector2 move = velocity;
        bool bursting = burstDuration > 0f && burstAge < burstDuration;

        if (bursting)
        {
            burstAge += dt;
            float u = Mathf.Clamp01(burstAge / burstDuration);
            float remaining = 1f - u;

            // Wyrzut gaśnie kwadratowo (szybki start, miękkie wyhamowanie)
            move += burstVector * (remaining * remaining);

            // Rozmiar rodzica -> własny rozmiar (ease-out)
            float eased = 1f - remaining * remaining;
            transform.localScale = targetScale * Mathf.Lerp(startScaleMultiplier, 1f, eased);
        }

        transform.position += (Vector3)(move * dt);
        transform.Rotate(0f, 0f, spin * dt);

        if (IsShooter && !bursting)
            UpdateShooting(dt);

        age += dt;
        if (age >= maxLifetime)
        {
            resolved = true;
            host?.OnAsteroidExpired(this);
        }
    }

    // ---------- Strzelanie ----------

    private void UpdateShooting(float dt)
    {
        bool canShoot = host != null && host.CanAsteroidShoot(this);

        if (!canShoot)
        {
            wasAbleToShoot = false;
            SetCharging(false, 0f);
            return;
        }

        // Fair play: po wejściu na ekran zawsze jest chwila na reakcję
        if (!wasAbleToShoot)
        {
            wasAbleToShoot = true;
            fireTimer = Mathf.Max(fireTimer, firstShotDelay + Data.chargeTime);
        }

        fireTimer -= dt;

        if (fireTimer <= 0f)
        {
            FireVolley();
            fireTimer = NextInterval();
            SetCharging(false, 0f);
            return;
        }

        bool charging = fireTimer <= Data.chargeTime;
        float k = charging && Data.chargeTime > 0f ? 1f - fireTimer / Data.chargeTime : 0f;
        SetCharging(charging, k);
    }

    private void SetCharging(bool charging, float progress)
    {
        IsCharging = charging;

        if (!charging)
        {
            spriteRenderer.color = IsShooter ? Data.shooterTint : Color.white;
            if (burstDuration <= 0f || burstAge >= burstDuration)
                transform.localScale = targetScale;
            return;
        }

        float blink = (Mathf.Sin(progress * Mathf.PI * 6f) + 1f) * 0.5f;
        spriteRenderer.color = Color.Lerp(Data.shooterTint, Data.chargeTint, Mathf.Max(progress, blink));
        transform.localScale = targetScale * (1f + chargePulse * progress);
    }

    private void FireVolley()
    {
        Vector2 origin = transform.position;
        float speed = Data.projectileSpeed;
        Vector2 aimPoint = AsteroidSpawner.Intercept(
            host.PlayerPosition, host.PlayerVelocity * Data.leadFactor, origin, speed);
        Vector2 toPlayer = aimPoint - origin;
        Vector2 baseDir = toPlayer.sqrMagnitude > 0.0001f ? toPlayer.normalized : Vector2.down;
        baseDir = Rotate(baseDir, Random.Range(-Data.aimErrorDegrees, Data.aimErrorDegrees));

        int count = Mathf.Max(1, Data.shotsPerVolley);
        for (int i = 0; i < count; i++)
        {
            float t = count == 1 ? 0.5f : i / (float)(count - 1);
            float angle = Mathf.Lerp(-Data.volleySpreadDegrees * 0.5f, Data.volleySpreadDegrees * 0.5f, t);
            host.FireFromAsteroid(this, origin, Rotate(baseDir, angle));
        }
    }

    private float NextInterval()
    {
        if (Data == null) return 1f;

        float interval = Random.Range(Data.fireIntervalMin, Data.fireIntervalMax);
        return interval / Mathf.Max(0.05f, modifiers.fireRateMultiplier);
    }

    private static Vector2 Rotate(Vector2 v, float degrees)
    {
        float rad = degrees * Mathf.Deg2Rad;
        float cos = Mathf.Cos(rad);
        float sin = Mathf.Sin(rad);
        return new Vector2(v.x * cos - v.y * sin, v.x * sin + v.y * cos);
    }

    // ---------- Śmierć / zderzenia ----------

    private void OnHealthDied(Health h)
    {
        if (Data == null || resolved) return;

        resolved = true;
        host?.OnAsteroidShot(this);
    }

    private void OnCollisionEnter2D(Collision2D collision)
    {
        TryRam(collision.collider);
    }
    private void OnCollisionStay2D(Collision2D collision)
    {
        TryRam(collision.collider);
    }

    private void TryRam(Collider2D other)
    {
        if (Data == null || resolved || graceLeft > 0f) return;

        Rigidbody2D otherBody = other.attachedRigidbody;
        bool isPlayer = other.CompareTag(playerTag)
                        || (otherBody != null && otherBody.CompareTag(playerTag));
        if (!isPlayer) return;

        GameObject target = otherBody != null ? otherBody.gameObject : other.gameObject;
        Health targetHealth = target.GetComponentInChildren<Health>();
        if (targetHealth == null)
            targetHealth = target.GetComponentInParent<Health>();
        if (targetHealth == null) return;

        // Kolejność wywołań fizyki zależy od historii sesji, więc tylko zapamiętujemy zderzenie,
        // a obrażenia zadajemy w Tick (ta sama klatka, kolejność pojawienia się asteroid).
        pendingRamTarget = targetHealth;
    }

    private void ResolveRam()
    {
        Health targetHealth = pendingRamTarget;
        pendingRamTarget = null;
        if (targetHealth != null)
            targetHealth.TakeDamage(ContactDamage);

        resolved = true;
        host?.OnAsteroidRammed(this);
    }
}
