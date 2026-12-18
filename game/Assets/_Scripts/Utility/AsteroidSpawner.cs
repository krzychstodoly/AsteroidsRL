using System;
using System.Collections.Generic;
using UnityEngine;
using UnityEngine.Pool;

/// <summary>
/// Spawner asteroid dla poziomu 1.
///  - Strefa bliska: tuż za krawędzią widoku kamery.
///  - Strefa daleka: pierścień wokół gracza, poza widokiem ("nieznane").
///  - Ahead bias: gdy gracz leci, część asteroid pojawia się przed nim (w stronę lotu).
///  - Część asteroid jest wymierzona w miejsce, w którym gracz był w chwili spawnu
///    (tor prosty, bez dalszego namierzania); reszta przelatuje przez okolicę gracza.
///  - Limit aktywnych liczy tylko asteroidy w pierścieniu wokół gracza (nie te zostawione w tyle).
///  - Trudność rośnie przez krzywe czasu, pula obiektów, seed i eventy pod RL.
/// </summary>
public class AsteroidSpawner : MonoBehaviour, IAsteroidHost
{
    [Serializable]
    public class AsteroidType
    {
        [Tooltip("Dane asteroidy (np. AsteroidLarge). Rozmiar, HP, dzielenie, sprite'y.")]
        public EnemyData data;
        [Tooltip("Waga losowania przy spawnie z zewnątrz (zwykle same duże/średnie).")]
        [Min(0f)] public float weight = 1f;
    }

    [Header("References")]
    [Tooltip("Prefab z Asteroid, Health, Rigidbody2D, CircleCollider2D i SpriteRenderer.")]
    [SerializeField] private Asteroid asteroidPrefab;
    [Tooltip("Puste = Camera.main.")]
    [SerializeField] private Camera targetCamera;
    [Tooltip("Puste = szuka PlayerController na scenie.")]
    [SerializeField] private Transform player;

    [Tooltip("Puste = szuka DifficultyDirector na scenie. Bez niego asteroidy mają bazowe statystyki.")]
    [SerializeField] private DifficultyDirector difficulty;

    [Header("Types (spawn z zewnątrz)")]
    [SerializeField] private AsteroidType[] types;

    [Header("Enemy projectiles (pociski asteroid)")]
    [SerializeField] private EnemyProjectile enemyProjectilePrefab;
    [Tooltip("Asteroida strzela tylko, gdy jest w widoku kamery pomniejszonym o ten margines (jednostki świata).")]
    [SerializeField] private float shootViewInset = 0.1f;
    [Tooltip("Strzelcy lecą wolniej (x ten mnożnik) i przelatują obok gracza zamiast w niego, żeby zdążyć strzelić.")]
    [Range(0.1f, 1f)][SerializeField] private float shooterSpeedFactor = 0.5f;
    [Tooltip("Strzelcy przelatują w tej odległości (min-max) od gracza.")]
    [SerializeField] private float shooterPassMin = 0.8f;
    [SerializeField] private float shooterPassMax = 1.6f;

    [Header("Difficulty over time (X = sekundy od startu epizodu)")]
    [SerializeField] private float initialDelay = 1.5f;
    [Tooltip("Odstęp między spawnami (sekundy).")]
    [SerializeField] private AnimationCurve spawnInterval = AnimationCurve.Linear(0f, 1.2f, 120f, 0.4f);
    [Tooltip("Maks. liczba asteroid W PIERŚCIENIU wokół gracza (dalsze nie liczą się do limitu).")]
    [SerializeField] private AnimationCurve maxActive = AnimationCurve.Linear(0f, 8f, 120f, 24f);

    [Header("Near spawn (tuż za krawędzią widoku)")]
    [SerializeField] private float nearMarginMin = 1.5f;
    [SerializeField] private float nearMarginMax = 3f;
    [Tooltip("Wagi stron: z której krawędzi widoku pojawiają się asteroidy (gdy gracz stoi).")]
    [SerializeField] private float topWeight = 3f;
    [SerializeField] private float sideWeight = 2f;    // każda z dwóch (lewa i prawa)
    [SerializeField] private float bottomWeight = 1f;

    [Header("Far spawn (nieznane, poza widokiem)")]
    [Range(0f, 1f)][SerializeField] private float farChance = 0.3f;
    [Tooltip("Minimalny dystans od gracza. Automatycznie nie mniejszy niż poza widokiem.")]
    [SerializeField] private float farMinDistance = 22f;
    [SerializeField] private float farMaxDistance = 40f;
    [Tooltip("Maksymalny udział dalekich asteroid w limicie aktywnych.")]
    [Range(0f, 1f)][SerializeField] private float maxFarFraction = 0.4f;
    [Tooltip("Ile asteroid rozrzucić w dalekiej strefie na starcie / resecie.")]
    [SerializeField] private int prewarmCount = 8;

    [Header("Spawn sectors (gracz w locie)")]
    [Tooltip("Gdy gracz leci, spawn wybiera sektor względem kierunku lotu: przód / flanki / tył. " +
             "Flanki przecinają tor lotu z boku - lot w jedną stronę ze strzałem przed siebie nie wystarcza.")]
    [Range(0f, 1f)][SerializeField] private float aheadShare = 0.3f;
    [Range(0f, 1f)][SerializeField] private float flankShare = 0.5f;
    [Tooltip("Sektor 'przód' i 'tył' to stożek +/- tyle stopni.")]
    [SerializeField] private float aheadSpreadDegrees = 40f;
    [Tooltip("Flanki: od tylu do tylu stopni od kierunku lotu (po obu stronach).")]
    [SerializeField] private float flankMinDegrees = 55f;
    [SerializeField] private float flankMaxDegrees = 125f;
    [Tooltip("Poniżej tej prędkości gracza sektory nie działają (stoi w miejscu).")]
    [SerializeField] private float minSpeedForBias = 0.3f;

    [Header("Aiming")]
    [Tooltip("Szansa, że asteroida leci prosto w gracza (z wyprzedzeniem - w punkt przechwycenia).")]
    [Range(0f, 1f)][SerializeField] private float aimedChance = 0.3f;
    [Tooltip("Jak mocno asteroidy wyprzedzają ruch gracza (0 = celują w obecną pozycję, 1 = pełne przechwycenie).")]
    [Range(0f, 1f)][SerializeField] private float leadAmount = 1f;
    [Tooltip("Szansa, że asteroida w ogóle wyprzedza ruch gracza. Pozostałe celują w obecną pozycję - " +
             "to trafia gracza krążącego w kółko, a wyprzedzające trafiają lecącego prosto.")]
    [Range(0f, 1f)][SerializeField] private float leadChance = 0.7f;
    [Tooltip("Asteroidy bez wyprzedzenia celują w uśrednioną pozycję gracza z ostatnich ~tylu sekund " +
             "(środek okręgu, gdy gracz krąży; zwykła pozycja, gdy stoi).")]
    [SerializeField] private float averagePositionTime = 1.5f;
    [SerializeField] private float aimedSpreadDegrees = 2f;
    [Tooltip("Pozostałe lecą w losowy punkt w tym promieniu wokół gracza.")]
    [SerializeField] private float passThroughRadius = 8f;
    [SerializeField] private float spreadDegrees = 12f;

    [Header("Despawn")]
    [Tooltip("Asteroidy dalsze od gracza niż to wracają do puli. Musi być większe niż Far Max Distance.")]
    [SerializeField] private float despawnDistance = 48f;

    [Header("Randomness")]
    [SerializeField] private bool useFixedSeed = false;
    [SerializeField] private int seed = 1234;

    public IReadOnlyList<Asteroid> ActiveAsteroids => active;
    public IReadOnlyList<EnemyProjectile> ActiveEnemyProjectiles => activeProjectiles;
    private readonly List<Asteroid> active = new List<Asteroid>();
    private readonly HashSet<Asteroid> farSet = new HashSet<Asteroid>();
    private readonly List<EnemyProjectile> activeProjectiles = new List<EnemyProjectile>();
    private ObjectPool<Asteroid> pool;
    private ObjectPool<EnemyProjectile> projectilePool;
    private Health playerHealth;
    private System.Random rng;
    private float timer;
    private float elapsed;

    private Vector2 lastPlayerPos;
    private Vector2 playerVelocity;
    private Vector2 playerAveragePos;

    public int ActiveCount => active.Count;

    /// <summary>Asteroida zestrzelona (po zniszczeniu jej dane są jeszcze dostępne, np. Data.reward).</summary>
    public event Action<Asteroid> AsteroidKilled;
    /// <summary>Asteroida zderzyła się z graczem.</summary>
    public event Action<Asteroid> AsteroidRammed;
    /// <summary>Asteroida wystrzeliła pocisk.</summary>
    public event Action<Asteroid, EnemyProjectile> AsteroidFired;

    private void Awake()
    {
        if (asteroidPrefab == null)
        {
            Debug.LogError("AsteroidSpawner: brak Asteroid Prefab.", this);
            enabled = false;
            return;
        }

        if (targetCamera == null)
            targetCamera = Camera.main;

        if (player == null)
        {
            var pc = FindFirstObjectByType<PlayerController>();
            if (pc != null) player = pc.transform;
        }
        if (player != null)
            playerHealth = player.GetComponentInChildren<Health>();

        if (difficulty == null)
            difficulty = FindFirstObjectByType<DifficultyDirector>();

        if (enemyProjectilePrefab != null)
        {
            projectilePool = new ObjectPool<EnemyProjectile>(
                createFunc: () => PoolParking.Create(enemyProjectilePrefab, transform),
                actionOnGet: PoolParking.OnGet,
                actionOnRelease: PoolParking.OnRelease,
                actionOnDestroy: p => { if (p != null) Destroy(p.gameObject); },
                collectionCheck: false,
                defaultCapacity: 32,
                maxSize: 300);
        }

        pool = new ObjectPool<Asteroid>(
            createFunc: () => PoolParking.Create(asteroidPrefab, transform),
            actionOnGet: PoolParking.OnGet,
            actionOnRelease: PoolParking.OnRelease,
            actionOnDestroy: a => { if (a != null) Destroy(a.gameObject); },
            collectionCheck: false,
            defaultCapacity: 32,
            maxSize: 300);

        InitRandom();
        timer = initialDelay;
    }

    private void Start()
    {
        if (player != null)
            lastPlayerPos = playerAveragePos = player.position;

        Prewarm();
    }

    private void Update()
    {
        if (player == null || targetCamera == null) return;

        float dt = Time.deltaTime;
        if (dt <= 0f) return;

        elapsed += dt;

        TrackPlayerVelocity(dt);
        Cleanup();

        int maxNow = Mathf.Max(1, Mathf.RoundToInt(maxActive.Evaluate(elapsed)));
        CountInRing(out int inRing, out int farInRing);
        if (inRing >= maxNow) return;

        timer -= dt;
        if (timer > 0f) return;

        int maxFar = Mathf.Max(1, Mathf.RoundToInt(maxNow * maxFarFraction));
        bool far = farInRing < maxFar && rng.NextDouble() < farChance;

        SpawnOne(far);
        timer = Mathf.Max(0.05f, spawnInterval.Evaluate(elapsed));
    }

    // ---------- Public API (np. dla menedżera epizodów RL) ----------

    /// <summary>Usuwa wszystkie asteroidy.</summary>
    public void ClearAll()
    {
        for (int i = active.Count - 1; i >= 0; i--)
            Release(active[i]);

        for (int i = activeProjectiles.Count - 1; i >= 0; i--)
            ReleaseProjectile(activeProjectiles[i]);
    }

    /// <summary>Reset epizodu: czyści asteroidy, losowanie, czas trudności i rozrzuca nowe w dalekiej strefie.</summary>
    public void ResetSpawner()
    {
        ClearAll();
        InitRandom();
        elapsed = 0f;
        timer = initialDelay;

        playerVelocity = Vector2.zero;
        if (player != null)
            lastPlayerPos = playerAveragePos = player.position;

        Prewarm();
    }

    // ---------- IAsteroidHost ----------

    public void OnAsteroidShot(Asteroid asteroid)
    {
        AsteroidKilled?.Invoke(asteroid);
        SpawnDeathEffect(asteroid);
        Split(asteroid);
        Release(asteroid);
    }

    public void OnAsteroidRammed(Asteroid asteroid)
    {
        AsteroidRammed?.Invoke(asteroid);
        SpawnDeathEffect(asteroid);
        Release(asteroid);
    }

    public void OnAsteroidExpired(Asteroid asteroid)
    {
        Release(asteroid);
    }

    public Vector2 PlayerPosition => player != null ? (Vector2)player.position : Vector2.zero;
    public Vector2 PlayerVelocity => playerVelocity;

    /// <summary>
    /// Punkt przechwycenia: gdzie będzie gracz, gdy dotrze do niego obiekt lecący z 'from' z prędkością 'speed'.
    /// </summary>
    public static Vector2 Intercept(Vector2 targetPos, Vector2 targetVel, Vector2 from, float speed, float maxTime = 6f)
    {
        Vector2 d = targetPos - from;
        float a = Vector2.Dot(targetVel, targetVel) - speed * speed;
        float b = 2f * Vector2.Dot(d, targetVel);
        float c = Vector2.Dot(d, d);
        float t = -1f;

        if (Mathf.Abs(a) < 0.0001f)
        {
            if (Mathf.Abs(b) > 0.0001f) t = -c / b;
        }
        else
        {
            float disc = b * b - 4f * a * c;
            if (disc >= 0f)
            {
                float sq = Mathf.Sqrt(disc);
                float t1 = (-b - sq) / (2f * a);
                float t2 = (-b + sq) / (2f * a);
                t = Mathf.Min(t1, t2);
                if (t < 0f) t = Mathf.Max(t1, t2);
            }
        }

        if (t < 0f) t = speed > 0.0001f ? d.magnitude / speed : 0f; // nie da się dogonić - celuj "po drodze"
        return targetPos + targetVel * Mathf.Min(t, maxTime);
    }

    public bool CanAsteroidShoot(Asteroid asteroid)
    {
        if (projectilePool == null || player == null || targetCamera == null) return false;
        if (playerHealth != null && playerHealth.IsDead) return false;

        Vector2 c = targetCamera.transform.position;
        Vector2 h = ViewHalfSize() - Vector2.one * shootViewInset;
        Vector2 d = (Vector2)asteroid.transform.position - c;
        return Mathf.Abs(d.x) <= h.x && Mathf.Abs(d.y) <= h.y;
    }

    public void FireFromAsteroid(Asteroid asteroid, Vector2 origin, Vector2 direction)
    {
        if (projectilePool == null) return;

        EnemyData data = asteroid.Data;
        float speed = data.projectileSpeed * (difficulty != null ? difficulty.ProjectileSpeedMultiplier : 1f);
        float damage = data.projectileDamage * (difficulty != null ? difficulty.ProjectileDamageMultiplier : 1f);

        EnemyProjectile p = FireEnemyProjectile(origin, direction.normalized * speed, damage, data.projectileLifetime);
        if (p != null)
            AsteroidFired?.Invoke(asteroid, p);
    }

    /// <summary>
    /// Wystrzeliwuje wrogi pocisk ze wspólnej puli (asteroidy, łowcy).
    /// Wszystkie wrogie pociski są w ActiveEnemyProjectiles (obserwacje RL).
    /// Mnożniki trudności musi nałożyć wywołujący.
    /// </summary>
    public EnemyProjectile FireEnemyProjectile(Vector2 origin, Vector2 velocity, float damage, float lifetime)
    {
        if (projectilePool == null) return null;

        EnemyProjectile p = projectilePool.Get();
        p.transform.position = new Vector3(origin.x, origin.y, enemyProjectilePrefab.transform.position.z);
        p.Launch(velocity, damage, lifetime, ReleaseProjectile);
        activeProjectiles.Add(p);
        return p;
    }

    /// <summary>Czy punkt jest w widoku kamery (pomniejszonym o inset). Uczciwość: wrogowie strzelają tylko z ekranu.</summary>
    public bool IsOnScreen(Vector2 point, float inset)
    {
        if (targetCamera == null) return false;

        Vector2 c = targetCamera.transform.position;
        Vector2 h = ViewHalfSize() - Vector2.one * inset;
        Vector2 d = point - c;
        return Mathf.Abs(d.x) <= h.x && Mathf.Abs(d.y) <= h.y;
    }

    private void ReleaseProjectile(EnemyProjectile p)
    {
        if (p == null || !activeProjectiles.Remove(p)) return;
        projectilePool.Release(p);
    }

    // ---------- Spawning ----------

    private void Prewarm()
    {
        if (player == null || targetCamera == null) return;

        for (int i = 0; i < prewarmCount; i++)
            SpawnOne(true);
    }

    private void SpawnOne(bool far)
    {
        EnemyData data = PickType();
        if (data == null) return;

        Vector2 position = far ? FarPosition() : NearPosition();
        AsteroidModifiers mods = RollModifiers(data);
        float speed = NextFloat(data.speedMin, data.speedMax) * SpeedMultiplier();
        Vector2 direction;

        if (mods.isShooter)
        {
            direction = ShooterDirection(position);
            speed *= shooterSpeedFactor;
        }
        else
        {
            direction = ComputeDirection(position, speed);
        }

        SpawnAsteroid(data, position, direction * speed, far, mods);
    }

    /// <summary>Kierunek mijający gracza w odległości shooterPassMin..Max (po losowej stronie).</summary>
    private Vector2 ShooterDirection(Vector2 spawnPosition)
    {
        Vector2 playerPos = player.position + (Vector3)(playerVelocity * 1.5f);
        Vector2 toPlayer = playerPos - spawnPosition;
        Vector2 dir = toPlayer.sqrMagnitude > 0.0001f ? toPlayer.normalized : Vector2.down;
        Vector2 side = new Vector2(-dir.y, dir.x) * (rng.NextDouble() < 0.5 ? -1f : 1f);
        Vector2 target = playerPos + side * NextFloat(shooterPassMin, shooterPassMax);

        Vector2 d = target - spawnPosition;
        return d.sqrMagnitude > 0.0001f ? d.normalized : dir;
    }

    private float SpeedMultiplier() => difficulty != null ? difficulty.AsteroidSpeedMultiplier : 1f;

    private AsteroidModifiers RollModifiers(EnemyData data)
    {
        AsteroidModifiers mods = AsteroidModifiers.Default;
        if (difficulty == null) return mods;

        mods.healthMultiplier = difficulty.AsteroidHealthMultiplier;
        mods.contactDamageMultiplier = difficulty.ContactDamageMultiplier;
        mods.fireRateMultiplier = difficulty.FireRateMultiplier;
        mods.isShooter = data.canShoot && rng.NextDouble() < difficulty.ShooterChance;
        return mods;
    }

    private Asteroid SpawnAsteroid(EnemyData data, Vector2 position, Vector2 velocity, bool far,
                                   Vector2 burst = default, float burstTime = 0f,
                                   float startScale = 1f, float graceTime = 0f)
    {
        return SpawnAsteroid(data, position, velocity, far, RollModifiers(data),
                             burst, burstTime, startScale, graceTime);
    }

    private Asteroid SpawnAsteroid(EnemyData data, Vector2 position, Vector2 velocity, bool far,
                                   AsteroidModifiers mods,
                                   Vector2 burst = default, float burstTime = 0f,
                                   float startScale = 1f, float graceTime = 0f)
    {
        if (data.sprites == null || data.sprites.Length == 0)
        {
            Debug.LogError($"EnemyData '{data.name}': brak sprite'ów.", data);
            return null;
        }

        Sprite sprite = data.sprites[rng.Next(data.sprites.Length)];

        Asteroid a = pool.Get();
        a.Init(this, data, sprite, position, velocity,
               NextFloat(0f, 360f), NextFloat(data.spinMin, data.spinMax), far, mods,
               burst, burstTime, startScale, graceTime);

        active.Add(a);
        if (far) farSet.Add(a);
        return a;
    }

    private void Split(Asteroid parent)
    {
        EnemyData parentData = parent.Data;
        EnemyData childData = parentData.splitInto;
        if (childData == null || parentData.splitCount <= 0) return;

        Vector2 velocity = parent.Velocity;
        Vector2 baseDirection = velocity.sqrMagnitude > 0.0001f ? velocity.normalized : Vector2.down;
        float speed = Mathf.Max(0.1f, velocity.magnitude) * parentData.splitSpeedMultiplier;
        int count = parentData.splitCount;

        for (int i = 0; i < count; i++)
        {
            float t = count == 1 ? 0.5f : i / (float)(count - 1);
            float angle = Mathf.Lerp(-parentData.splitSpreadDegrees, parentData.splitSpreadDegrees, t)
                          + NextFloat(-5f, 5f);

            Vector2 dir = Rotate(baseDirection, angle);

            // Siła rozerwania: kawałki startują w środku rodzica i są wyrzucane na boki
            // (prostopadle do jego toru), po czym zwalniają do normalnej prędkości
            float burstAngle = Mathf.Lerp(-90f, 90f, t) + NextFloat(-15f, 15f);
            Vector2 burst = Rotate(baseDirection, burstAngle) * parentData.splitBurstSpeed;

            // Zaczynają w rozmiarze rodzica i kurczą się do własnego
            float startScale = Mathf.Max(1f, parentData.scale / childData.scale);

            SpawnAsteroid(childData, parent.transform.position, dir * speed, parent.IsFar,
                          burst, parentData.splitBurstDuration, startScale, parentData.splitBurstDuration);
        }
    }

    private void SpawnDeathEffect(Asteroid asteroid)
    {
        GameObject prefab = asteroid.Data.deathEffectPrefab;
        if (prefab == null) return;

        GameObject fx = Instantiate(prefab, asteroid.transform.position, Quaternion.identity);
        fx.transform.localScale *= asteroid.Data.scale;
    }

    private void Release(Asteroid asteroid)
    {
        if (!active.Remove(asteroid)) return;

        farSet.Remove(asteroid);
        pool.Release(asteroid);
    }

    private void Cleanup()
    {
        float sqrDespawn = despawnDistance * despawnDistance;
        Vector2 playerPos = player.position;

        for (int i = active.Count - 1; i >= 0; i--)
        {
            Asteroid a = active[i];
            Vector2 delta = (Vector2)a.transform.position - playerPos;
            if (delta.sqrMagnitude > sqrDespawn)
                Release(a);
        }

        for (int i = activeProjectiles.Count - 1; i >= 0; i--)
        {
            EnemyProjectile p = activeProjectiles[i];
            Vector2 delta = (Vector2)p.transform.position - playerPos;
            if (delta.sqrMagnitude > sqrDespawn)
                ReleaseProjectile(p);
        }
    }
    private void CountInRing(out int total, out int farCount)
    {
        float ringRadius = FarRingMax();
        float sqrRing = ringRadius * ringRadius;
        Vector2 playerPos = player.position;

        total = 0;
        farCount = 0;

        foreach (Asteroid a in active)
        {
            Vector2 delta = (Vector2)a.transform.position - playerPos;
            if (delta.sqrMagnitude > sqrRing) continue;

            total++;
            if (farSet.Contains(a)) farCount++;
        }
    }

    private void TrackPlayerVelocity(float dt)
    {
        Vector2 pos = player.position;
        Vector2 raw = (pos - lastPlayerPos) / dt;
        lastPlayerPos = pos;

        playerVelocity = Vector2.Lerp(playerVelocity, raw, 1f - Mathf.Exp(-6f * dt));
        playerAveragePos = Vector2.Lerp(playerAveragePos, pos,
                                        1f - Mathf.Exp(-dt / Mathf.Max(0.05f, averagePositionTime)));
    }

    /// <summary>
    /// Gdy gracz leci: losuje kąt spawnu (radiany) w sektorze przód / flanka / tył względem kierunku lotu.
    /// </summary>
    private bool TryGetSectorAngle(out float angle)
    {
        angle = 0f;
        if (playerVelocity.sqrMagnitude < minSpeedForBias * minSpeedForBias) return false;

        float heading = Mathf.Atan2(playerVelocity.y, playerVelocity.x) * Mathf.Rad2Deg;
        double r = rng.NextDouble();
        float offset;

        if (r < aheadShare)
            offset = NextFloat(-aheadSpreadDegrees, aheadSpreadDegrees);
        else if (r < aheadShare + flankShare)
            offset = NextFloat(flankMinDegrees, flankMaxDegrees) * (rng.NextDouble() < 0.5 ? -1f : 1f);
        else
            offset = 180f + NextFloat(-aheadSpreadDegrees, aheadSpreadDegrees);

        angle = (heading + offset) * Mathf.Deg2Rad;
        return true;
    }

    /// <summary>Punkt tuż za krawędzią widoku kamery w danym kierunku od jej środka.</summary>
    private Vector2 ViewEdgePoint(float angle, float margin)
    {
        Vector2 c = targetCamera.transform.position;
        Vector2 h = ViewHalfSize();
        Vector2 dir = new Vector2(Mathf.Cos(angle), Mathf.Sin(angle));

        float tx = Mathf.Abs(dir.x) > 0.0001f ? h.x / Mathf.Abs(dir.x) : float.MaxValue;
        float ty = Mathf.Abs(dir.y) > 0.0001f ? h.y / Mathf.Abs(dir.y) : float.MaxValue;
        return c + dir * (Mathf.Min(tx, ty) + margin);
    }

    private Vector2 ViewHalfSize()
    {
        return GameView.HalfSize(targetCamera);
    }

    private float FarRingMin()
    {
        return Mathf.Max(farMinDistance, ViewHalfSize().magnitude + nearMarginMax + 1f);
    }

    private float FarRingMax()
    {
        return Mathf.Max(FarRingMin() + 1f, farMaxDistance);
    }
    private Vector2 NearPosition()
    {
        Vector2 c = targetCamera.transform.position;
        Vector2 h = ViewHalfSize();
        float m = NextFloat(nearMarginMin, nearMarginMax);

        if (TryGetSectorAngle(out float sectorAngle))
            return ViewEdgePoint(sectorAngle, m);

        float total = topWeight + 2f * sideWeight + bottomWeight;
        float r = NextFloat(0f, Mathf.Max(0.0001f, total));

        if (r < topWeight || total <= 0f)
            return new Vector2(c.x + NextFloat(-h.x - m, h.x + m), c.y + h.y + m);
        r -= topWeight;

        if (r < sideWeight)
            return new Vector2(c.x - h.x - m, c.y + NextFloat(-h.y - m, h.y + m));
        r -= sideWeight;

        if (r < sideWeight)
            return new Vector2(c.x + h.x + m, c.y + NextFloat(-h.y - m, h.y + m));

        return new Vector2(c.x + NextFloat(-h.x - m, h.x + m), c.y - h.y - m);
    }
    private Vector2 FarPosition()
    {
        float minDistance = FarRingMin();
        float maxDistance = FarRingMax();

        if (!TryGetSectorAngle(out float angle))
            angle = NextFloat(0f, Mathf.PI * 2f);

        float distance = NextFloat(minDistance, maxDistance);
        return (Vector2)player.position + new Vector2(Mathf.Cos(angle), Mathf.Sin(angle)) * distance;
    }

    private Vector2 ComputeDirection(Vector2 spawnPosition, float speed)
    {
        Vector2 playerPos = player.position;
        Vector2 predicted = rng.NextDouble() < leadChance
            ? Intercept(playerPos, playerVelocity * leadAmount, spawnPosition, speed)
            : playerAveragePos;

        bool aimed = rng.NextDouble() < aimedChance;
        Vector2 target = aimed ? predicted : predicted + RandomInCircle() * passThroughRadius;
        float spread = aimed ? aimedSpreadDegrees : spreadDegrees;

        Vector2 direction = target - spawnPosition;
        direction = direction.sqrMagnitude > 0.0001f ? direction.normalized : Vector2.down;

        return Rotate(direction, NextFloat(-spread, spread));
    }
    private EnemyData PickType()
    {
        if (types == null || types.Length == 0) return null;

        float total = 0f;
        foreach (AsteroidType t in types)
        {
            if (t.data != null) total += t.weight;
        }
        if (total <= 0f) return null;

        float r = NextFloat(0f, total);
        foreach (AsteroidType t in types)
        {
            if (t.data == null) continue;

            if (r < t.weight) return t.data;
            r -= t.weight;
        }
        return types[types.Length - 1].data;
    }

    /// <summary>Ustawia ziarno losowania (null = losowe). Działa od następnego ResetSpawner().</summary>
    public void SetSeed(int? newSeed)
    {
        useFixedSeed = newSeed.HasValue;
        if (newSeed.HasValue) seed = newSeed.Value;
    }

    private void InitRandom()
    {
        int s = useFixedSeed ? seed : Environment.TickCount;
        rng = new System.Random(s);
    }

    private float NextFloat(float min, float max)
    {
        return min + (float)rng.NextDouble() * (max - min);
    }

    private Vector2 RandomInCircle()
    {
        float angle = NextFloat(0f, Mathf.PI * 2f);
        float radius = Mathf.Sqrt((float)rng.NextDouble());
        return new Vector2(Mathf.Cos(angle), Mathf.Sin(angle)) * radius;
    }

    private static Vector2 Rotate(Vector2 v, float degrees)
    {
        float rad = degrees * Mathf.Deg2Rad;
        float cos = Mathf.Cos(rad);
        float sin = Mathf.Sin(rad);
        return new Vector2(v.x * cos - v.y * sin, v.x * sin + v.y * cos);
    }
    private void OnDrawGizmosSelected()
    {
        Camera cam = targetCamera != null ? targetCamera : Camera.main;
        Transform p = player;
        if (p == null)
        {
            var pc = FindFirstObjectByType<PlayerController>();
            if (pc != null) p = pc.transform;
        }
        if (cam == null || p == null) return;

        Vector2 c = cam.transform.position;
        Vector2 h = GameView.HalfSize(cam);

        Gizmos.color = new Color(1f, 0.9f, 0.2f, 0.9f);
        Gizmos.DrawWireCube(c, (h + Vector2.one * nearMarginMin) * 2f);
        Gizmos.DrawWireCube(c, (h + Vector2.one * nearMarginMax) * 2f);

        float minDist = Mathf.Max(farMinDistance, h.magnitude + nearMarginMax + 1f);
        Gizmos.color = new Color(0.2f, 0.9f, 1f, 0.9f);
        DrawCircle(p.position, minDist);
        DrawCircle(p.position, Mathf.Max(minDist + 1f, farMaxDistance));

        Gizmos.color = new Color(1f, 0.3f, 0.3f, 0.9f);
        DrawCircle(p.position, despawnDistance);
    }

    private static void DrawCircle(Vector3 center, float radius)
    {
        const int segments = 64;
        Vector3 prev = center + new Vector3(radius, 0f, 0f);
        for (int i = 1; i <= segments; i++)
        {
            float a = i / (float)segments * Mathf.PI * 2f;
            Vector3 next = center + new Vector3(Mathf.Cos(a), Mathf.Sin(a), 0f) * radius;
            Gizmos.DrawLine(prev, next);
            prev = next;
        }
    }

#if UNITY_EDITOR
    private void OnValidate()
    {
        initialDelay = Mathf.Max(0f, initialDelay);
        nearMarginMin = Mathf.Max(0f, nearMarginMin);
        nearMarginMax = Mathf.Max(nearMarginMin, nearMarginMax);
        farMinDistance = Mathf.Max(1f, farMinDistance);
        farMaxDistance = Mathf.Max(farMinDistance + 1f, farMaxDistance);
        despawnDistance = Mathf.Max(farMaxDistance + 5f, despawnDistance);
        prewarmCount = Mathf.Max(0, prewarmCount);
        passThroughRadius = Mathf.Max(0f, passThroughRadius);
        aheadSpreadDegrees = Mathf.Clamp(aheadSpreadDegrees, 0f, 180f);
        minSpeedForBias = Mathf.Max(0f, minSpeedForBias);
    }
#endif
}