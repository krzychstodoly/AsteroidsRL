using System;
using System.Collections.Generic;
using UnityEngine;

/// <summary>
/// Spawner łowców. Pierwszy łowca pojawia się po firstSpawnTime sekundach epizodu,
/// kolejni coraz częściej i do maxAlive naraz. HP i szybkostrzelność skaluje DifficultyDirector.
/// Pociski łowców idą przez wspólną pulę AsteroidSpawner (jedna lista wrogich pocisków).
/// </summary>
public class HunterSpawner : MonoBehaviour
{
    [Header("References (puste = znajdzie samo)")]
    [SerializeField] private Hunter hunterPrefab;
    [SerializeField] private AsteroidSpawner asteroidSpawner;
    [SerializeField] private DifficultyDirector difficulty;
    [SerializeField] private Camera targetCamera;
    [SerializeField] private Transform player;
    [SerializeField] private PickupAnnouncer announcer;

    [Header("Schedule (X = sekundy od startu epizodu)")]
    [SerializeField] private float firstSpawnTime = 35f;
    [Tooltip("Odstęp między kolejnymi łowcami (liczony od śmierci/spawnu poprzedniego).")]
    [SerializeField] private AnimationCurve spawnInterval = new AnimationCurve(
        new Keyframe(0f, 30f), new Keyframe(120f, 18f), new Keyframe(240f, 10f), new Keyframe(360f, 7f));
    [Tooltip("Maks. liczba łowców naraz.")]
    [SerializeField] private AnimationCurve maxAlive = new AnimationCurve(
        new Keyframe(0f, 1f), new Keyframe(119f, 1f), new Keyframe(120f, 2f), new Keyframe(209f, 2f), new Keyframe(210f, 3f));

    [Header("Scaling")]
    [Tooltip("HP łowcy = bazowe x mnożnik HP asteroid x to.")]
    [SerializeField] private float healthScale = 1f;
    [Tooltip("Margines za krawędzią widoku, gdzie pojawia się łowca.")]
    [SerializeField] private float spawnMargin = 0.4f;

    [Header("Announcement")]
    [SerializeField] private string announceTitle = "HUNTER INCOMING";
    [SerializeField] private string announceSubtitle = "Shoot it down!";

    private readonly List<Hunter> active = new List<Hunter>();
    private Health playerHealth;
    private float elapsed;
    private float timer;

    public IReadOnlyList<Hunter> ActiveHunters => active;
    public Vector2 PlayerPosition => asteroidSpawner != null ? asteroidSpawner.PlayerPosition : (Vector2)player.position;
    public Vector2 PlayerVelocity => asteroidSpawner != null ? asteroidSpawner.PlayerVelocity : Vector2.zero;

    /// <summary>Łowca zestrzelony.</summary>
    public event Action<Hunter> HunterKilled;
    /// <summary>Pojawił się nowy łowca.</summary>
    public event Action<Hunter> HunterSpawned;
    /// <summary>Łowca stracił HP (ile faktycznie zadano).</summary>
    public event Action<Hunter, float> HunterDamaged;

    // wartości z Inspectora - opcje epizodu (SetEpisodeOverrides) zmieniają je tylko na jeden epizod
    private float defaultFirstSpawnTime;
    private float defaultHealthScale;
    private bool defaultsSaved;

    private void Awake()
    {
        if (asteroidSpawner == null) asteroidSpawner = FindFirstObjectByType<AsteroidSpawner>();
        if (difficulty == null) difficulty = FindFirstObjectByType<DifficultyDirector>();
        if (targetCamera == null) targetCamera = Camera.main;
        if (announcer == null) announcer = FindFirstObjectByType<PickupAnnouncer>();
        if (player == null)
        {
            var pc = FindFirstObjectByType<PlayerController>();
            if (pc != null) player = pc.transform;
        }
        if (player != null) playerHealth = player.GetComponentInChildren<Health>();

        SaveDefaults();
        timer = firstSpawnTime;
    }

    private void SaveDefaults()
    {
        if (defaultsSaved) return;
        defaultsSaved = true;
        defaultFirstSpawnTime = firstSpawnTime;
        defaultHealthScale = healthScale;
    }

    /// <summary>
    /// Ustawienia łowców na następny epizod (działa od ResetSpawner). NaN = wartość z Inspectora.
    /// firstSpawn: po ilu sekundach pierwszy łowca; hpScale: mnożnik HP łowców.
    /// </summary>
    public void SetEpisodeOverrides(float firstSpawn, float hpScale)
    {
        SaveDefaults();
        firstSpawnTime = float.IsNaN(firstSpawn) ? defaultFirstSpawnTime : Mathf.Max(0f, firstSpawn);
        healthScale = float.IsNaN(hpScale) ? defaultHealthScale : Mathf.Max(0.01f, hpScale);
    }

    public float FirstSpawnTime => firstSpawnTime;
    public float HealthScale => healthScale;

    private void Update()
    {
        if (hunterPrefab == null || player == null || targetCamera == null) return;
        if (playerHealth != null && playerHealth.IsDead) return;

        float dt = Time.deltaTime;
        elapsed += dt;

        int limit = Mathf.Max(0, Mathf.RoundToInt(maxAlive.Evaluate(elapsed)));
        if (active.Count >= limit) return;

        timer -= dt;
        if (timer > 0f) return;

        Spawn();
        timer = Mathf.Max(1f, spawnInterval.Evaluate(elapsed));
    }

    // ---------- API ----------

    public void ResetSpawner()
    {
        // SetActive(false) od razu: Destroy działa dopiero na końcu klatki, a do tego czasu łowca
        // z poprzedniego epizodu mógłby się jeszcze ruszyć/strzelić w nowym (determinizm replayów)
        for (int i = active.Count - 1; i >= 0; i--)
        {
            if (active[i] == null) continue;
            active[i].gameObject.SetActive(false);
            Destroy(active[i].gameObject);
        }
        active.Clear();

        elapsed = 0f;
        timer = firstSpawnTime;
    }

    /// <summary>Wymusza pojawienie się łowcy (testy).</summary>
    public Hunter SpawnNow() => Spawn();

    // ---------- Dla Hunter ----------

    public bool CanShoot(Vector2 position, float inset)
    {
        if (playerHealth != null && playerHealth.IsDead) return false;
        return asteroidSpawner != null && asteroidSpawner.IsOnScreen(position, inset);
    }

    public void Fire(Hunter hunter, Vector2 origin, Vector2 velocity, float damage, float lifetime)
    {
        if (asteroidSpawner != null)
            asteroidSpawner.FireEnemyProjectile(origin, velocity, damage, lifetime);
    }

    public Vector2 Separation(Hunter self, float radius)
    {
        Vector2 push = Vector2.zero;
        Vector2 pos = self.transform.position;
        foreach (Hunter h in active)
        {
            if (h == null || h == self) continue;
            Vector2 d = pos - (Vector2)h.transform.position;
            float dist = d.magnitude;
            if (dist < radius && dist > 0.0001f)
                push += d / dist * (1f - dist / radius);
        }
        return push;
    }

    public void OnHunterDamaged(Hunter hunter, float amount) => HunterDamaged?.Invoke(hunter, amount);

    public void OnHunterKilled(Hunter hunter)
    {
        HunterKilled?.Invoke(hunter);
        active.Remove(hunter);
        Destroy(hunter.gameObject);
    }

    // ---------- Spawn ----------

    private Hunter Spawn()
    {
        Vector2 c = targetCamera.transform.position;
        Vector2 h = GameView.HalfSize(targetCamera);

        float angle = UnityEngine.Random.Range(0f, Mathf.PI * 2f);
        Vector2 dir = new Vector2(Mathf.Cos(angle), Mathf.Sin(angle));
        float tx = Mathf.Abs(dir.x) > 0.0001f ? h.x / Mathf.Abs(dir.x) : float.MaxValue;
        float ty = Mathf.Abs(dir.y) > 0.0001f ? h.y / Mathf.Abs(dir.y) : float.MaxValue;
        Vector2 pos = c + dir * (Mathf.Min(tx, ty) + spawnMargin);

        Hunter hunter = PoolParking.Create(hunterPrefab, transform); // patrz PoolParking (determinizm)
        float hp = (difficulty != null ? difficulty.AsteroidHealthMultiplier : 1f) * healthScale;
        hunter.Init(this, pos, hp,
                    difficulty != null ? Mathf.Lerp(1f, difficulty.AsteroidSpeedMultiplier, 0.5f) : 1f,
                    difficulty != null ? difficulty.FireRateMultiplier : 1f,
                    difficulty != null ? difficulty.ContactDamageMultiplier : 1f,
                    difficulty != null ? difficulty.ProjectileDamageMultiplier : 1f,
                    difficulty != null ? difficulty.ProjectileSpeedMultiplier : 1f);
        active.Add(hunter);

        if (announcer != null) announcer.Announce(announceTitle, announceSubtitle);
        HunterSpawned?.Invoke(hunter);
        return hunter;
    }
}
