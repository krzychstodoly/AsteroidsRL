using System.Collections.Generic;
using UnityEngine;

/// <summary>
/// Buduje wektor obserwacji agenta (float[]) w układzie lokalnym statku:
/// oś x = w prawo od dziobu, oś y = do przodu (dziób). Wszystko znormalizowane.
///
/// Układ wektora (sloty posortowane od najbliższego obiektu, puste sloty = same zera):
///   [self]          9 cech statku
///   [asteroid] x K  10 cech na asteroidę
///   [enemy_proj] x K 6 cech na pocisk wroga
///   [hunter] x K    8 cech na łowcę
///   [pickup] x K    7 cech na pickup
/// Nazwy i zakresy wszystkich cech zwraca Describe() (wysyłane do Pythona przy połączeniu).
/// </summary>
public class ObservationCollector : MonoBehaviour
{
    public const int SelfSize = 9;
    public const int AsteroidSlotSize = 10;
    public const int ProjectileSlotSize = 6;
    public const int HunterSlotSize = 8;
    public const int PickupSlotSize = 7;

    [Header("References (puste = znajdzie samo)")]
    [SerializeField] private PlayerController player;
    [SerializeField] private Health health;
    [SerializeField] private PlayerWeaponController weapons;
    [SerializeField] private AsteroidSpawner asteroidSpawner;
    [SerializeField] private PickupSpawner pickupSpawner;
    [SerializeField] private HunterSpawner hunterSpawner;
    [SerializeField] private EpisodeManager episode;

    [Header("Layout (liczba slotów)")]
    [SerializeField] private int maxAsteroids = 8;
    [SerializeField] private int maxProjectiles = 8;
    [SerializeField] private int maxHunters = 3;
    [SerializeField] private int maxPickups = 3;

    [Header("Sensor")]
    [Tooltip("Zasięg 'wzroku' w jednostkach świata. Dalsze obiekty są pomijane, pozycje dzielone przez ten zasięg. " +
             "Widok kamery to ok. 2-5.6 jednostki od środka (zależnie od zoomu).")]
    [SerializeField] private float sensorRange = 5f;

    [Header("Normalization")]
    [Tooltip("Skala prędkości względnych (jednostki/s).")]
    [SerializeField] private float velocityScale = 4f;
    [Tooltip("Skala największej asteroidy (EnemyData.scale).")]
    [SerializeField] private float maxAsteroidScale = 1.6f;
    [Tooltip("Skala HP przeciwników (HP / ta wartość).")]
    [SerializeField] private float enemyHealthScale = 100f;
    [Tooltip("Najwyższy tier broni w grze.")]
    [SerializeField] private int maxWeaponTier = 4;
    [Tooltip("Skala czasu epizodu (czas / ta wartość).")]
    [SerializeField] private float timeScaleSeconds = 300f;

    private float[] buffer;
    private Vector2 axisRight;
    private Vector2 axisUp;
    private Vector2 playerPos;

    private readonly List<Asteroid> asteroidCandidates = new List<Asteroid>();
    private readonly List<EnemyProjectile> projectileCandidates = new List<EnemyProjectile>();
    private readonly List<Hunter> hunterCandidates = new List<Hunter>();
    private readonly List<PickupBase> pickupCandidates = new List<PickupBase>();
    private readonly List<float> distances = new List<float>();

    public int Size => SelfSize
                       + maxAsteroids * AsteroidSlotSize
                       + maxProjectiles * ProjectileSlotSize
                       + maxHunters * HunterSlotSize
                       + maxPickups * PickupSlotSize;

    public int MaxAsteroids => maxAsteroids;
    public int MaxProjectiles => maxProjectiles;
    public int MaxHunters => maxHunters;
    public int MaxPickups => maxPickups;
    public float SensorRange => sensorRange;
    public float VelocityScale => velocityScale;

    private void Awake()
    {
        ResolveReferences();
        AllocateBuffers();
    }

    private void ResolveReferences()
    {
        if (player == null) player = FindFirstObjectByType<PlayerController>();
        if (health == null && player != null) health = player.GetComponentInChildren<Health>();
        if (weapons == null && player != null) weapons = player.GetComponent<PlayerWeaponController>();
        if (asteroidSpawner == null) asteroidSpawner = FindFirstObjectByType<AsteroidSpawner>();
        if (pickupSpawner == null) pickupSpawner = FindFirstObjectByType<PickupSpawner>();
        if (hunterSpawner == null) hunterSpawner = FindFirstObjectByType<HunterSpawner>();
        if (episode == null) episode = FindFirstObjectByType<EpisodeManager>();
    }

    private void AllocateBuffers()
    {
        buffer = new float[Size];
    }

    /// <summary>
    /// Zmienia liczbę slotów i zasięg (np. z konfiguracji przesłanej przez Pythona).
    /// Wartości &lt; 0 = bez zmian.
    /// </summary>
    public void Configure(int asteroids, int projectiles, int hunters, int pickups, float range)
    {
        if (asteroids >= 0) maxAsteroids = asteroids;
        if (projectiles >= 0) maxProjectiles = projectiles;
        if (hunters >= 0) maxHunters = hunters;
        if (pickups >= 0) maxPickups = pickups;
        if (range > 0f) sensorRange = range;
        AllocateBuffers();
    }

    // =====================================================================
    // Wektor obserwacji
    // =====================================================================

    public float[] Collect()
    {
        if (buffer == null || buffer.Length != Size) AllocateBuffers();
        System.Array.Clear(buffer, 0, buffer.Length);
        if (player == null) return buffer;

        axisRight = player.transform.right;
        axisUp = player.transform.up;
        playerPos = player.transform.position;

        int i = 0;
        i = WriteSelf(buffer, i);
        i = WriteAsteroids(buffer, i);
        i = WriteProjectiles(buffer, i);
        i = WriteHunters(buffer, i);
        i = WritePickups(buffer, i);
        return buffer;
    }

    private int WriteSelf(float[] o, int i)
    {
        Vector2 localVelocity = ToLocal(player.Velocity);
        float maxSpeed = Mathf.Max(0.0001f, player.MaxSpeed);
        Weapon w = weapons != null ? weapons.CurrentWeapon : null;
        float cooldown = w != null && w.Data != null ? w.Data.Cooldown : 1f;

        o[i++] = localVelocity.x / maxSpeed;                                         // vel_x
        o[i++] = localVelocity.y / maxSpeed;                                         // vel_y
        o[i++] = Mathf.Clamp(player.AngularVelocity / Mathf.Max(1f, player.TurnSpeed), -1f, 1f); // ang_vel
        o[i++] = health != null ? health.Normalized : 0f;                            // hp
        o[i++] = weapons != null ? weapons.CurrentTier / (float)maxWeaponTier : 0f;  // weapon_tier
        o[i++] = w != null && w.CanFire ? 1f : 0f;                                   // can_fire
        o[i++] = w != null ? Mathf.Clamp01(w.CooldownRemaining / Mathf.Max(0.0001f, cooldown)) : 0f; // cooldown
        o[i++] = health != null && health.IsInvulnerable ? 1f : 0f;                  // invulnerable
        o[i++] = episode != null ? Mathf.Min(episode.EpisodeTime / timeScaleSeconds, 5f) : 0f; // time
        return i;
    }

    private int WriteAsteroids(float[] o, int i)
    {
        int count = 0;
        if (asteroidSpawner != null)
        {
            asteroidCandidates.Clear();
            var list = asteroidSpawner.ActiveAsteroids;
            for (int n = 0; n < list.Count; n++)
                if (list[n] != null && list[n].isActiveAndEnabled) asteroidCandidates.Add(list[n]);
            count = SelectNearest(asteroidCandidates, a => a.transform.position, maxAsteroids);
        }

        for (int k = 0; k < maxAsteroids; k++)
        {
            if (k >= count) { i += AsteroidSlotSize; continue; }

            Asteroid a = asteroidCandidates[k];
            i = WriteBody(o, i, a.transform.position, a.Velocity);
            o[i++] = a.Data != null ? a.Data.scale / maxAsteroidScale : 0f;           // size
            o[i++] = a.Health != null ? Mathf.Min(a.Health.Current / enemyHealthScale, 5f) : 0f; // hp
            o[i++] = a.IsShooter ? 1f : 0f;                                            // shooter
            o[i++] = a.IsCharging ? 1f : 0f;                                           // charging
        }
        return i;
    }

    private int WriteProjectiles(float[] o, int i)
    {
        int count = 0;
        if (asteroidSpawner != null)
        {
            projectileCandidates.Clear();
            var list = asteroidSpawner.ActiveEnemyProjectiles;
            for (int n = 0; n < list.Count; n++)
                if (list[n] != null && list[n].isActiveAndEnabled) projectileCandidates.Add(list[n]);
            count = SelectNearest(projectileCandidates, p => p.transform.position, maxProjectiles);
        }

        for (int k = 0; k < maxProjectiles; k++)
        {
            if (k >= count) { i += ProjectileSlotSize; continue; }

            EnemyProjectile p = projectileCandidates[k];
            i = WriteBody(o, i, p.transform.position, p.Velocity);
        }
        return i;
    }

    private int WriteHunters(float[] o, int i)
    {
        int count = 0;
        if (hunterSpawner != null)
        {
            hunterCandidates.Clear();
            var list = hunterSpawner.ActiveHunters;
            for (int n = 0; n < list.Count; n++)
                if (list[n] != null && list[n].isActiveAndEnabled) hunterCandidates.Add(list[n]);
            count = SelectNearest(hunterCandidates, h => h.transform.position, maxHunters);
        }

        for (int k = 0; k < maxHunters; k++)
        {
            if (k >= count) { i += HunterSlotSize; continue; }

            Hunter h = hunterCandidates[k];
            i = WriteBody(o, i, h.transform.position, h.Velocity);
            o[i++] = h.Health != null ? Mathf.Min(h.Health.Current / enemyHealthScale, 5f) : 0f; // hp
            o[i++] = h.IsCharging ? 1f : 0f;                                           // charging
        }
        return i;
    }

    private int WritePickups(float[] o, int i)
    {
        int count = 0;
        if (pickupSpawner != null)
        {
            pickupCandidates.Clear();
            var list = pickupSpawner.ActivePickups;
            for (int n = 0; n < list.Count; n++)
            {
                GameObject go = list[n];
                if (go == null || !go.TryGetComponent(out PickupBase p) || p.IsCollected) continue;
                pickupCandidates.Add(p);
            }
            count = SelectNearest(pickupCandidates, p => p.transform.position, maxPickups);
        }

        int currentTier = weapons != null ? weapons.CurrentTier : 0;

        for (int k = 0; k < maxPickups; k++)
        {
            if (k >= count) { i += PickupSlotSize; continue; }

            PickupBase p = pickupCandidates[k];
            Vector2 rel = (Vector2)p.transform.position - playerPos;
            Vector2 local = ToLocal(rel) / sensorRange;
            bool isWeapon = p.Kind == PickupKind.Weapon;

            o[i++] = 1f;                                                               // present
            o[i++] = local.x;                                                          // x
            o[i++] = local.y;                                                          // y
            o[i++] = rel.magnitude / sensorRange;                                      // dist
            o[i++] = p.Kind == PickupKind.Health ? 1f : 0f;                            // is_health
            o[i++] = isWeapon ? 1f : 0f;                                               // is_weapon
            o[i++] = isWeapon ? Mathf.Clamp((p.Tier - currentTier) / (float)(maxWeaponTier - 1), -1f, 1f) : 0f; // tier_delta
        }
        return i;
    }

    /// <summary>Wspólne 6 cech: present, x, y, vx, vy (prędkość względem statku), dist.</summary>
    private int WriteBody(float[] o, int i, Vector2 worldPos, Vector2 worldVel)
    {
        Vector2 rel = worldPos - playerPos;
        Vector2 local = ToLocal(rel) / sensorRange;
        Vector2 relVel = ToLocal(worldVel - player.Velocity) / velocityScale;

        o[i++] = 1f;
        o[i++] = local.x;
        o[i++] = local.y;
        o[i++] = Mathf.Clamp(relVel.x, -3f, 3f);
        o[i++] = Mathf.Clamp(relVel.y, -3f, 3f);
        o[i++] = rel.magnitude / sensorRange;
        return i;
    }

    /// <summary>
    /// Zostawia w 'items' obiekty w zasięgu, posortowane rosnąco po odległości; zwraca ile (max 'max').
    /// </summary>
    private int SelectNearest<T>(List<T> items, System.Func<T, Vector3> position, int max)
    {
        float sqrRange = sensorRange * sensorRange;
        distances.Clear();

        int w = 0;
        for (int r = 0; r < items.Count; r++)
        {
            float d = ((Vector2)position(items[r]) - playerPos).sqrMagnitude;
            if (d > sqrRange) continue;
            items[w++] = items[r];
            distances.Add(d);
        }
        items.RemoveRange(w, items.Count - w);

        // sortowanie przez wstawianie (listy są krótkie)
        for (int a = 1; a < items.Count; a++)
        {
            T item = items[a];
            float d = distances[a];
            int b = a - 1;
            while (b >= 0 && distances[b] > d)
            {
                items[b + 1] = items[b];
                distances[b + 1] = distances[b];
                b--;
            }
            items[b + 1] = item;
            distances[b + 1] = d;
        }

        return Mathf.Min(items.Count, max);
    }

    private Vector2 ToLocal(Vector2 world)
    {
        return new Vector2(Vector2.Dot(world, axisRight), Vector2.Dot(world, axisUp));
    }

    // =====================================================================
    // Opis układu (dla Pythona)
    // =====================================================================

    /// <summary>Zapisuje nazwy cech i ich zakresy [low, high] w kolejności wektora.</summary>
    public void Describe(List<string> names, List<float> low, List<float> high)
    {
        names.Clear(); low.Clear(); high.Clear();

        void F(string n, float lo, float hi) { names.Add(n); low.Add(lo); high.Add(hi); }

        F("self.vel_x", -1f, 1f);
        F("self.vel_y", -1f, 1f);
        F("self.ang_vel", -1f, 1f);
        F("self.hp", 0f, 1f);
        F("self.weapon_tier", 0f, 1f);
        F("self.can_fire", 0f, 1f);
        F("self.cooldown", 0f, 1f);
        F("self.invulnerable", 0f, 1f);
        F("self.time", 0f, 5f);

        for (int k = 0; k < maxAsteroids; k++)
        {
            string p = $"asteroid{k}.";
            Body(p);
            F(p + "size", 0f, 1.5f);
            F(p + "hp", 0f, 5f);
            F(p + "shooter", 0f, 1f);
            F(p + "charging", 0f, 1f);
        }
        for (int k = 0; k < maxProjectiles; k++)
            Body($"enemy_proj{k}.");
        for (int k = 0; k < maxHunters; k++)
        {
            string p = $"hunter{k}.";
            Body(p);
            F(p + "hp", 0f, 5f);
            F(p + "charging", 0f, 1f);
        }
        for (int k = 0; k < maxPickups; k++)
        {
            string p = $"pickup{k}.";
            F(p + "present", 0f, 1f);
            F(p + "x", -1f, 1f);
            F(p + "y", -1f, 1f);
            F(p + "dist", 0f, 1f);
            F(p + "is_health", 0f, 1f);
            F(p + "is_weapon", 0f, 1f);
            F(p + "tier_delta", -1f, 1f);
        }

        void Body(string p)
        {
            F(p + "present", 0f, 1f);
            F(p + "x", -1f, 1f);
            F(p + "y", -1f, 1f);
            F(p + "vx", -3f, 3f);
            F(p + "vy", -3f, 3f);
            F(p + "dist", 0f, 1f);
        }
    }

    // =====================================================================
    // Pełny stan świata (opcjonalny, do debugowania / analizy / baseline'ów)
    // =====================================================================

    /// <summary>
    /// Zapisuje pełny stan świata w układzie świata (bez normalizacji i bez limitu slotów/zasięgu).
    /// To jest *stan środowiska*, a nie obserwacja agenta - do analizy i heurystyk po stronie Pythona.
    /// </summary>
    public void WriteRawState(JsonWriter w)
    {
        w.BeginObject();

        if (player != null)
        {
            Weapon weapon = weapons != null ? weapons.CurrentWeapon : null;
            w.Key("player").BeginObject();
            Vec(w, "pos", player.transform.position);
            Vec(w, "vel", player.Velocity);
            w.Field("heading_deg", player.transform.eulerAngles.z);
            w.Field("ang_vel_deg", player.AngularVelocity);
            w.Field("hp", health != null ? health.Current : 0f);
            w.Field("hp_max", health != null ? health.Max : 0f);
            w.Field("invulnerable", health != null && health.IsInvulnerable);
            w.Field("weapon", weapon != null && weapon.Data != null ? weapon.Data.displayName : null);
            w.Field("weapon_tier", weapons != null ? weapons.CurrentTier : 0);
            w.Field("cooldown_remaining", weapon != null ? weapon.CooldownRemaining : 0f);
            w.Field("radius", ColliderRadius(player.gameObject));
            w.EndObject();
        }

        w.Key("player_projectiles").BeginArray();
        foreach (Projectile p in Projectile.Active)
        {
            if (p == null || !p.isActiveAndEnabled) continue;
            w.BeginObject();
            Vec(w, "pos", p.transform.position);
            Vec(w, "vel", p.Velocity);
            w.EndObject();
        }
        w.EndArray();

        w.Key("asteroids").BeginArray();
        if (asteroidSpawner != null)
        {
            foreach (Asteroid a in asteroidSpawner.ActiveAsteroids)
            {
                if (a == null || !a.isActiveAndEnabled) continue;
                w.BeginObject();
                w.Field("type", a.Data != null ? a.Data.displayName : null);
                Vec(w, "pos", a.transform.position);
                Vec(w, "vel", a.Velocity);
                w.Field("radius", ColliderRadius(a.gameObject));
                w.Field("scale", a.Data != null ? a.Data.scale : 0f);
                w.Field("hp", a.Health != null ? a.Health.Current : 0f);
                w.Field("contact_damage", a.ContactDamage);
                w.Field("shooter", a.IsShooter);
                w.Field("charging", a.IsCharging);
                w.Field("time_to_shot", a.IsShooter ? a.TimeToNextShot : -1f);
                w.EndObject();
            }
        }
        w.EndArray();

        w.Key("enemy_projectiles").BeginArray();
        if (asteroidSpawner != null)
        {
            foreach (EnemyProjectile p in asteroidSpawner.ActiveEnemyProjectiles)
            {
                if (p == null || !p.isActiveAndEnabled) continue;
                w.BeginObject();
                Vec(w, "pos", p.transform.position);
                Vec(w, "vel", p.Velocity);
                w.Field("damage", p.Damage);
                w.Field("radius", p.Radius);
                w.EndObject();
            }
        }
        w.EndArray();

        w.Key("hunters").BeginArray();
        if (hunterSpawner != null)
        {
            foreach (Hunter h in hunterSpawner.ActiveHunters)
            {
                if (h == null || !h.isActiveAndEnabled) continue;
                w.BeginObject();
                Vec(w, "pos", h.transform.position);
                Vec(w, "vel", h.Velocity);
                w.Field("radius", ColliderRadius(h.gameObject));
                w.Field("hp", h.Health != null ? h.Health.Current : 0f);
                w.Field("hp_max", h.Health != null ? h.Health.Max : 0f);
                w.Field("charging", h.IsCharging);
                w.Field("time_to_shot", h.TimeToNextShot);
                w.Field("contact_damage", h.ContactDamage);
                w.EndObject();
            }
        }
        w.EndArray();

        w.Key("pickups").BeginArray();
        if (pickupSpawner != null)
        {
            foreach (GameObject go in pickupSpawner.ActivePickups)
            {
                if (go == null || !go.TryGetComponent(out PickupBase p) || p.IsCollected) continue;
                w.BeginObject();
                w.Field("kind", p.Kind.ToString());
                w.Field("tier", p.Tier);
                Vec(w, "pos", p.transform.position);
                Vec(w, "vel", p.Velocity);
                w.Field("radius", ColliderRadius(go));
                w.EndObject();
            }
        }
        w.EndArray();

        w.EndObject();
    }

    private static void Vec(JsonWriter w, string key, Vector2 v)
    {
        w.Key(key).BeginArray().Value(v.x).Value(v.y).EndArray();
    }

    /// <summary>Promień kolizji obiektu w jednostkach świata (z CircleCollider2D i skali).</summary>
    private static float ColliderRadius(GameObject go)
    {
        var c = go.GetComponentInChildren<CircleCollider2D>();
        if (c == null) return 0f;
        Vector3 s = c.transform.lossyScale;
        return c.radius * Mathf.Max(Mathf.Abs(s.x), Mathf.Abs(s.y));
    }

#if UNITY_EDITOR
    private void OnValidate()
    {
        maxAsteroids = Mathf.Max(0, maxAsteroids);
        maxProjectiles = Mathf.Max(0, maxProjectiles);
        maxHunters = Mathf.Max(0, maxHunters);
        maxPickups = Mathf.Max(0, maxPickups);
        sensorRange = Mathf.Max(0.5f, sensorRange);
        velocityScale = Mathf.Max(0.1f, velocityScale);
        maxWeaponTier = Mathf.Max(2, maxWeaponTier);
    }
#endif
}
