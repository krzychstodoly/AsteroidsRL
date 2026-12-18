using System.Collections.Generic;
using UnityEngine;

/// <summary>
/// Spawner pickupów (bronie, apteczki).
///  - Pickup pojawia się tuż za krawędzią widoku, z LOSOWEJ strony (nie zawsze z góry),
///    i dryfuje powoli w okolice gracza. Lot w jedną stronę nie zbiera wszystkiego.
///  - Znika, gdy gracz odleci za daleko albo po upływie czasu życia - nie da się go "zostawić na potem".
///  - Lepsze bronie odblokowują się z czasem epizodu (SpawnEntry.availableFrom).
/// </summary>
public class PickupSpawner : MonoBehaviour
{
    [System.Serializable]
    public class SpawnEntry
    {
        [Tooltip("Prefab pickupa (np. WeaponPickup / HealthPickup).")]
        public GameObject prefab;
        [Tooltip("Waga losowania. Im większa, tym częściej. Lepsze bronie = mniejsza waga.")]
        [Min(0f)] public float weight = 1f;
        [Tooltip("Od której sekundy epizodu ten pickup może się pojawiać (progresja broni).")]
        [Min(0f)] public float availableFrom = 0f;
        [Tooltip("Do której sekundy może się pojawiać (0 = bez końca).")]
        [Min(0f)] public float availableUntil = 0f;

        public bool IsAvailable(float time) =>
            prefab != null && weight > 0f && time >= availableFrom && (availableUntil <= 0f || time <= availableUntil);
    }

    [Header("References")]
    [Tooltip("Kamera gracza. Puste = Camera.main (kamera musi mieć tag MainCamera).")]
    [SerializeField] private Camera targetCamera;
    [Tooltip("Gracz. Puste = szuka PlayerController na scenie.")]
    [SerializeField] private PlayerController player;

    [Header("Entries")]
    [SerializeField] private SpawnEntry[] entries;

    [Header("Timing")]
    [Tooltip("Opóźnienie pierwszego spawnu po starcie / resecie.")]
    [SerializeField] private float initialDelay = 2f;
    [SerializeField] private float minDelay = 6f;
    [SerializeField] private float maxDelay = 12f;
    [Tooltip("Maks. liczba pickupów na mapie naraz. Licznik czeka, gdy limit osiągnięty.")]
    [SerializeField] private int maxActive = 3;

    [Header("Placement (względem widoku kamery)")]
    [Tooltip("Odległość za krawędzią widoku, w której pojawia się pickup.")]
    [SerializeField] private float spawnMarginOutsideView = 0.4f;
    [Tooltip("Pickup dryfuje w losowy punkt w tym promieniu wokół gracza.")]
    [SerializeField] private float targetRadius = 1f;

    [Header("Despawn")]
    [Tooltip("Pickup znika, gdy jest dalej od gracza niż tyle jednostek.")]
    [SerializeField] private float despawnDistance = 6f;
    [Tooltip("Pickup znika po tylu sekundach (0 = bez limitu).")]
    [SerializeField] private float maxAge = 20f;

    [Header("Drift")]
    [SerializeField] private float fallSpeedMin = 0.3f;
    [SerializeField] private float fallSpeedMax = 0.6f;

    [Header("Randomness")]
    [SerializeField] private bool useFixedSeed = false;
    [SerializeField] private int seed = 1234;

    private readonly List<GameObject> active = new List<GameObject>();
    private readonly List<float> spawnTimes = new List<float>();
    private System.Random rng;
    private float timer;
    private float elapsed;

    public int ActiveCount => active.Count;
    /// <summary>Czas od startu epizodu (sterowanie dostępnością pickupów).</summary>
    public float Elapsed => elapsed;
    public IReadOnlyList<GameObject> ActivePickups => active;

    private void Awake()
    {
        if (targetCamera == null)
            targetCamera = Camera.main;

        if (player == null)
            player = FindFirstObjectByType<PlayerController>();

        InitRandom();
        timer = initialDelay;
    }

    private void Update()
    {
        if (targetCamera == null || player == null) return;

        elapsed += Time.deltaTime;
        CleanupActive();

        if (active.Count >= maxActive) return;

        timer -= Time.deltaTime;
        if (timer <= 0f)
        {
            SpawnOne();
            timer = NextFloat(minDelay, maxDelay);
        }
    }

    public GameObject SpawnNow()
    {
        return targetCamera != null && player != null ? SpawnOne() : null;
    }

    public void ClearAll()
    {
        foreach (GameObject go in active)
        {
            if (go == null) continue;
            go.SetActive(false); // od razu - Destroy działa dopiero na końcu klatki (determinizm)
            Destroy(go);
        }
        active.Clear();
        spawnTimes.Clear();
    }

    public void ResetSpawner()
    {
        ClearAll();
        InitRandom();
        timer = initialDelay;
        elapsed = 0f;
    }

    /// <summary>Ustawia ziarno losowania (null = losowe). Działa od następnego ResetSpawner().</summary>
    public void SetSeed(int? newSeed)
    {
        useFixedSeed = newSeed.HasValue;
        if (newSeed.HasValue) seed = newSeed.Value;
    }

    private void InitRandom()
    {
        int s = useFixedSeed ? seed : System.Environment.TickCount;
        rng = new System.Random(s);
    }

    private static Vector2 GetViewHalfSize(Camera cam)
    {
        return GameView.HalfSize(cam);
    }

    private void CleanupActive()
    {
        Vector2 playerPos = player.transform.position;
        float sqrDespawn = despawnDistance * despawnDistance;

        for (int i = active.Count - 1; i >= 0; i--)
        {
            GameObject go = active[i];

            if (go == null)
            {
                RemoveAt(i);
                continue;
            }

            bool tooFar = ((Vector2)go.transform.position - playerPos).sqrMagnitude > sqrDespawn;
            bool tooOld = maxAge > 0f && elapsed - spawnTimes[i] > maxAge;
            if (tooFar || tooOld)
            {
                Destroy(go);
                RemoveAt(i);
            }
        }
    }

    private void RemoveAt(int i)
    {
        active.RemoveAt(i);
        spawnTimes.RemoveAt(i);
    }

    private GameObject SpawnOne()
    {
        GameObject prefab = PickPrefab();
        if (prefab == null) return null;

        // Losowy kierunek od środka widoku -> punkt tuż za krawędzią widoku
        Vector2 center = targetCamera.transform.position;
        Vector2 half = GetViewHalfSize(targetCamera);
        float angle = NextFloat(0f, Mathf.PI * 2f);
        Vector2 dir = new Vector2(Mathf.Cos(angle), Mathf.Sin(angle));
        float tx = Mathf.Abs(dir.x) > 0.0001f ? half.x / Mathf.Abs(dir.x) : float.MaxValue;
        float ty = Mathf.Abs(dir.y) > 0.0001f ? half.y / Mathf.Abs(dir.y) : float.MaxValue;
        Vector2 pos = center + dir * (Mathf.Min(tx, ty) + spawnMarginOutsideView);

        GameObject instance = Instantiate(prefab, new Vector3(pos.x, pos.y, prefab.transform.position.z), Quaternion.identity);
        active.Add(instance);
        spawnTimes.Add(elapsed);

        if (instance.TryGetComponent(out PickupBase pickup))
        {
            float a = NextFloat(0f, Mathf.PI * 2f);
            float r = Mathf.Sqrt((float)rng.NextDouble()) * targetRadius;
            Vector2 target = (Vector2)player.transform.position + new Vector2(Mathf.Cos(a), Mathf.Sin(a)) * r;
            Vector2 drift = target - pos;
            drift = drift.sqrMagnitude > 0.0001f ? drift.normalized : -dir;
            pickup.SetFallVelocity(drift * NextFloat(fallSpeedMin, fallSpeedMax));
        }

        return instance;
    }

    private GameObject PickPrefab()
    {
        if (entries == null || entries.Length == 0) return null;

        float total = 0f;
        foreach (SpawnEntry e in entries)
        {
            if (e.IsAvailable(elapsed))
                total += e.weight;
        }
        if (total <= 0f) return null;

        float r = NextFloat(0f, total);
        GameObject lastAvailable = null;
        foreach (SpawnEntry e in entries)
        {
            if (!e.IsAvailable(elapsed)) continue;

            lastAvailable = e.prefab;
            if (r < e.weight)
                return e.prefab;
            r -= e.weight;
        }
        return lastAvailable;
    }

    private float NextFloat(float min, float max)
    {
        return min + (float)rng.NextDouble() * (max - min);
    }

    private void OnDrawGizmosSelected()
    {
        Camera cam = targetCamera != null ? targetCamera : Camera.main;
        if (cam == null) return;

        Vector2 center = cam.transform.position;
        Vector2 half = GetViewHalfSize(cam);
        Gizmos.color = new Color(0.2f, 1f, 0.4f, 0.9f);
        Gizmos.DrawWireCube(center, (half + Vector2.one * spawnMarginOutsideView) * 2f);
    }

#if UNITY_EDITOR
    private void OnValidate()
    {
        minDelay = Mathf.Max(0.1f, minDelay);
        maxDelay = Mathf.Max(minDelay, maxDelay);
        maxActive = Mathf.Max(1, maxActive);
        spawnMarginOutsideView = Mathf.Max(0f, spawnMarginOutsideView);
        targetRadius = Mathf.Max(0f, targetRadius);
        fallSpeedMin = Mathf.Max(0f, fallSpeedMin);
        fallSpeedMax = Mathf.Max(fallSpeedMin, fallSpeedMax);
        despawnDistance = Mathf.Max(1f, despawnDistance);
        maxAge = Mathf.Max(0f, maxAge);
    }
#endif
}
