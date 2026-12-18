using UnityEngine;

/// <summary>
/// Proste, "głupie" strategie (baseline'y). Służą do testów balansu:
/// żadna z nich nie powinna przeżywać długo. To też punkty odniesienia dla agenta PPO.
/// </summary>
public class ScriptedBrain : MonoBehaviour, IShipBrain
{
    public enum Strategy
    {
        /// <summary>Nic nie robi.</summary>
        Idle,
        /// <summary>Tylko strzela, stoi w miejscu.</summary>
        StandAndShoot,
        /// <summary>Ciągły ciąg do przodu + strzał (lot w jedną stronę).</summary>
        ThrustAndShoot,
        /// <summary>Kręci się w miejscu i strzela.</summary>
        SpinAndShoot,
        /// <summary>Lata w kółko (ciąg + skręt) i strzela.</summary>
        CircleAndShoot,
        /// <summary>Ciąg + strzał, co kilka sekund losowy skręt (zygzak).</summary>
        ZigZagAndShoot,
        /// <summary>
        /// "Rozsądny" gracz z ręcznymi regułami: celuje z wyprzedzeniem w najgroźniejszą asteroidę,
        /// ucieka przed kolizją, zbiera lepsze bronie i apteczki. Górny punkt odniesienia bez uczenia.
        /// </summary>
        Heuristic,
        /// <summary>Ta sama heurystyka, ale bez strzelania - sprawdza, czy samo unikanie wystarcza.</summary>
        HeuristicNoShoot
    }

    [SerializeField] private Strategy strategy = Strategy.ThrustAndShoot;
    [SerializeField] private float zigZagPeriod = 2f;

    [Header("Heuristic")]
    [SerializeField] private float threatRange = 3f;
    [Tooltip("Asteroida jest groźna, gdy minie gracza bliżej niż tyle (jednostki).")]
    [SerializeField] private float dangerMissDistance = 0.35f;
    [SerializeField] private float dangerTime = 1.6f;
    [SerializeField] private float pickupRange = 2.5f;

    private PlayerController ship;
    private Health shipHealth;
    private PlayerWeaponController weapons;
    private AsteroidSpawner asteroids;
    private PickupSpawner pickups;
    private HunterSpawner hunters;

    private float timer;
    private float turn;

    public Strategy CurrentStrategy
    {
        get => strategy;
        set => strategy = value;
    }

    public ShipControls GetControls()
    {
        var c = new ShipControls();

        switch (strategy)
        {
            case Strategy.Idle:
                break;
            case Strategy.StandAndShoot:
                c.shoot = true;
                break;
            case Strategy.ThrustAndShoot:
                c.move = new Vector2(0f, 1f);
                c.shoot = true;
                break;
            case Strategy.SpinAndShoot:
                c.move = new Vector2(1f, 0f);
                c.shoot = true;
                break;
            case Strategy.CircleAndShoot:
                c.move = new Vector2(0.5f, 1f);
                c.shoot = true;
                break;
            case Strategy.ZigZagAndShoot:
                timer -= Time.deltaTime;
                if (timer <= 0f)
                {
                    timer = zigZagPeriod;
                    turn = Random.Range(-1, 2);
                }
                bool turning = timer > zigZagPeriod - 0.35f;
                c.move = new Vector2(turning ? turn : 0f, 1f);
                c.shoot = true;
                break;
            case Strategy.Heuristic:
                c = HeuristicControls();
                break;
            case Strategy.HeuristicNoShoot:
                c = HeuristicControls();
                c.shoot = false;
                break;
        }

        return c;
    }

    // ---------- Heurystyka ----------

    private ShipControls HeuristicControls()
    {
        var c = new ShipControls { shoot = true };
        if (ship == null)
        {
            ship = GetComponent<PlayerController>();
            shipHealth = GetComponent<Health>();
            weapons = GetComponent<PlayerWeaponController>();
            asteroids = FindFirstObjectByType<AsteroidSpawner>();
            pickups = FindFirstObjectByType<PickupSpawner>();
            if (ship == null || asteroids == null) return c;
        }

        Vector2 pos = ship.transform.position;
        Vector2 vel = ship.Velocity;

        // 1) Najgroźniejsza asteroida (najkrótszy czas do bliskiego minięcia) i najbliższa jako cel zapasowy
        Asteroid danger = null, nearest = null;
        float dangerT = float.MaxValue, nearestD = float.MaxValue;
        foreach (Asteroid a in asteroids.ActiveAsteroids)
        {
            Vector2 r = (Vector2)a.transform.position - pos;
            float d = r.magnitude;
            if (d > threatRange) continue;
            if (d < nearestD) { nearestD = d; nearest = a; }

            Vector2 rv = a.Velocity - vel;
            float rv2 = rv.sqrMagnitude;
            if (rv2 < 0.0001f) continue;
            float tStar = -Vector2.Dot(r, rv) / rv2;
            if (tStar < 0f || tStar > dangerTime) continue;
            float miss = (r + rv * tStar).magnitude;
            float radius = a.Data != null ? a.Data.scale * 0.1f : 0.1f;
            if (miss < dangerMissDistance + radius && tStar < dangerT) { dangerT = tStar; danger = a; }
        }

        // 2) Pickup wart zebrania (lepsza broń albo apteczka przy niskim HP), gdy nic nie grozi
        Vector2? pickupPos = null;
        if (danger == null && pickups != null)
        {
            float best = pickupRange;
            foreach (GameObject go in pickups.ActivePickups)
            {
                if (go == null || !go.TryGetComponent(out PickupBase p)) continue;
                bool wanted = (p.Kind == PickupKind.Weapon && p.Tier > weapons.CurrentTier)
                              || (p.Kind == PickupKind.Health && shipHealth.Normalized < 0.7f);
                float d = ((Vector2)go.transform.position - pos).magnitude;
                if (wanted && d < best) { best = d; pickupPos = go.transform.position; }
            }
        }

        // 3) Kierunek: pickup > zagrożenie (strzał z wyprzedzeniem) > najbliższa asteroida
        Vector2 aimDir = ship.transform.up;
        float bulletSpeed = weapons != null && weapons.CurrentData != null ? weapons.CurrentData.projectileSpeed : 3f;
        Asteroid target = danger != null ? danger : nearest;

        // Łowca ma priorytet, chyba że asteroida zaraz uderzy
        Hunter hunter = null;
        if (hunters == null) hunters = FindFirstObjectByType<HunterSpawner>();
        if (hunters != null)
        {
            float best = float.MaxValue;
            foreach (Hunter hu in hunters.ActiveHunters)
            {
                if (hu == null) continue;
                float d = ((Vector2)hu.transform.position - pos).sqrMagnitude;
                if (d < best) { best = d; hunter = hu; }
            }
        }

        if (pickupPos.HasValue)
            aimDir = pickupPos.Value - pos;
        else if (hunter != null && (danger == null || dangerT > 0.6f))
            aimDir = AsteroidSpawner.Intercept(hunter.transform.position, hunter.Velocity - vel, pos, bulletSpeed) - pos;
        else if (target != null)
            aimDir = AsteroidSpawner.Intercept(target.transform.position, target.Velocity - vel, pos, bulletSpeed) - pos;

        float angle = Vector2.SignedAngle(ship.transform.up, aimDir);
        c.move.x = Mathf.Clamp(-angle / 25f, -1f, 1f);

        // 4) Ciąg: do pickupa, gdy już patrzymy w jego stronę; ucieczka przed bardzo bliskim zagrożeniem z boku/tyłu
        if (pickupPos.HasValue)
            c.move.y = Mathf.Abs(angle) < 30f ? 1f : 0f;
        else if (danger != null && dangerT < 0.7f)
        {
            Vector2 toDanger = (Vector2)danger.transform.position - pos;
            float side = Mathf.Abs(Vector2.SignedAngle(ship.transform.up, toDanger));
            c.move.y = side > 50f ? 1f : -1f;
        }
        else
            c.move.y = vel.magnitude > 0.4f ? -0.5f : 0f;

        return c;
    }
}
