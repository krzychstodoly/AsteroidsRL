using System;
using UnityEngine;
using UnityEngine.Pool;
public abstract class Weapon : MonoBehaviour
{
    [SerializeField] protected WeaponData data;

    [Header("Muzzles")]
    [Tooltip("Punkty, z których wylatują pociski (oś Y = kierunek strzału). Puste = pozycja samej broni.")]
    [SerializeField] private Transform[] muzzles;
    private const float ProjectileZ = 1.15f;

    public WeaponData Data => data;
    public event Action<Weapon> Fired;

    private ObjectPool<Projectile> pool;
    private Transform owner;
    private double nextFireTime;

    protected virtual void Awake()
    {
        Health ownerHealth = GetComponentInParent<Health>();
        owner = ownerHealth != null ? ownerHealth.transform : transform.root;

        if (data == null || data.projectilePrefab == null)
        {
            Debug.LogError($"{name}: brak WeaponData albo projectilePrefab.", this);
            enabled = false;
            return;
        }

        pool = new ObjectPool<Projectile>(
            createFunc: () => PoolParking.Create(data.projectilePrefab, null),
            actionOnGet: PoolParking.OnGet,
            actionOnRelease: PoolParking.OnRelease,
            actionOnDestroy: p => { if (p != null) Destroy(p.gameObject); },
            collectionCheck: false,
            defaultCapacity: 20,
            maxSize: 200);
    }

    private bool disposed;

    protected virtual void OnDestroy()
    {
        disposed = true;
        pool?.Dispose();
    }
    private void ReleaseProjectile(Projectile p)
    {
        if (p == null) return;

        if (disposed)
            Destroy(p.gameObject);
        else
            pool.Release(p);
    }

    // double: float32 przy długim działaniu gry traci precyzję (różne wyniki w kolejnych epizodach RL).
    // Tolerancja TimeEps (<< 1 klatka): gdy cooldown to wielokrotność klatki, porównanie "na granicy"
    // nie może zależeć od zaokrągleń bezwzględnego czasu sesji - inaczej replay rozjeżdża się z nagraniem.
    public const double TimeEps = 1e-4;
    public bool CanFire => Time.timeAsDouble + TimeEps >= nextFireTime;
    /// <summary>Ile sekund zostało do możliwości kolejnego strzału (0 = można strzelać), zaokrąglone do 0.1 ms.</summary>
    public float CooldownRemaining
    {
        get
        {
            double left = nextFireTime - Time.timeAsDouble;
            return left <= TimeEps ? 0f : (float)System.Math.Round(left, 4);
        }
    }
    public bool TryFire()
    {
        if (!enabled || !CanFire) return false;

        nextFireTime = Time.timeAsDouble + data.Cooldown;

        if (muzzles == null || muzzles.Length == 0)
        {
            Fire(transform);
            SpawnMuzzleFlash(transform);
        }
        else
        {
            foreach (Transform muzzle in muzzles)
            {
                if (muzzle == null) continue;

                Fire(muzzle);
                SpawnMuzzleFlash(muzzle);
            }
        }

        Fired?.Invoke(this);
        return true;
    }

    protected abstract void Fire(Transform muzzle);

    private void SpawnMuzzleFlash(Transform muzzle)
    {
        if (data.muzzleFlashPrefab == null) return;

        Instantiate(data.muzzleFlashPrefab, muzzle.position, muzzle.rotation, muzzle);
    }
    protected Projectile SpawnProjectile(Vector3 position, Quaternion rotation)
    {
        Projectile p = pool.Get();

        position.z = ProjectileZ;
        rotation = Quaternion.Euler(0f, 0f, rotation.eulerAngles.z);

        p.transform.SetPositionAndRotation(position, rotation);
        p.SetHitEffect(data.hitEffectPrefab, data.hitEffectScale);
        p.Launch(data.projectileSpeed, data.damage, data.projectileLifetime, owner, ReleaseProjectile);
        return p;
    }
}