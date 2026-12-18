using System;
using UnityEngine;

public class PlayerWeaponController : MonoBehaviour
{
    [Header("Setup")]
    [Tooltip("Obiekt 'Weapon' (dziecko gracza), pod którym ląduje prefab aktualnej broni.")]
    [SerializeField] private Transform gunsRoot;
    [Tooltip("Prefab broni startowej (np. SingleBlaster, tier 1).")]
    [SerializeField] private Weapon startingWeaponPrefab;

    [Tooltip("Źródło sterowania (człowiek albo mózg AI). Puste = ShipInput na tym obiekcie.")]
    [SerializeField] private ShipInput shipInput;

    public Weapon CurrentWeapon { get; private set; }
    public WeaponData CurrentData => CurrentWeapon != null ? CurrentWeapon.Data : null;
    public int CurrentTier => CurrentData != null ? CurrentData.tier : 0;
    /// <summary>Liczba salw oddanych od startu gry (licznik rosnący, do statystyk).</summary>
    public int ShotsFired { get; private set; }

    public event Action<WeaponData, WeaponData> WeaponPickedUp;

    private void Awake()
    {
        if (shipInput == null)
            shipInput = GetComponentInParent<ShipInput>();

        if (gunsRoot == null)
            gunsRoot = transform;
    }

    private void Start()
    {
        ResetToStartingWeapon();
    }

    private void Update()
    {
        if (CurrentWeapon == null || shipInput == null) return;

        bool wantsToFire = CurrentWeapon.Data.automatic
            ? shipInput.ShootHeld
            : shipInput.ShootPressed;

        if (wantsToFire && CurrentWeapon.TryFire())
            ShotsFired++;
    }
    public Weapon EquipWeapon(Weapon weaponPrefab)
    {
        if (weaponPrefab == null) return CurrentWeapon;

        WeaponData previous = CurrentData;

        if (CurrentWeapon != null && CurrentWeapon.Data == weaponPrefab.Data)
        {
            WeaponPickedUp?.Invoke(previous, previous);
            return CurrentWeapon;
        }

        Mount(weaponPrefab);
        WeaponPickedUp?.Invoke(previous, CurrentData);
        return CurrentWeapon;
    }

    public void ResetToStartingWeapon()
    {
        if (startingWeaponPrefab != null)
            Mount(startingWeaponPrefab);
    }

    public static int TierDelta(WeaponData previous, WeaponData picked)
    {
        int prevTier = previous != null ? previous.tier : 0;
        int newTier = picked != null ? picked.tier : 0;
        return newTier - prevTier;
    }

    private void Mount(Weapon weaponPrefab)
    {
        if (CurrentWeapon != null)
            Destroy(CurrentWeapon.gameObject);

        CurrentWeapon = Instantiate(weaponPrefab, gunsRoot);
    }
}