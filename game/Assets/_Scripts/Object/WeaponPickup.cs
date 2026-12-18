using UnityEngine;

/// <summary>Pickup broni: po zebraniu podmienia aktualną broń gracza.</summary>
public class WeaponPickup : PickupBase
{
    [Header("Weapon")]
    [SerializeField] private Weapon weaponPrefab;

    public Weapon WeaponPrefab => weaponPrefab;

    public override PickupKind Kind => PickupKind.Weapon;
    public override int Tier =>
        weaponPrefab != null && weaponPrefab.Data != null ? weaponPrefab.Data.tier : 0;

    protected override string GetDefaultTitle() =>
        weaponPrefab != null && weaponPrefab.Data != null ? weaponPrefab.Data.displayName : "Weapon";

    protected override string GetDefaultSubtitle() =>
        weaponPrefab != null && weaponPrefab.Data != null ? $"Tier {weaponPrefab.Data.tier}" : string.Empty;

    protected override bool OnCollect(GameObject collector)
    {
        var controller = collector.GetComponentInChildren<PlayerWeaponController>();
        if (controller == null)
            controller = collector.GetComponentInParent<PlayerWeaponController>();

        if (controller == null || weaponPrefab == null)
        {
            Debug.LogWarning("WeaponPickup: brak PlayerWeaponController na graczu albo brak Weapon Prefab.", this);
            return false;
        }

        controller.EquipWeapon(weaponPrefab);
        return true;
    }
}