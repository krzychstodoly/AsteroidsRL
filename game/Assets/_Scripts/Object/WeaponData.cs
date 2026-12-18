using UnityEngine;

[CreateAssetMenu(fileName = "NewWeaponData", menuName = "Weapons/Weapon Data")]
public class WeaponData : ScriptableObject
{
    [Header("General")]
    public string displayName = "Single Blaster";
    public Sprite icon;
    [Tooltip("Jakość broni (1 = najsłabsza). Używane do nagród i kar w RL.")]
    [Min(1)] public int tier = 1;

    [Header("Firing")]
    [Tooltip("Strzały na sekundę.")]
    public float fireRate = 4f;
    [Tooltip("true = strzela przy przytrzymaniu, false = jeden strzał na kliknięcie.")]
    public bool automatic = true;

    [Header("Projectile")]
    public Projectile projectilePrefab;
    public float projectileSpeed = 18f;
    public float projectileLifetime = 2f;
    public float damage = 10f;

    [Header("Effects")]
    [Tooltip("Błysk z lufy przy każdym strzale (particle z Stop Action = Destroy).")]
    public GameObject muzzleFlashPrefab;
    [Tooltip("Efekt w miejscu trafienia (animowany sprite z EffectLifetime). Nadpisuje efekt z prefabu pocisku.")]
    public GameObject hitEffectPrefab;
    [Tooltip("Mnożnik rozmiaru efektu trafienia.")]
    public float hitEffectScale = 1f;

    public float Cooldown => fireRate > 0f ? 1f / fireRate : float.MaxValue;
}