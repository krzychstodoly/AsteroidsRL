using UnityEngine;

/// <summary>Apteczka: leczy gracza. Opcjonalnie nie da się jej zebrać przy pełnym HP.</summary>
public class HealthPickup : PickupBase
{
    [Header("Health")]
    [SerializeField] private float healAmount = 25f;
    [Tooltip("true = przy pełnym HP apteczki nie da się zebrać (spada dalej).")]
    [SerializeField] private bool onlyWhenDamaged = true;

    public float HealAmount => healAmount;

    public override PickupKind Kind => PickupKind.Health;

    protected override string GetDefaultTitle() => "Health";
    protected override string GetDefaultSubtitle() => $"+{healAmount:0} HP";

    protected override bool OnCollect(GameObject collector)
    {
        var health = collector.GetComponentInChildren<Health>();
        if (health == null)
            health = collector.GetComponentInParent<Health>();

        if (health == null)
        {
            Debug.LogWarning("HealthPickup: nie znaleziono komponentu Health na graczu.", this);
            return false;
        }

        if (health.IsDead) return false;
        if (onlyWhenDamaged && health.Current >= health.Max) return false;

        health.Heal(healAmount);
        return true;
    }
}