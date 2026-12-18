using System;
using UnityEngine;

public class Health : MonoBehaviour, IDamageable
{
    [SerializeField] private float maxHealth = 100f;
    [Tooltip("Czas nietykalności po otrzymaniu obrażeń (0 = brak).")]
    [SerializeField] private float invulnerabilityTime = 0f;
    [Tooltip("Zniszczyć obiekt po śmierci (wrogowie: tak, gracz: nie - epizodem zarządza menedżer).")]
    [SerializeField] private bool destroyOnDeath = false;

    [Header("State")]
    [Tooltip("Aktualne HP. Można edytować w Inspectorze (także w Play Mode) do testów.")]
    [SerializeField] private float current = 100f;
    [Tooltip("true = przy starcie HP = Max Health. Odznacz, żeby startować z wartością 'Current'.")]
    [SerializeField] private bool startAtMaxHealth = true;

    public float Current => current;
    public float Max => maxHealth;
    public float Normalized => maxHealth > 0f ? Current / maxHealth : 0f;
    public bool IsDead { get; private set; }
    /// <summary>Chwilowa nietykalność po otrzymaniu obrażeń.</summary>
    // tolerancja jak w Weapon.TimeEps - wynik nie zależy od zaokrągleń bezwzględnego czasu sesji
    public bool IsInvulnerable => Time.timeAsDouble + Weapon.TimeEps < invulnerableUntil;

    public event Action<float> Damaged;
    public event Action<float> Healed;
    public event Action<Health> Died;

    private double invulnerableUntil; // double: patrz Weapon.nextFireTime

    private void Awake()
    {
        if (startAtMaxHealth)
            current = maxHealth;
    }

    public void TakeDamage(float amount)
    {
        if (IsDead || amount <= 0f) return;
        if (IsInvulnerable) return;

        float dealt = Mathf.Min(amount, Current);
        current -= dealt;
        invulnerableUntil = Time.timeAsDouble + invulnerabilityTime;

        Damaged?.Invoke(dealt);

        if (Current <= 0f)
            Die();
    }

    public void Heal(float amount)
    {
        if (IsDead || amount <= 0f) return;

        float healed = Mathf.Min(amount, maxHealth - Current);
        if (healed <= 0f) return;

        current += healed;
        Healed?.Invoke(healed);
    }
    public void ResetHealth()
    {
        current = maxHealth;
        IsDead = false;
        invulnerableUntil = 0f;
    }
    public void Initialize(float newMaxHealth)
    {
        maxHealth = Mathf.Max(1f, newMaxHealth);
        current = maxHealth;
        IsDead = false;
        invulnerableUntil = 0f;
    }

    private void Die()
    {
        if (IsDead) return;
        IsDead = true;

        Died?.Invoke(this);

        if (destroyOnDeath)
            Destroy(gameObject);
    }

#if UNITY_EDITOR
    private void OnValidate()
    {
        maxHealth = Mathf.Max(1f, maxHealth);
        current = Mathf.Clamp(current, 0f, maxHealth);
    }
#endif
}