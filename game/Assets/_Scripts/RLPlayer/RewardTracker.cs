using UnityEngine;

/// <summary>
/// Zbiera nagrody z eventów gry. Learner co krok woła ConsumeReward().
/// Wszystkie wagi ustawiasz w Inspectorze albo z Pythona (SetWeight), więc kształt nagrody zmieniasz bez kodu.
/// Każda nagroda trafia też do jednej ze składowych (Component), żeby dało się ją analizować osobno.
/// </summary>
public class RewardTracker : MonoBehaviour
{
    /// <summary>Składowe nagrody (kolejność = indeks w tablicach).</summary>
    public enum Component
    {
        Survival,
        AsteroidKill,
        HunterKill,
        Damage,
        Heal,
        Death,
        Weapon,
        HunterHit
    }

    public static readonly string[] ComponentNames =
    {
        "survival", "asteroid_kill", "hunter_kill", "damage", "heal", "death", "weapon", "hunter_hit"
    };

    public const int ComponentCount = 8;

    /// <summary>Nazwy wag, które można zmienić przez SetWeight (np. z mostu Pythona).</summary>
    public static readonly string[] WeightNames =
    {
        "kill_scale", "damage_per_hp", "heal_per_hp", "death_penalty",
        "tier_upgrade", "tier_downgrade", "survival_per_second",
        "hunter_hit_per_hp", "hunter_kill_scale"
    };

    [Header("References (puste = znajdzie samo)")]
    [SerializeField] private Health health;
    [SerializeField] private PlayerWeaponController weapons;
    [SerializeField] private AsteroidSpawner asteroidSpawner;
    [SerializeField] private HunterSpawner hunterSpawner;

    [Header("Rewards")]
    [Tooltip("Mnożnik nagrody za zestrzelenie asteroidy/łowcy (x EnemyData.reward / Hunter.Reward).")]
    [SerializeField] private float killRewardScale = 1f;
    [Tooltip("Kara za każdy utracony punkt HP.")]
    [SerializeField] private float damagePenaltyPerHp = 0.05f;
    [Tooltip("Nagroda za każdy odzyskany punkt HP.")]
    [SerializeField] private float healRewardPerHp = 0.02f;
    [Tooltip("Kara za śmierć (podawana jako dodatnia liczba).")]
    [SerializeField] private float deathPenalty = 10f;

    [Header("Weapon quality (tier)")]
    [Tooltip("Nagroda za każdy zdobyty poziom jakości broni.")]
    [SerializeField] private float tierUpgradeReward = 1f;
    [Tooltip("Kara za każdy utracony poziom jakości broni (podawana jako dodatnia liczba).")]
    [SerializeField] private float tierDowngradePenalty = 1.5f;

    [Header("Hunter")]
    [Tooltip("Nagroda za każdy punkt HP zadany łowcy (gęsty sygnał: każde trafienie od razu się opłaca).")]
    [SerializeField] private float hunterHitRewardPerHp = 0f;
    [Tooltip("Mnożnik nagrody za zestrzelenie łowcy (x Hunter.Reward). Ujemny = jak kill_scale.")]
    [SerializeField] private float hunterKillScale = -1f;

    [Header("Time")]
    [Tooltip("Nagroda za każdą sekundę przeżycia (może być ujemna = kara za czas).")]
    [SerializeField] private float survivalRewardPerSecond = 0.01f;

    [Header("Debug")]
    [SerializeField] private bool logRewards = false;

    private float pending;
    private readonly float[] pendingComponents = new float[ComponentCount];
    private readonly float[] episodeComponents = new float[ComponentCount];
    private float[] defaultWeights;

    /// <summary>Suma nagród od początku epizodu.</summary>
    public float EpisodeReward { get; private set; }

    /// <summary>Suma każdej składowej od początku epizodu (indeks = Component).</summary>
    public float[] EpisodeComponents => episodeComponents;

    private void Awake()
    {
        if (health == null)
        {
            var pc = FindFirstObjectByType<PlayerController>();
            if (pc != null) health = pc.GetComponentInChildren<Health>();
        }
        if (weapons == null) weapons = FindFirstObjectByType<PlayerWeaponController>();
        if (asteroidSpawner == null) asteroidSpawner = FindFirstObjectByType<AsteroidSpawner>();
        if (hunterSpawner == null) hunterSpawner = FindFirstObjectByType<HunterSpawner>();

        defaultWeights = new float[WeightNames.Length];
        for (int i = 0; i < WeightNames.Length; i++)
            defaultWeights[i] = GetWeight(WeightNames[i]);
    }

    private void OnEnable()
    {
        if (health != null)
        {
            health.Damaged += OnDamaged;
            health.Healed += OnHealed;
            health.Died += OnDied;
        }
        if (weapons != null) weapons.WeaponPickedUp += OnWeaponPickedUp;
        if (asteroidSpawner != null) asteroidSpawner.AsteroidKilled += OnAsteroidKilled;
        if (hunterSpawner != null) hunterSpawner.HunterKilled += OnHunterKilled;
        if (hunterSpawner != null) hunterSpawner.HunterDamaged += OnHunterDamaged;
    }

    private void OnDisable()
    {
        if (health != null)
        {
            health.Damaged -= OnDamaged;
            health.Healed -= OnHealed;
            health.Died -= OnDied;
        }
        if (weapons != null) weapons.WeaponPickedUp -= OnWeaponPickedUp;
        if (asteroidSpawner != null) asteroidSpawner.AsteroidKilled -= OnAsteroidKilled;
        if (hunterSpawner != null) hunterSpawner.HunterKilled -= OnHunterKilled;
        if (hunterSpawner != null) hunterSpawner.HunterDamaged -= OnHunterDamaged;
    }

    private void Update()
    {
        if (health != null && health.IsDead) return;

        AddReward(Component.Survival, survivalRewardPerSecond * Time.deltaTime, null);
    }

    // ---------- API ----------

    /// <summary>Zwraca nagrodę zebraną od ostatniego wywołania i zeruje licznik krokowy.</summary>
    public float ConsumeReward()
    {
        float r = pending;
        pending = 0f;
        System.Array.Clear(pendingComponents, 0, ComponentCount);
        return r;
    }

    /// <summary>
    /// Jak ConsumeReward, ale dodatkowo kopiuje składowe nagrody z tego kroku do 'components'
    /// (długość >= ComponentCount, kolejność = Component).
    /// </summary>
    public float ConsumeReward(float[] components)
    {
        if (components != null)
            System.Array.Copy(pendingComponents, components, ComponentCount);
        return ConsumeReward();
    }

    /// <summary>Dodaje nagrodę ręcznie (np. z własnego kodu eksperymentu).</summary>
    public void AddReward(float value, string reason)
    {
        AddReward(Component.Survival, value, reason);
    }

    public void AddReward(Component component, float value, string reason)
    {
        if (Mathf.Approximately(value, 0f)) return;

        pending += value;
        EpisodeReward += value;
        pendingComponents[(int)component] += value;
        episodeComponents[(int)component] += value;

        if (logRewards && reason != null)
            Debug.Log($"Reward {value:+0.00;-0.00}  ({reason})  suma epizodu: {EpisodeReward:0.00}");
    }

    /// <summary>Czyści liczniki (start epizodu).</summary>
    public void ResetTracker()
    {
        pending = 0f;
        EpisodeReward = 0f;
        System.Array.Clear(pendingComponents, 0, ComponentCount);
        System.Array.Clear(episodeComponents, 0, ComponentCount);
    }

    /// <summary>Wartość wagi o nazwie z WeightNames. Nieznana nazwa = NaN.</summary>
    public float GetWeight(string name)
    {
        switch (name)
        {
            case "kill_scale": return killRewardScale;
            case "damage_per_hp": return damagePenaltyPerHp;
            case "heal_per_hp": return healRewardPerHp;
            case "death_penalty": return deathPenalty;
            case "tier_upgrade": return tierUpgradeReward;
            case "tier_downgrade": return tierDowngradePenalty;
            case "survival_per_second": return survivalRewardPerSecond;
            case "hunter_hit_per_hp": return hunterHitRewardPerHp;
            case "hunter_kill_scale": return hunterKillScale;
            default: return float.NaN;
        }
    }

    /// <summary>Ustawia wagę o nazwie z WeightNames. Zwraca false dla nieznanej nazwy.</summary>
    public bool SetWeight(string name, float value)
    {
        switch (name)
        {
            case "kill_scale": killRewardScale = value; return true;
            case "damage_per_hp": damagePenaltyPerHp = value; return true;
            case "heal_per_hp": healRewardPerHp = value; return true;
            case "death_penalty": deathPenalty = value; return true;
            case "tier_upgrade": tierUpgradeReward = value; return true;
            case "tier_downgrade": tierDowngradePenalty = value; return true;
            case "survival_per_second": survivalRewardPerSecond = value; return true;
            case "hunter_hit_per_hp": hunterHitRewardPerHp = value; return true;
            case "hunter_kill_scale": hunterKillScale = value; return true;
            default: return false;
        }
    }

    /// <summary>Przywraca wagi z Inspectora (sprzed zmian z SetWeight).</summary>
    public void RestoreDefaultWeights()
    {
        if (defaultWeights == null) return;
        for (int i = 0; i < WeightNames.Length; i++)
            SetWeight(WeightNames[i], defaultWeights[i]);
    }

    // ---------- Zdarzenia gry ----------

    private void OnDamaged(float amount)
    {
        AddReward(Component.Damage, -amount * damagePenaltyPerHp, $"obrażenia {amount:0}");
    }

    private void OnHealed(float amount)
    {
        AddReward(Component.Heal, amount * healRewardPerHp, $"leczenie {amount:0}");
    }

    private void OnDied(Health h)
    {
        AddReward(Component.Death, -deathPenalty, "śmierć");
    }

    private void OnAsteroidKilled(Asteroid asteroid)
    {
        float reward = asteroid.Data != null ? asteroid.Data.reward : 1f;
        AddReward(Component.AsteroidKill, reward * killRewardScale, "zestrzelona asteroida");
    }

    private void OnHunterKilled(Hunter hunter)
    {
        float scale = hunterKillScale >= 0f ? hunterKillScale : killRewardScale;
        AddReward(Component.HunterKill, hunter.Reward * scale, "zestrzelony łowca");
    }

    private void OnHunterDamaged(Hunter hunter, float amount)
    {
        AddReward(Component.HunterHit, amount * hunterHitRewardPerHp, $"trafiony łowca {amount:0}");
    }

    private void OnWeaponPickedUp(WeaponData previous, WeaponData picked)
    {
        int delta = PlayerWeaponController.TierDelta(previous, picked);

        if (delta > 0)
            AddReward(Component.Weapon, delta * tierUpgradeReward, $"ulepszenie broni +{delta}");
        else if (delta < 0)
            AddReward(Component.Weapon, delta * tierDowngradePenalty, $"gorsza broń {delta}");
    }
}
