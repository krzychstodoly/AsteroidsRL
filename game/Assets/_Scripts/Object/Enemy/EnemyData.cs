using UnityEngine;

[CreateAssetMenu(fileName = "NewEnemyData", menuName = "Enemies/Enemy Data")]
public class EnemyData : ScriptableObject
{
    [Header("General")]
    public string displayName = "Asteroid";

    [Header("Stats")]
    public float maxHealth = 15f;
    [Tooltip("Obrażenia zadawane graczowi przy zderzeniu.")]
    public float contactDamage = 20f;
    [Tooltip("Skala obiektu (rozmiar asteroidy).")]
    public float scale = 1f;

    [Header("Movement")]
    public float speedMin = 1.5f;
    public float speedMax = 3.5f;
    [Tooltip("Prędkość obrotu w stopniach/s (losowana z zakresu, może być ujemna).")]
    public float spinMin = -60f;
    public float spinMax = 60f;

    [Header("Visuals")]
    [Tooltip("Losowy sprite z tej listy (np. 5 kształtów asteroid).")]
    public Sprite[] sprites;
    [Tooltip("Efekt zniszczenia (particle z Stop Action = Destroy).")]
    public GameObject deathEffectPrefab;

    [Header("Splitting (po zestrzeleniu)")]
    [Tooltip("Czym się rozpada. Puste = znika bez śladu.")]
    public EnemyData splitInto;
    public int splitCount = 2;
    [Tooltip("Prędkość kawałków = prędkość rodzica x ta wartość.")]
    public float splitSpeedMultiplier = 1.3f;
    [Tooltip("Kawałki rozchodzą się w zakresie +/- tyle stopni od toru rodzica.")]
    public float splitSpreadDegrees = 35f;
    [Tooltip("Siła rozerwania: dodatkowa prędkość wyrzutu kawałków na boki (wygasa do normalnej prędkości).")]
    public float splitBurstSpeed = 4f;
    [Tooltip("Czas rozerwania w sekundach (wyrzut, kurczenie do własnego rozmiaru i karencja na kolizję).")]
    public float splitBurstDuration = 0.4f;

    [Header("Shooting (szansę na strzelca ustala DifficultyDirector)")]
    [Tooltip("Czy ten typ asteroidy może zostać strzelcem.")]
    public bool canShoot = false;
    [Tooltip("Odstęp między salwami w sekundach (przed mnożnikiem trudności).")]
    public float fireIntervalMin = 3f;
    public float fireIntervalMax = 4.5f;
    [Tooltip("Ile pocisków w jednej salwie (wachlarz).")]
    [Min(1)] public int shotsPerVolley = 1;
    [Tooltip("Rozrzut wachlarza salwy w stopniach (łącznie).")]
    public float volleySpreadDegrees = 0f;
    [Tooltip("Wyprzedzanie ruchu gracza przy celowaniu (0 = w obecną pozycję, 1 = w punkt przechwycenia).")]
    [Range(0f, 1f)] public float leadFactor = 1f;
    [Tooltip("Losowy błąd celowania +/- stopni.")]
    public float aimErrorDegrees = 6f;
    public float projectileSpeed = 1.4f;
    public float projectileDamage = 8f;
    public float projectileLifetime = 4f;
    [Tooltip("Czas sygnalizacji przed strzałem (asteroida rozbłyska).")]
    public float chargeTime = 0.45f;
    [Tooltip("Kolor asteroidy-strzelca (żeby było widać, że strzela).")]
    public Color shooterTint = new Color(1f, 0.55f, 0.75f, 1f);
    [Tooltip("Kolor rozbłysku tuż przed strzałem.")]
    public Color chargeTint = new Color(1f, 0.2f, 1f, 1f);
    [Tooltip("Dodatkowa nagroda RL za zestrzelenie strzelca.")]
    public float shooterBonusReward = 1f;

    [Header("Reward (RL)")]
    [Tooltip("Nagroda za zestrzelenie (do wykorzystania w uczeniu).")]
    public float reward = 1f;

#if UNITY_EDITOR
    private void OnValidate()
    {
        maxHealth = Mathf.Max(1f, maxHealth);
        scale = Mathf.Max(0.05f, scale);
        speedMin = Mathf.Max(0f, speedMin);
        speedMax = Mathf.Max(speedMin, speedMax);
        spinMax = Mathf.Max(spinMin, spinMax);
        splitCount = Mathf.Max(0, splitCount);
        fireIntervalMin = Mathf.Max(0.2f, fireIntervalMin);
        fireIntervalMax = Mathf.Max(fireIntervalMin, fireIntervalMax);
        shotsPerVolley = Mathf.Max(1, shotsPerVolley);
        projectileSpeed = Mathf.Max(0.1f, projectileSpeed);
        projectileLifetime = Mathf.Max(0.1f, projectileLifetime);
        chargeTime = Mathf.Max(0f, chargeTime);
    }
#endif
}