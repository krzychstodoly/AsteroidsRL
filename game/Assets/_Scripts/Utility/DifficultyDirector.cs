using UnityEngine;

/// <summary>
/// Jedno źródło trudności gry. Wszystkie wartości zależą od czasu przeżycia w epizodzie (sekundy).
/// Krzywe są przedłużane liniowo za ostatnim kluczem, więc trudność rośnie bez końca
/// i każda broń w końcu przestaje wystarczać - celem gry jest jak najdłuższe przeżycie.
///
/// Zasada balansu: Single Blaster (~35 DPS) wystarcza na pierwszą minutę,
/// Double (~80 DPS) na ok. 2 minuty, a 3 minuty wymagają co najmniej Triple/Quad.
/// </summary>
public class DifficultyDirector : MonoBehaviour
{
    [Header("Asteroids (X = sekundy od startu epizodu)")]
    [Tooltip("Mnożnik HP asteroid w chwili spawnu.")]
    [SerializeField] private AnimationCurve asteroidHealth = new AnimationCurve(
        new Keyframe(0f, 1f), new Keyframe(60f, 1.6f), new Keyframe(120f, 2.8f),
        new Keyframe(180f, 4.2f), new Keyframe(240f, 6f), new Keyframe(360f, 10f));

    [Tooltip("Mnożnik prędkości asteroid.")]
    [SerializeField] private AnimationCurve asteroidSpeed = new AnimationCurve(
        new Keyframe(0f, 1f), new Keyframe(120f, 1.25f), new Keyframe(240f, 1.5f), new Keyframe(360f, 1.65f));

    [Tooltip("Mnożnik obrażeń przy zderzeniu z asteroidą.")]
    [SerializeField] private AnimationCurve contactDamage = new AnimationCurve(
        new Keyframe(0f, 1f), new Keyframe(180f, 1.5f), new Keyframe(360f, 2f));

    [Header("Shooting asteroids")]
    [Tooltip("Szansa, że nowa asteroida (która może strzelać, EnemyData.canShoot) będzie strzelcem.")]
    [SerializeField] private AnimationCurve shooterChance = new AnimationCurve(
        new Keyframe(0f, 0f), new Keyframe(20f, 0f), new Keyframe(60f, 0.25f),
        new Keyframe(120f, 0.45f), new Keyframe(180f, 0.6f), new Keyframe(300f, 0.75f));

    [Tooltip("Mnożnik szybkostrzelności asteroid (większy = częściej).")]
    [SerializeField] private AnimationCurve fireRate = new AnimationCurve(
        new Keyframe(0f, 1f), new Keyframe(120f, 1.5f), new Keyframe(240f, 2.1f), new Keyframe(360f, 2.6f));

    [Tooltip("Mnożnik obrażeń pocisków asteroid.")]
    [SerializeField] private AnimationCurve projectileDamage = new AnimationCurve(
        new Keyframe(0f, 1f), new Keyframe(180f, 1.5f), new Keyframe(360f, 2f));

    [Tooltip("Mnożnik prędkości pocisków asteroid.")]
    [SerializeField] private AnimationCurve projectileSpeed = new AnimationCurve(
        new Keyframe(0f, 1f), new Keyframe(180f, 1.25f), new Keyframe(360f, 1.4f));

    [Header("Extrapolation")]
    [Tooltip("Za ostatnim kluczem krzywej wartość rośnie liniowo z nachyleniem ostatniego odcinka.")]
    [SerializeField] private bool extrapolate = true;

    [Header("Stages (HUD / obserwacje)")]
    [Tooltip("Co ile sekund rośnie numer etapu pokazywany w HUD.")]
    [SerializeField] private float secondsPerStage = 30f;

    /// <summary>Czas od startu epizodu (sekundy gry).</summary>
    public float Elapsed { get; private set; }

    /// <summary>Numer etapu trudności, od 1.</summary>
    public int Stage => 1 + Mathf.FloorToInt(Elapsed / Mathf.Max(1f, secondsPerStage));

    public float AsteroidHealthMultiplier => Eval(asteroidHealth);
    public float AsteroidSpeedMultiplier => Eval(asteroidSpeed);
    public float ContactDamageMultiplier => Eval(contactDamage);
    public float ShooterChance => Mathf.Clamp01(Eval(shooterChance));
    public float FireRateMultiplier => Mathf.Max(0.05f, Eval(fireRate));
    public float ProjectileDamageMultiplier => Eval(projectileDamage);
    public float ProjectileSpeedMultiplier => Eval(projectileSpeed);

    private bool running = true;

    private void Update()
    {
        if (running)
            Elapsed += Time.deltaTime;
    }

    /// <summary>Zeruje zegar trudności (start nowego epizodu).</summary>
    public void ResetDirector()
    {
        Elapsed = 0f;
        running = true;
    }

    /// <summary>Zatrzymuje zegar (np. po śmierci gracza, zanim nastąpi reset).</summary>
    public void Pause()
    {
        running = false;
    }

    private float Eval(AnimationCurve curve)
    {
        if (curve == null || curve.length == 0) return 1f;

        Keyframe last = curve[curve.length - 1];
        if (!extrapolate || curve.length < 2 || Elapsed <= last.time)
            return curve.Evaluate(Elapsed);

        Keyframe prev = curve[curve.length - 2];
        float span = last.time - prev.time;
        float slope = span > 0.0001f ? (last.value - prev.value) / span : 0f;
        return last.value + slope * (Elapsed - last.time);
    }

#if UNITY_EDITOR
    private void OnValidate()
    {
        secondsPerStage = Mathf.Max(1f, secondsPerStage);
    }
#endif
}
