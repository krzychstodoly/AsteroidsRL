using System.Collections;
using UnityEngine;

/// <summary>
/// Zarządza epizodem: start, koniec (śmierć gracza albo limit czasu) i reset całego świata.
/// Learner (np. ML-Agents) może wyłączyć Auto Reset i sam wołać ResetEpisode().
/// </summary>
public class EpisodeManager : MonoBehaviour
{
    [Header("References (puste = znajdzie samo)")]
    [SerializeField] private PlayerController player;
    [SerializeField] private Health health;
    [SerializeField] private PlayerWeaponController weapons;
    [SerializeField] private RewardTracker rewardTracker;
    [SerializeField] private AsteroidSpawner asteroidSpawner;
    [SerializeField] private PickupSpawner pickupSpawner;
    [SerializeField] private CameraFlow cameraFollow;
    [SerializeField] private DifficultyDirector difficulty;
    [SerializeField] private HunterSpawner hunterSpawner;

    [Header("Episode")]
    [Tooltip("Limit czasu epizodu w sekundach gry (0 = bez limitu). Celem gry jest jak najdłuższe przeżycie.")]
    [SerializeField] private float maxEpisodeSeconds = 0f;
    [Tooltip("Po zakończeniu epizodu sam resetuje świat. Wyłącz, gdy resetem steruje learner.")]
    [SerializeField] private bool autoReset = true;
    [SerializeField] private float resetDelay = 0.5f;

    private Vector3 startPosition;
    private Quaternion startRotation;
    private Coroutine resetRoutine;

    public bool EpisodeActive { get; private set; }
    public float EpisodeTime { get; private set; }
    public int EpisodeIndex { get; private set; }
    public float LastEpisodeReward { get; private set; }
    /// <summary>Czas przeżycia w ostatnim zakończonym epizodzie.</summary>
    public float LastSurvivalTime { get; private set; }
    /// <summary>Najdłuższy czas przeżycia w tej sesji.</summary>
    public float BestSurvivalTime { get; private set; }
    /// <summary>Czy ostatni epizod skończył się śmiercią.</summary>
    public bool LastEpisodeDied { get; private set; }
    public float ResetDelay => resetDelay;
    public bool AutoReset => autoReset;

    /// <summary>Koniec epizodu: true = gracz zginął, false = limit czasu.</summary>
    public event System.Action<bool> EpisodeEnded;
    /// <summary>Świat został zresetowany i zaczął się nowy epizod.</summary>
    public event System.Action EpisodeStarted;

    private void Awake()
    {
        if (player == null) player = FindFirstObjectByType<PlayerController>();
        if (health == null && player != null) health = player.GetComponentInChildren<Health>();
        if (weapons == null && player != null) weapons = player.GetComponent<PlayerWeaponController>();
        if (rewardTracker == null) rewardTracker = FindFirstObjectByType<RewardTracker>();
        if (asteroidSpawner == null) asteroidSpawner = FindFirstObjectByType<AsteroidSpawner>();
        if (pickupSpawner == null) pickupSpawner = FindFirstObjectByType<PickupSpawner>();
        if (cameraFollow == null) cameraFollow = FindFirstObjectByType<CameraFlow>();
        if (difficulty == null) difficulty = FindFirstObjectByType<DifficultyDirector>();
        if (hunterSpawner == null) hunterSpawner = FindFirstObjectByType<HunterSpawner>();

        if (player != null)
        {
            startPosition = player.transform.position;
            startRotation = player.transform.rotation;
        }
    }

    private void OnEnable()
    {
        if (health != null) health.Died += OnPlayerDied;
    }

    private void OnDisable()
    {
        if (health != null) health.Died -= OnPlayerDied;
    }

    private void Start()
    {
        // Pierwszy epizod startuje bez resetu świata (spawnery zrobiły już prewarm)
        EpisodeActive = true;
        EpisodeIndex = 1;
        EpisodeTime = 0f;
    }

    private void Update()
    {
        if (!EpisodeActive) return;

        EpisodeTime += Time.deltaTime;

        if (maxEpisodeSeconds > 0f && EpisodeTime >= maxEpisodeSeconds)
            EndEpisode(false);
    }

    /// <summary>Limit czasu epizodu w sekundach gry (0 = bez limitu).</summary>
    public float MaxEpisodeSeconds => maxEpisodeSeconds;

    /// <summary>Włącza/wyłącza automatyczny reset po końcu epizodu (most Pythona wyłącza go i resetuje sam).</summary>
    public void SetAutoReset(bool value)
    {
        autoReset = value;
    }

    /// <summary>Resetuje cały świat i zaczyna nowy epizod.</summary>
    public void ResetEpisode()
    {
        if (resetRoutine != null)
        {
            StopCoroutine(resetRoutine);
            resetRoutine = null;
        }

        if (player != null)
        {
            player.transform.SetPositionAndRotation(startPosition, startRotation);
            player.ResetState();
        }

        if (health != null) health.ResetHealth();
        // pociski z poprzedniego epizodu nie mogą trafiać w nowym
        Projectile.ReleaseAll();
        if (weapons != null) weapons.ResetToStartingWeapon();

        // kamera najpierw: spawnery liczą pozycje względem widoku kamery
        if (cameraFollow != null) cameraFollow.SnapToTarget();
        if (rewardTracker != null) rewardTracker.ResetTracker();
        if (difficulty != null) difficulty.ResetDirector();
        if (asteroidSpawner != null) asteroidSpawner.ResetSpawner();
        if (hunterSpawner != null) hunterSpawner.ResetSpawner();
        if (pickupSpawner != null) pickupSpawner.ResetSpawner();

        EpisodeTime = 0f;
        EpisodeIndex++;
        EpisodeActive = true;

        EpisodeStarted?.Invoke();
    }

    private void OnPlayerDied(Health h)
    {
        EndEpisode(true);
    }

    private void EndEpisode(bool died)
    {
        if (!EpisodeActive) return;

        EpisodeActive = false;
        LastEpisodeReward = rewardTracker != null ? rewardTracker.EpisodeReward : 0f;
        LastSurvivalTime = EpisodeTime;
        LastEpisodeDied = died;
        BestSurvivalTime = Mathf.Max(BestSurvivalTime, EpisodeTime);
        if (difficulty != null) difficulty.Pause();

        EpisodeEnded?.Invoke(died);

        if (autoReset)
            resetRoutine = StartCoroutine(ResetAfterDelay());
    }

    private IEnumerator ResetAfterDelay()
    {
        yield return new WaitForSeconds(resetDelay);
        resetRoutine = null;
        ResetEpisode();
    }
}