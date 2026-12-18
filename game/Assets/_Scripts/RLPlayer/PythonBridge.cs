using System;
using System.Collections.Generic;
using System.IO;
using System.Net;
using System.Net.Sockets;
using System.Text;
using UnityEngine;

/// <summary>
/// Most Unity &lt;-&gt; Python (serwer TCP na localhost).
///
/// Protokół: każda wiadomość = 4 bajty długości (uint32, little-endian) + JSON w UTF-8.
/// Python wysyła komendy, Unity zawsze odpowiada dokładnie jedną wiadomością:
///   {"cmd":"hello", "config":{...}}               -> {"type":"hello", opis obserwacji/akcji/nagrody}
///   {"cmd":"reset", "seed":int|null, "options":{}} -> {"type":"step", obs, reward=0, terminated, truncated, info}
///   {"cmd":"step",  "action":[turn, thrust, shoot]}-> {"type":"step", obs, reward, terminated, truncated, info}
///   {"cmd":"close"}                                -> {"type":"bye"} i rozłączenie
/// Błąd komendy -> {"type":"error", "message":...}.
///
/// Symulacja jest krokowa (lockstep): po połączeniu gra liczy dokładnie 'frame_skip' klatek o stałym
/// czasie 'dt' na jedną akcję, a potem czeka (blokująco) na kolejną komendę. Dzięki temu wynik
/// nie zależy od szybkości komputera ani Pythona, a przy tym samym ziarnie i akcjach epizod się powtarza.
/// Bez połączonego klienta gra działa normalnie (człowiek / inny mózg).
/// </summary>
[DefaultExecutionOrder(-1000)]
public class PythonBridge : MonoBehaviour
{
    public const int ProtocolVersion = 1;

    [Header("Connection")]
    [SerializeField] private bool listenOnStart = true;
    [Tooltip("Port TCP (nadpisywany argumentem wiersza poleceń -rlPort N).")]
    [SerializeField] private int port = 5005;
    [Tooltip("Po tylu sekundach bez komendy od Pythona most się rozłącza i oddaje sterowanie.")]
    [SerializeField] private float readTimeoutSeconds = 120f;

    [Header("Defaults (Python może je zmienić w 'hello')")]
    [Tooltip("Czas jednej klatki symulacji w sekundach gry.")]
    [SerializeField] private float dt = 0.02f;
    [Tooltip("Ile klatek trwa jedna akcja agenta.")]
    [SerializeField] private int frameSkip = 4;
    [Tooltip("Limit długości epizodu w sekundach gry (truncation). 0 = brak.")]
    [SerializeField] private float maxEpisodeSeconds = 300f;

    [Header("References (puste = znajdzie samo)")]
    [SerializeField] private EpisodeManager episode;
    [SerializeField] private ObservationCollector observations;
    [SerializeField] private RewardTracker rewards;
    [SerializeField] private ShipInput shipInput;
    [SerializeField] private PythonBrain pythonBrain;
    [SerializeField] private PlayerWeaponController weapons;
    [SerializeField] private Health playerHealth;
    [SerializeField] private AsteroidSpawner asteroidSpawner;
    [SerializeField] private PickupSpawner pickupSpawner;
    [SerializeField] private HunterSpawner hunterSpawner;
    [SerializeField] private DifficultyDirector difficulty;

    [Header("Debug")]
    [SerializeField] private bool logTraffic = false;

    // ---------- Połączenie ----------
    private TcpListener listener;
    private TcpClient client;
    private NetworkStream stream;
    private readonly byte[] header = new byte[4];
    private readonly JsonWriter json = new JsonWriter();

    // ---------- Stan kroku ----------
    private bool stepInProgress;
    private int framesLeft;
    private bool episodeDone;
    private int episodeSteps;
    private float episodeMaxSeconds;
    private int totalFrames;
    private bool sendRawState;
    private bool helloRawState;
    private string autopilot;
    private ScriptedBrain autopilotBrain;
    private readonly float[] stepComponents = new float[RewardTracker.ComponentCount];
    private readonly float[] lastAction = new float[3];

    // ---------- Statystyki epizodu ----------
    private int killsAsteroids, killsHunters, rammed, hitsTaken;
    private int pickupsHealth, pickupsWeapon, weaponUpgrades, weaponDowngrades;
    private float damageTaken;
    private int huntersSpawned;
    private float hunterDamageDealt;
    private int shotsAtEpisodeStart;

    // ---------- Zapamiętane ustawienia gry (przywracane po rozłączeniu) ----------
    private bool savedValid;
    private MonoBehaviour savedBrain;
    private bool savedAutoReset;
    private float savedCaptureDt, savedFixedDt, savedTimeScale;
    private int savedTargetFps, savedVSync;
    private bool savedRunInBackground;

    public bool IsConnected => client != null;
    public int Port => port;

    // =====================================================================
    // Cykl życia
    // =====================================================================

    private void Awake()
    {
        ResolveReferences();
        ParseCommandLine();
    }

    private void ResolveReferences()
    {
        if (episode == null) episode = FindFirstObjectByType<EpisodeManager>();
        if (observations == null) observations = FindFirstObjectByType<ObservationCollector>();
        if (rewards == null) rewards = FindFirstObjectByType<RewardTracker>();
        if (shipInput == null) shipInput = FindFirstObjectByType<ShipInput>();
        if (pythonBrain == null) pythonBrain = GetComponent<PythonBrain>();
        if (pythonBrain == null) pythonBrain = gameObject.AddComponent<PythonBrain>();
        if (weapons == null) weapons = FindFirstObjectByType<PlayerWeaponController>();
        if (playerHealth == null && shipInput != null) playerHealth = shipInput.GetComponentInChildren<Health>();
        if (asteroidSpawner == null) asteroidSpawner = FindFirstObjectByType<AsteroidSpawner>();
        if (pickupSpawner == null) pickupSpawner = FindFirstObjectByType<PickupSpawner>();
        if (hunterSpawner == null) hunterSpawner = FindFirstObjectByType<HunterSpawner>();
        if (difficulty == null) difficulty = FindFirstObjectByType<DifficultyDirector>();
    }

    private void ParseCommandLine()
    {
        string[] args = Environment.GetCommandLineArgs();
        for (int i = 0; i < args.Length; i++)
        {
            if (args[i] == "-rlPort" && i + 1 < args.Length && int.TryParse(args[i + 1], out int p))
                port = p;
            else if (args[i] == "-rlDisable")
                listenOnStart = false;
        }
    }

    private void OnEnable()
    {
        if (asteroidSpawner != null)
        {
            asteroidSpawner.AsteroidKilled += OnAsteroidKilled;
            asteroidSpawner.AsteroidRammed += OnAsteroidRammed;
        }
        if (hunterSpawner != null) hunterSpawner.HunterKilled += OnHunterKilled;
        if (hunterSpawner != null) hunterSpawner.HunterSpawned += OnHunterSpawned;
        if (hunterSpawner != null) hunterSpawner.HunterDamaged += OnHunterDamaged;
        if (playerHealth != null) playerHealth.Damaged += OnDamaged;
        if (weapons != null) weapons.WeaponPickedUp += OnWeaponPickedUp;
        PickupBase.Collected += OnPickupCollected;
    }

    private void OnDisable()
    {
        if (asteroidSpawner != null)
        {
            asteroidSpawner.AsteroidKilled -= OnAsteroidKilled;
            asteroidSpawner.AsteroidRammed -= OnAsteroidRammed;
        }
        if (hunterSpawner != null) hunterSpawner.HunterKilled -= OnHunterKilled;
        if (hunterSpawner != null) hunterSpawner.HunterSpawned -= OnHunterSpawned;
        if (hunterSpawner != null) hunterSpawner.HunterDamaged -= OnHunterDamaged;
        if (playerHealth != null) playerHealth.Damaged -= OnDamaged;
        if (weapons != null) weapons.WeaponPickedUp -= OnWeaponPickedUp;
        PickupBase.Collected -= OnPickupCollected;
    }

    private void Start()
    {
        if (listenOnStart) StartListening();
    }

    private void OnDestroy()
    {
        Disconnect("bridge destroyed");
        StopListening();
    }

    private void OnApplicationQuit()
    {
        Disconnect("application quit");
        StopListening();
    }

    // =====================================================================
    // Pętla główna
    // =====================================================================

    private void Update()
    {
        if (client == null)
        {
            // W klatce połączenia deltaTime jest jeszcze 'realny' (nie stały dt) - komendy obsługujemy
            // od następnej klatki, żeby każdy epizod startował w identycznych warunkach.
            TryAccept();
            return;
        }

        totalFrames++;

        if (stepInProgress)
        {
            bool ended = IsEpisodeOver(out _, out _);
            if (framesLeft > 0 && !ended)
            {
                framesLeft--;
                return;
            }

            stepInProgress = false;
            SendStepResult();
        }

        // Stały krok czasu działa dopiero po kilku klatkach od ustawienia (zwłaszcza w edytorze).
        // Dopóki deltaTime != dt, nie przyjmujemy komend - inaczej reset dostałby 'dłuższą' klatkę
        // i pierwszy epizod różniłby się od kolejnych przy tym samym ziarnie.
        if (Mathf.Abs(Time.deltaTime - dt) > 1e-5f)
        {
            ApplyTiming();
            return;
        }

        // Czekamy (blokująco) na komendy aż przyjdzie 'step' (albo rozłączenie).
        ServeCommands();

        if (stepInProgress)
            framesLeft--; // bieżąca klatka jest pierwszą klatką kroku
    }

    private void ServeCommands()
    {
        while (client != null)
        {
            string msg = Receive();
            if (msg == null) return; // rozłączono

            Dictionary<string, object> cmd;
            try
            {
                cmd = MiniJson.Parse(msg) as Dictionary<string, object>;
                if (cmd == null) throw new FormatException("Komenda musi być obiektem JSON.");
            }
            catch (Exception e)
            {
                SendError("Niepoprawny JSON: " + e.Message);
                continue;
            }

            string name = MiniJson.GetString(cmd, "cmd", "");
            try
            {
                switch (name)
                {
                    case "hello":
                        float oldDt = dt;
                        HandleHello(cmd);
                        // nowy dt zacznie obowiązywać od kolejnych klatek - kolejne komendy obsłużymy wtedy
                        if (!Mathf.Approximately(oldDt, dt)) return;
                        break;
                    case "reset":
                        HandleReset(cmd);
                        break;
                    case "step":
                        if (HandleStep(cmd)) return; // symulacja rusza
                        break;
                    case "close":
                        BeginMessage("bye");
                        EndMessageAndSend();
                        Disconnect("close requested");
                        return;
                    default:
                        SendError($"Nieznana komenda '{name}'.");
                        break;
                }
            }
            catch (ArgumentException e)
            {
                // błędne parametry od Pythona - to nie awaria gry
                Debug.LogWarning($"PythonBridge: odrzucono '{name}': {e.Message}", this);
                SendError(e.Message);
            }
            catch (Exception e)
            {
                Debug.LogException(e, this);
                SendError($"Błąd komendy '{name}': {e.Message}");
            }
        }
    }

    // =====================================================================
    // Komendy
    // =====================================================================

    private void HandleHello(Dictionary<string, object> cmd)
    {
        var cfg = MiniJson.GetObject(cmd, "config");
        if (cfg != null)
        {
            dt = Mathf.Clamp((float)MiniJson.GetNumber(cfg, "dt", dt), 0.001f, 0.1f);
            frameSkip = Mathf.Clamp((int)MiniJson.GetNumber(cfg, "frame_skip", frameSkip), 1, 100);
            maxEpisodeSeconds = Mathf.Max(0f, (float)MiniJson.GetNumber(cfg, "max_episode_seconds", maxEpisodeSeconds));
            sendRawState = helloRawState = MiniJson.GetBool(cfg, "raw_state", helloRawState);

            if (observations != null)
            {
                observations.Configure(
                    (int)MiniJson.GetNumber(cfg, "max_asteroids", -1),
                    (int)MiniJson.GetNumber(cfg, "max_enemy_projectiles", -1),
                    (int)MiniJson.GetNumber(cfg, "max_hunters", -1),
                    (int)MiniJson.GetNumber(cfg, "max_pickups", -1),
                    (float)MiniJson.GetNumber(cfg, "sensor_range", -1));
            }
            ApplyTiming();
        }

        var names = new List<string>();
        var low = new List<float>();
        var high = new List<float>();
        if (observations != null) observations.Describe(names, low, high);

        BeginMessage("hello");
        json.Field("protocol", ProtocolVersion);
        json.Field("unity_version", Application.unityVersion);
        json.Field("game_version", Application.version);
        json.Field("obs_size", names.Count);
        json.Key("obs_names").Array(names.ToArray());
        json.Key("obs_low").Array(low.ToArray(), low.Count);
        json.Key("obs_high").Array(high.ToArray(), high.Count);

        json.Key("slots").BeginObject();
        if (observations != null)
        {
            json.Field("self", ObservationCollector.SelfSize);
            json.Field("asteroids", observations.MaxAsteroids);
            json.Field("asteroid_features", ObservationCollector.AsteroidSlotSize);
            json.Field("enemy_projectiles", observations.MaxProjectiles);
            json.Field("enemy_projectile_features", ObservationCollector.ProjectileSlotSize);
            json.Field("hunters", observations.MaxHunters);
            json.Field("hunter_features", ObservationCollector.HunterSlotSize);
            json.Field("pickups", observations.MaxPickups);
            json.Field("pickup_features", ObservationCollector.PickupSlotSize);
            json.Field("sensor_range", observations.SensorRange);
            json.Field("velocity_scale", observations.VelocityScale);
        }
        json.EndObject();

        json.Key("action").BeginObject();
        json.Field("format", "[turn, thrust, shoot]");
        json.Field("turn", "-1..1  (-1 = w lewo / CCW, +1 = w prawo / CW)");
        json.Field("thrust", "-1..1  (+1 = ciąg, -1 = hamulec, 0 = dryf)");
        json.Field("shoot", "0/1    (>0.5 = strzał, gdy broń gotowa)");
        json.EndObject();

        json.Key("reward_components").Array(RewardTracker.ComponentNames);
        WriteRewardWeights();

        json.Key("config").BeginObject();
        json.Field("dt", dt);
        json.Field("frame_skip", frameSkip);
        json.Field("step_seconds", dt * frameSkip);
        json.Field("max_episode_seconds", maxEpisodeSeconds);
        json.Field("raw_state", sendRawState);
        json.Field("port", port);
        json.EndObject();

        EndMessageAndSend();
    }

    private void HandleReset(Dictionary<string, object> cmd)
    {
        ApplyTiming();

        // ---- ziarno ----
        int? seed = null;
        if (MiniJson.TryGet(cmd, "seed", out object s) && s is double sd)
            seed = (int)(long)sd;
        ApplySeed(seed);

        // ---- opcje epizodu ----
        var opts = MiniJson.GetObject(cmd, "options");
        if (rewards != null)
        {
            rewards.RestoreDefaultWeights();
            var weights = MiniJson.GetObject(opts, "reward_weights");
            if (weights != null)
            {
                foreach (var kv in weights)
                {
                    if (!(kv.Value is double v) || !rewards.SetWeight(kv.Key, (float)v))
                        throw new ArgumentException($"Nieznana waga nagrody '{kv.Key}'. Dostępne: {string.Join(", ", RewardTracker.WeightNames)}");
                }
            }
        }
        // limit z opcji dotyczy tylko tego epizodu; bez opcji = wartość z 'hello'/Inspectora
        episodeMaxSeconds = Mathf.Max(0f, (float)MiniJson.GetNumber(opts, "max_episode_seconds", maxEpisodeSeconds));
        SetAutopilot(MiniJson.GetString(opts, "autopilot", null));
        // pełny stan świata tylko dla tego epizodu (np. nagrywanie replayu co N-ty epizod)
        sendRawState = MiniJson.GetBool(opts, "raw_state", helloRawState);
        // łowcy na ten epizod (np. curriculum: wcześniej i słabsi); brak opcji = wartości z Inspectora
        if (hunterSpawner != null)
            hunterSpawner.SetEpisodeOverrides((float)MiniJson.GetNumber(opts, "hunter_first_spawn", double.NaN),
                                              (float)MiniJson.GetNumber(opts, "hunter_health_scale", double.NaN));

        // ---- reset świata ----
        if (episode != null) episode.ResetEpisode();
        if (rewards != null) rewards.ConsumeReward();
        pythonBrain.Clear();
        System.Array.Clear(lastAction, 0, lastAction.Length);

        ResetStats();
        episodeDone = false;
        episodeSteps = 0;
        stepInProgress = false;

        // opcjonalny napis na ekranie (np. "REPLAY / epoka 200") - czysto wizualny
        var announce = MiniJson.GetObject(opts, "announce");
        if (announce != null)
        {
            var announcer = FindAnyObjectByType<PickupAnnouncer>();
            if (announcer != null)
                announcer.Announce(MiniJson.GetString(announce, "title", ""), MiniJson.GetString(announce, "subtitle", ""));
        }

        SendStepResult();
    }

    /// <summary>Zwraca true, jeśli krok wystartował (symulacja ma ruszyć).</summary>
    private bool HandleStep(Dictionary<string, object> cmd)
    {
        if (episodeDone)
        {
            SendError("Epizod się zakończył - wyślij 'reset' przed kolejnym 'step'.");
            return false;
        }

        if (!MiniJson.TryGet(cmd, "action", out object a) || !(a is List<object> list) || list.Count != 3)
        {
            SendError("Akcja musi mieć postać [turn, thrust, shoot].");
            return false;
        }

        float turn = ToFloat(list[0]);
        float thrust = ToFloat(list[1]);
        float shoot = ToFloat(list[2]);
        if (float.IsNaN(turn) || float.IsNaN(thrust) || float.IsNaN(shoot))
        {
            SendError("Elementy akcji muszą być liczbami.");
            return false;
        }

        lastAction[0] = Mathf.Clamp(turn, -1f, 1f);
        lastAction[1] = Mathf.Clamp(thrust, -1f, 1f);
        lastAction[2] = shoot > 0.5f ? 1f : 0f;
        pythonBrain.SetAction(lastAction[0], lastAction[1], lastAction[2] > 0.5f);

        framesLeft = frameSkip;
        stepInProgress = true;
        episodeSteps++;
        return true;
    }

    private static float ToFloat(object o)
    {
        if (o is double d) return (float)d;
        if (o is bool b) return b ? 1f : 0f;
        return float.NaN;
    }

    // =====================================================================
    // Wynik kroku
    // =====================================================================

    private bool IsEpisodeOver(out bool terminated, out bool truncated)
    {
        terminated = (episode != null && !episode.EpisodeActive) || (playerHealth != null && playerHealth.IsDead);
        // porównanie z połową klatki zapasu, żeby float nie przesunął końca o jeden krok
        truncated = !terminated && episodeMaxSeconds > 0f && episode != null
                    && episode.EpisodeTime >= episodeMaxSeconds - dt * 0.5f;
        return terminated || truncated;
    }

    private void SendStepResult()
    {
        IsEpisodeOver(out bool terminated, out bool truncated);
        episodeDone = terminated || truncated;

        float reward = rewards != null ? rewards.ConsumeReward(stepComponents) : 0f;
        float[] obs = observations != null ? observations.Collect() : new float[0];

        BeginMessage("step");
        json.Key("obs").Array(obs, obs.Length);
        json.Field("reward", reward);
        json.Field("terminated", terminated);
        json.Field("truncated", truncated);
        WriteInfo(terminated);
        if (sendRawState && observations != null)
        {
            json.Key("state");
            observations.WriteRawState(json);
        }
        EndMessageAndSend();
    }

    private void WriteInfo(bool died)
    {
        Weapon w = weapons != null ? weapons.CurrentWeapon : null;

        json.Key("info").BeginObject();
        // tylko wartości zależne od epizodu (bez globalnych liczników) - info też jest deterministyczne
        json.Field("episode_time", episode != null ? episode.EpisodeTime : 0f);
        json.Field("episode_steps", episodeSteps);
        json.Field("max_episode_seconds", episodeMaxSeconds);
        json.Field("died", died);
        json.Field("episode_return", rewards != null ? rewards.EpisodeReward : 0f);
        json.Field("hp", playerHealth != null ? playerHealth.Current : 0f);
        json.Field("hp_max", playerHealth != null ? playerHealth.Max : 0f);
        json.Field("weapon", w != null && w.Data != null ? w.Data.displayName : null);
        json.Field("weapon_tier", weapons != null ? weapons.CurrentTier : 0);
        json.Field("difficulty_stage", difficulty != null ? difficulty.Stage : 0);
        json.Field("kills_asteroids", killsAsteroids);
        json.Field("kills_hunters", killsHunters);
        json.Field("hunters_spawned", huntersSpawned);
        json.Field("hunter_damage_dealt", hunterDamageDealt);
        json.Field("asteroids_rammed", rammed);
        json.Field("hits_taken", hitsTaken);
        json.Field("damage_taken", damageTaken);
        json.Field("pickups_health", pickupsHealth);
        json.Field("pickups_weapon", pickupsWeapon);
        json.Field("weapon_upgrades", weaponUpgrades);
        json.Field("weapon_downgrades", weaponDowngrades);
        json.Field("shots_fired", weapons != null ? weapons.ShotsFired - shotsAtEpisodeStart : 0);
        json.Field("n_asteroids", asteroidSpawner != null ? asteroidSpawner.ActiveCount : 0);
        json.Field("n_enemy_projectiles", asteroidSpawner != null ? asteroidSpawner.ActiveEnemyProjectiles.Count : 0);
        json.Field("n_hunters", hunterSpawner != null ? CountAlive(hunterSpawner.ActiveHunters) : 0);
        json.Field("n_pickups", pickupSpawner != null ? pickupSpawner.ActiveCount : 0);

        // akcja faktycznie użyta przez statek w ostatniej klatce (przy autopilocie = akcja heurystyki)
        json.Key("action_applied").BeginArray();
        if (shipInput != null)
            json.Value(shipInput.Move.x).Value(shipInput.Move.y).Value(shipInput.ShootHeld ? 1f : 0f);
        json.EndArray();
        json.Field("autopilot", autopilot);

        json.Key("reward_components").BeginObject();
        for (int i = 0; i < RewardTracker.ComponentCount; i++)
            json.Field(RewardTracker.ComponentNames[i], stepComponents[i]);
        json.EndObject();

        json.Key("episode_reward_components").BeginObject();
        if (rewards != null)
            for (int i = 0; i < RewardTracker.ComponentCount; i++)
                json.Field(RewardTracker.ComponentNames[i], rewards.EpisodeComponents[i]);
        json.EndObject();

        json.EndObject();
    }

    private static int CountAlive(IReadOnlyList<Hunter> list)
    {
        int n = 0;
        for (int i = 0; i < list.Count; i++) if (list[i] != null) n++;
        return n;
    }

    private void WriteRewardWeights()
    {
        json.Key("reward_weights").BeginObject();
        if (rewards != null)
            foreach (string n in RewardTracker.WeightNames)
                json.Field(n, rewards.GetWeight(n));
        json.EndObject();
    }

    // =====================================================================
    // Konfiguracja gry
    // =====================================================================

    private void ApplyTiming()
    {
        if (client == null) return;
        Time.timeScale = 1f;
        Time.captureDeltaTime = dt;
        Time.fixedDeltaTime = dt;
    }

    private void ApplySeed(int? seed)
    {
        int baseSeed = seed ?? Environment.TickCount;
        UnityEngine.Random.InitState(baseSeed);
        if (asteroidSpawner != null) asteroidSpawner.SetSeed(seed.HasValue ? baseSeed : (int?)null);
        if (pickupSpawner != null) pickupSpawner.SetSeed(seed.HasValue ? unchecked(baseSeed * 7919 + 17) : (int?)null);
    }

    private void SetAutopilot(string strategyName)
    {
        autopilot = null;
        if (shipInput == null) return;

        if (string.IsNullOrEmpty(strategyName))
        {
            shipInput.SetBrain(pythonBrain);
            return;
        }

        if (!Enum.TryParse(strategyName, true, out ScriptedBrain.Strategy strategy))
            throw new ArgumentException($"Nieznana strategia autopilota '{strategyName}'. Dostępne: {string.Join(", ", Enum.GetNames(typeof(ScriptedBrain.Strategy)))}");

        if (autopilotBrain == null)
        {
            // ScriptedBrain musi siedzieć na obiekcie gracza (czyta jego PlayerController/Health)
            GameObject ship = shipInput.gameObject;
            autopilotBrain = ship.GetComponent<ScriptedBrain>();
            if (autopilotBrain == null) autopilotBrain = ship.AddComponent<ScriptedBrain>();
        }
        autopilotBrain.CurrentStrategy = strategy;
        shipInput.SetBrain(autopilotBrain);
        autopilot = strategy.ToString();
    }

    private void TakeControl()
    {
        savedValid = true;
        savedBrain = shipInput != null ? shipInput.CurrentBrain : null;
        savedAutoReset = episode != null && episode.AutoReset;
        savedCaptureDt = Time.captureDeltaTime;
        savedFixedDt = Time.fixedDeltaTime;
        savedTimeScale = Time.timeScale;
        savedTargetFps = Application.targetFrameRate;
        savedVSync = QualitySettings.vSyncCount;
        savedRunInBackground = Application.runInBackground;

        if (episode != null) episode.SetAutoReset(false);
        if (shipInput != null) shipInput.SetBrain(pythonBrain);
        pythonBrain.Clear();

        Application.runInBackground = true;
        Application.targetFrameRate = -1;
        QualitySettings.vSyncCount = 0;
        ApplyTiming();

        stepInProgress = false;
        episodeDone = false;
        totalFrames = 0;
        episodeMaxSeconds = maxEpisodeSeconds;
    }

    private void ReleaseControl()
    {
        if (!savedValid) return;
        savedValid = false;

        if (shipInput != null) shipInput.SetBrain(savedBrain);
        if (episode != null)
        {
            episode.SetAutoReset(savedAutoReset);
            // gracz mógł zginąć w ostatnim kroku - bez auto-resetu gra by stała
            if (savedAutoReset && !episode.EpisodeActive) episode.ResetEpisode();
        }
        if (rewards != null) rewards.RestoreDefaultWeights();
        if (hunterSpawner != null) hunterSpawner.SetEpisodeOverrides(float.NaN, float.NaN);

        Time.captureDeltaTime = savedCaptureDt;
        Time.fixedDeltaTime = savedFixedDt;
        Time.timeScale = savedTimeScale;
        Application.targetFrameRate = savedTargetFps;
        QualitySettings.vSyncCount = savedVSync;
        Application.runInBackground = savedRunInBackground;

        stepInProgress = false;
        autopilot = null;
    }

    // =====================================================================
    // Statystyki
    // =====================================================================

    private void ResetStats()
    {
        killsAsteroids = killsHunters = rammed = hitsTaken = 0;
        pickupsHealth = pickupsWeapon = weaponUpgrades = weaponDowngrades = 0;
        damageTaken = 0f;
        huntersSpawned = 0;
        hunterDamageDealt = 0f;
        shotsAtEpisodeStart = weapons != null ? weapons.ShotsFired : 0;
    }

    private void OnAsteroidKilled(Asteroid a) => killsAsteroids++;
    private void OnAsteroidRammed(Asteroid a) => rammed++;
    private void OnHunterKilled(Hunter h) => killsHunters++;
    private void OnHunterSpawned(Hunter h) => huntersSpawned++;
    private void OnHunterDamaged(Hunter h, float amount) => hunterDamageDealt += amount;

    private void OnDamaged(float amount)
    {
        hitsTaken++;
        damageTaken += amount;
    }

    private void OnPickupCollected(PickupBase p)
    {
        if (p.Kind == PickupKind.Health) pickupsHealth++;
        else if (p.Kind == PickupKind.Weapon) pickupsWeapon++;
    }

    private void OnWeaponPickedUp(WeaponData previous, WeaponData picked)
    {
        int delta = PlayerWeaponController.TierDelta(previous, picked);
        if (delta > 0) weaponUpgrades++;
        else if (delta < 0) weaponDowngrades++;
    }

    // =====================================================================
    // Sieć
    // =====================================================================

    public void StartListening()
    {
        if (listener != null) return;
        try
        {
            listener = new TcpListener(IPAddress.Loopback, port);
            listener.Start();
            Debug.Log($"PythonBridge: nasłuchuje na 127.0.0.1:{port}", this);
        }
        catch (Exception e)
        {
            Debug.LogWarning($"PythonBridge: nie można otworzyć portu {port}: {e.Message}", this);
            listener = null;
        }
    }

    public void StopListening()
    {
        if (listener == null) return;
        try { listener.Stop(); } catch { /* ignoruj */ }
        listener = null;
    }

    private void TryAccept()
    {
        if (listener == null || !listener.Pending()) return;

        try
        {
            client = listener.AcceptTcpClient();
            client.NoDelay = true;
            stream = client.GetStream();
            stream.ReadTimeout = Mathf.RoundToInt(readTimeoutSeconds * 1000f);
            Debug.Log($"PythonBridge: połączono z {client.Client.RemoteEndPoint}", this);
            TakeControl();
        }
        catch (Exception e)
        {
            Debug.LogWarning($"PythonBridge: błąd akceptowania połączenia: {e.Message}", this);
            Disconnect("accept failed");
        }
    }

    private void Disconnect(string reason)
    {
        if (client == null) return;

        try { stream?.Close(); } catch { /* ignoruj */ }
        try { client.Close(); } catch { /* ignoruj */ }
        stream = null;
        client = null;

        ReleaseControl();
        Debug.Log($"PythonBridge: rozłączono ({reason}).", this);
    }

    /// <summary>Odbiera jedną wiadomość (blokująco). null = połączenie zamknięte.</summary>
    private string Receive()
    {
        try
        {
            if (!ReadExactly(header, 4)) { Disconnect("peer closed"); return null; }
            int len = header[0] | (header[1] << 8) | (header[2] << 16) | (header[3] << 24);
            if (len < 0 || len > 16 * 1024 * 1024) { Disconnect($"bad message length {len}"); return null; }

            var body = new byte[len];
            if (!ReadExactly(body, len)) { Disconnect("peer closed"); return null; }

            string msg = Encoding.UTF8.GetString(body);
            if (logTraffic) Debug.Log("PY -> " + msg, this);
            return msg;
        }
        catch (IOException e)
        {
            Disconnect("read error/timeout: " + e.Message);
            return null;
        }
        catch (ObjectDisposedException)
        {
            Disconnect("stream disposed");
            return null;
        }
    }

    private bool ReadExactly(byte[] buf, int count)
    {
        int read = 0;
        while (read < count)
        {
            int n = stream.Read(buf, read, count - read);
            if (n <= 0) return false;
            read += n;
        }
        return true;
    }

    private void BeginMessage(string type)
    {
        json.Clear();
        json.BeginObject();
        json.Field("type", type);
    }

    private void EndMessageAndSend()
    {
        json.EndObject();
        Send(json.ToString());
    }

    private void SendError(string message)
    {
        BeginMessage("error");
        json.Field("message", message);
        EndMessageAndSend();
    }

    private void Send(string msg)
    {
        if (stream == null) return;
        if (logTraffic) Debug.Log("UNITY -> " + msg, this);

        byte[] body = Encoding.UTF8.GetBytes(msg);
        byte[] frame = new byte[body.Length + 4];
        int len = body.Length;
        frame[0] = (byte)len;
        frame[1] = (byte)(len >> 8);
        frame[2] = (byte)(len >> 16);
        frame[3] = (byte)(len >> 24);
        Buffer.BlockCopy(body, 0, frame, 4, len);

        try
        {
            stream.Write(frame, 0, frame.Length);
        }
        catch (Exception e)
        {
            Disconnect("write error: " + e.Message);
        }
    }
}
