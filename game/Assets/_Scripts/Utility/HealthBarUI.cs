using UnityEngine;
using UnityEngine.UI;

public class HealthBarUI : MonoBehaviour
{
    [Header("References")]
    [Tooltip("Jeśli puste, szuka Health na graczu.")]
    [SerializeField] private Health health;
    [Tooltip("Główny pasek (Image, Image Type = Filled, Horizontal).")]
    [SerializeField] private Image fill;
    [Tooltip("Opcjonalny pasek 'straconego HP' pod głównym (też Filled).")]
    [SerializeField] private Image delayedFill;

    [Header("Smoothing")]
    [SerializeField] private float fillSmoothTime = 0.08f;
    [Tooltip("Po jakim czasie od obrażeń pasek 'straconego HP' zaczyna opadać.")]
    [SerializeField] private float delayedBarDelay = 0.5f;
    [Tooltip("Prędkość opadania paska straconego HP (ułamek paska na sekundę).")]
    [SerializeField] private float delayedBarSpeed = 0.6f;

    [Header("Color")]
    [SerializeField] private bool useGradient = true;
    [SerializeField] private Gradient colorByHealth = DefaultGradient();

    private float shown;
    private float velocity;
    private float delayed;
    private float lastTarget;
    private float holdUntil;

    private void Start()
    {
        if (health == null)
        {
            var player = FindFirstObjectByType<PlayerController>();
            if (player != null)
                health = player.GetComponentInChildren<Health>();
        }

        if (health == null || fill == null)
        {
            Debug.LogError("HealthBarUI: brak Health albo Fill.", this);
            enabled = false;
            return;
        }

        shown = delayed = lastTarget = health.Normalized;
        Apply();
    }

    private void Update()
    {
        float target = health.Normalized;

        shown = Mathf.SmoothDamp(shown, target, ref velocity, fillSmoothTime);

        if (target < lastTarget - 0.0001f)
            holdUntil = Time.time + delayedBarDelay;
        lastTarget = target;

        if (target >= delayed)
            delayed = target;
        else if (Time.time >= holdUntil)
            delayed = Mathf.MoveTowards(delayed, target, delayedBarSpeed * Time.deltaTime);

        Apply();
    }

    private void Apply()
    {
        fill.fillAmount = shown;
        if (useGradient)
            fill.color = colorByHealth.Evaluate(shown);

        if (delayedFill != null)
            delayedFill.fillAmount = delayed;
    }

    private static Gradient DefaultGradient()
    {
        var g = new Gradient();
        g.SetKeys(
            new[]
            {
                new GradientColorKey(new Color(0.9f, 0.15f, 0.2f), 0f),
                new GradientColorKey(new Color(1f, 0.75f, 0.1f), 0.5f),
                new GradientColorKey(new Color(0.2f, 0.9f, 0.4f), 1f)
            },
            new[]
            {
                new GradientAlphaKey(1f, 0f),
                new GradientAlphaKey(1f, 1f)
            });
        return g;
    }
}