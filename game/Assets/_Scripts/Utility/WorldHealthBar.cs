using UnityEngine;

public class WorldHealthBar : MonoBehaviour
{
    [SerializeField] private Health health;
    [Tooltip("Obiekt, który się chowa przy pełnym HP / po śmierci.")]
    [SerializeField] private GameObject visual;
    [Tooltip("Wypełnienie - skalowane w osi X (sprite z pivotem po lewej).")]
    [SerializeField] private Transform fill;
    [SerializeField] private SpriteRenderer fillRenderer;

    [SerializeField] private Vector3 offset = new Vector3(0f, 0.8f, 0f);
    [SerializeField] private bool hideWhenFull = true;
    [SerializeField] private float smoothTime = 0.08f;
    [SerializeField] private Gradient colorByHealth = DefaultGradient();

    private Vector3 fillBaseScale = Vector3.one;
    private float shown = 1f;
    private float velocity;

    private void Awake()
    {
        if (health == null)
            health = GetComponentInParent<Health>();

        if (fill != null)
            fillBaseScale = fill.localScale;
    }

    private void Start()
    {
        if (health != null)
            shown = health.Normalized;
    }

    private void LateUpdate()
    {
        if (health == null) return;

        transform.rotation = Quaternion.identity;
        transform.position = health.transform.position + offset;

        float target = health.Normalized;
        shown = Mathf.SmoothDamp(shown, target, ref velocity, smoothTime);

        if (fill != null)
        {
            fill.localScale = new Vector3(fillBaseScale.x * shown, fillBaseScale.y, fillBaseScale.z);
        }
        if (fillRenderer != null)
            fillRenderer.color = colorByHealth.Evaluate(shown);

        if (visual != null)
        {
            bool show = !health.IsDead && (!hideWhenFull || target < 0.999f);
            if (visual.activeSelf != show)
                visual.SetActive(show);
        }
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