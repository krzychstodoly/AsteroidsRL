using System.Collections;
using UnityEngine;

/// <summary>
/// Wspólna baza pickupów. Pickup spada ze stałą prędkością w dół (ustawia ją spawner),
/// pulsuje glow'em, pojawia się z animacją pop-in i znika z animacją po zebraniu.
/// Zebranie: wyłącznie przez trigger - collider z tagiem gracza (albo z Rigidbody2D z tym tagiem).
/// Konkretny pickup (broń, HP...) implementuje tylko OnCollect().
/// </summary>
[RequireComponent(typeof(Rigidbody2D))]
[RequireComponent(typeof(Collider2D))]
public abstract class PickupBase : MonoBehaviour
{
    [Header("Visuals")]
    [SerializeField] private SpriteRenderer icon;
    [SerializeField] private SpriteRenderer glow;

    [Header("Glow Pulse")]
    [SerializeField] private float glowPulseSpeed = 3f;
    [SerializeField] private float glowMinScale = 1f;
    [SerializeField] private float glowMaxScale = 1.3f;
    [Range(0f, 1f)][SerializeField] private float glowMinAlpha = 0.25f;
    [Range(0f, 1f)][SerializeField] private float glowMaxAlpha = 0.6f;

    [Header("Spawn")]
    [SerializeField] private float popInDuration = 0.35f;

    [Header("Lifetime (0 = bez limitu)")]
    [SerializeField] private float lifetime = 0f;
    [SerializeField] private float blinkTime = 3f;

    [Header("Collect")]
    [Tooltip("Tag obiektu gracza. Pickup zbiera tylko collider z tym tagiem " +
             "(albo collider podpięty do Rigidbody2D z tym tagiem).")]
    [SerializeField] private string collectorTag = "Player";
    [SerializeField] private float collectDuration = 0.2f;
    [SerializeField] private float collectScaleMultiplier = 1.6f;
    [Tooltip("Opcjonalny prefab z particlami, tworzony w momencie zebrania.")]
    [SerializeField] private GameObject collectEffectPrefab;
    [Tooltip("Wypisuje w konsoli, który collider zebrał pickup (do diagnostyki).")]
    [SerializeField] private bool debugLogCollect = true;

    private Collider2D col;
    private Vector3 baseScale;
    private Vector3 glowBaseScale;
    private Color iconBaseColor;
    private Color glowBaseColor;

    private Vector2 velocity;
    private float time;
    private float age;
    private bool collected;

    /// <summary>Wywoływane po zebraniu dowolnego pickupa (np. dla HUD z komunikatem).</summary>
    public static event System.Action<PickupBase> Collected;

    [Header("Announcement (HUD)")]
    [Tooltip("Własny tytuł komunikatu po zebraniu. Puste = automatyczny (np. nazwa broni z WeaponData).")]
    [SerializeField] private string announcementTitle;
    [Tooltip("Własny drugi wiersz. Puste = automatyczny (np. 'Tier 3', '+25 HP').")]
    [SerializeField] private string announcementSubtitle;
    [Tooltip("Zaznacz, żeby w ogóle nie pokazywać drugiego wiersza.")]
    [SerializeField] private bool hideSubtitle;

    /// <summary>Tytuł komunikatu po zebraniu: własny z Inspectora albo automatyczny.</summary>
    public string AnnouncementTitle =>
        !string.IsNullOrEmpty(announcementTitle) ? announcementTitle : GetDefaultTitle();

    /// <summary>Drugi, mniejszy wiersz komunikatu (może być pusty).</summary>
    public string AnnouncementSubtitle
    {
        get
        {
            if (hideSubtitle) return string.Empty;
            return !string.IsNullOrEmpty(announcementSubtitle) ? announcementSubtitle : GetDefaultSubtitle();
        }
    }

    /// <summary>Automatyczny tytuł, gdy w Inspectorze jest pusto. Domyślnie nazwa prefabu.</summary>
    protected virtual string GetDefaultTitle() => name.Replace("(Clone)", string.Empty).Trim();

    /// <summary>Automatyczny drugi wiersz, gdy w Inspectorze jest pusto.</summary>
    protected virtual string GetDefaultSubtitle() => string.Empty;

    public virtual PickupKind Kind => PickupKind.Other;
    public virtual int Tier => 0;
    /// <summary>Pickup został już zebrany (trwa animacja znikania).</summary>
    public bool IsCollected => collected;
    public Vector2 Velocity => velocity;

    // Przy wyłączonym Domain Reload subskrypcje z poprzedniego uruchomienia zostałyby w pamięci
    [RuntimeInitializeOnLoadMethod(RuntimeInitializeLoadType.SubsystemRegistration)]
    private static void ResetStatics()
    {
        Collected = null;
    }

    /// <summary>Wywoływane, gdy zadziała trigger z graczem. Zwróć true, jeśli pickup został zebrany.</summary>
    protected abstract bool OnCollect(GameObject collector);

    /// <summary>Ustawia stałą prędkość pickupa (spawner podaje ruch w dół).</summary>
    public void SetFallVelocity(Vector2 fallVelocity)
    {
        velocity = fallVelocity;
    }

    protected virtual void Reset()
    {
        GetComponent<Rigidbody2D>().bodyType = RigidbodyType2D.Kinematic;
        GetComponent<Collider2D>().isTrigger = true;
    }

    protected virtual void Awake()
    {
        col = GetComponent<Collider2D>();
        col.isTrigger = true;

        var rb = GetComponent<Rigidbody2D>();
        rb.bodyType = RigidbodyType2D.Kinematic;
        // Bez tego uśpiony rigidbody przestaje wysyłać OnTriggerStay2D
        rb.sleepMode = RigidbodySleepMode2D.NeverSleep;

        baseScale = transform.localScale;

        if (icon != null) iconBaseColor = icon.color;
        if (glow != null)
        {
            glowBaseColor = glow.color;
            glowBaseScale = glow.transform.localScale;
        }
    }

    protected virtual void Start()
    {
        // Losowa faza, żeby kilka pickupów nie pulsowało identycznie
        time = Random.value * 10f;

        transform.localScale = Vector3.zero;
        StartCoroutine(PopInRoutine());
    }

    protected virtual void Update()
    {
        if (collected) return;

        float dt = Time.deltaTime;
        time += dt;

        AnimateGlow();

        transform.position += (Vector3)(velocity * dt);

        UpdateLifetime(dt);
    }

    // ---------- Glow ----------

    private void AnimateGlow()
    {
        if (glow == null) return;

        float pulse = (Mathf.Sin(time * glowPulseSpeed) + 1f) * 0.5f;

        glow.transform.localScale = glowBaseScale * Mathf.Lerp(glowMinScale, glowMaxScale, pulse);

        Color c = glowBaseColor;
        c.a = Mathf.Lerp(glowMinAlpha, glowMaxAlpha, pulse);
        glow.color = c;
    }

    // ---------- Lifetime ----------

    private void UpdateLifetime(float dt)
    {
        if (lifetime <= 0f) return;

        age += dt;
        float remaining = lifetime - age;

        if (remaining <= 0f)
        {
            Destroy(gameObject);
            return;
        }

        if (remaining < blinkTime)
        {
            bool visible = Mathf.Repeat(time * 8f, 1f) > 0.5f;
            if (icon != null) icon.enabled = visible;
            if (glow != null) glow.enabled = visible;
        }
    }

    // ---------- Pop in ----------

    private IEnumerator PopInRoutine()
    {
        float t = 0f;
        while (t < popInDuration)
        {
            t += Time.deltaTime;
            float k = EaseOutBack(Mathf.Clamp01(t / popInDuration));
            if (!collected) transform.localScale = baseScale * k;
            yield return null;
        }

        if (!collected) transform.localScale = baseScale;
    }

    private static float EaseOutBack(float x)
    {
        const float c1 = 1.70158f;
        const float c3 = c1 + 1f;
        return 1f + c3 * Mathf.Pow(x - 1f, 3f) + c1 * Mathf.Pow(x - 1f, 2f);
    }

    // ---------- Collect ----------

    protected virtual void OnTriggerEnter2D(Collider2D other)
    {
        TryCollect(other);
    }

    // Stay: pickup, którego nie dało się zebrać (np. apteczka przy pełnym HP),
    // zostaje zebrany, gdy tylko stanie się to możliwe.
    protected virtual void OnTriggerStay2D(Collider2D other)
    {
        TryCollect(other);
    }

    private void TryCollect(Collider2D other)
    {
        if (collected) return;

        GameObject collector = GetCollector(other);
        if (collector == null) return;

        if (!OnCollect(collector)) return;

        collected = true;
        col.enabled = false;

        if (debugLogCollect)
            Debug.Log($"{name}: zebrany przez collider '{other.name}' (tag: {other.tag}).", this);

        if (collectEffectPrefab != null)
            Instantiate(collectEffectPrefab, transform.position, Quaternion.identity);

        Collected?.Invoke(this);

        StartCoroutine(CollectRoutine());
    }

    /// <summary>
    /// Zwraca obiekt gracza, jeśli collider ma tag gracza
    /// (lub należy do Rigidbody2D z tym tagiem). Inaczej null.
    /// </summary>
    private GameObject GetCollector(Collider2D other)
    {
        Rigidbody2D body = other.attachedRigidbody;

        if (other.CompareTag(collectorTag))
            return body != null ? body.gameObject : other.gameObject;

        if (body != null && body.CompareTag(collectorTag))
            return body.gameObject;

        return null;
    }

    private IEnumerator CollectRoutine()
    {
        if (icon != null) icon.enabled = true;
        if (glow != null) glow.enabled = true;

        Vector3 startScale = transform.localScale;
        float t = 0f;

        while (t < collectDuration)
        {
            t += Time.deltaTime;
            float k = Mathf.Clamp01(t / collectDuration);

            transform.localScale = Vector3.Lerp(startScale, startScale * collectScaleMultiplier, k);

            float alpha = 1f - k;
            if (icon != null)
            {
                Color c = iconBaseColor;
                c.a *= alpha;
                icon.color = c;
            }
            if (glow != null)
            {
                Color c = glow.color;
                c.a *= alpha;
                glow.color = c;
            }

            yield return null;
        }

        Destroy(gameObject);
    }
}