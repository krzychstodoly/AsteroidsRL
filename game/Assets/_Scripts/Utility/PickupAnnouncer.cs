using System.Collections;
using System.Collections.Generic;
using TMPro;
using UnityEngine;

public class PickupAnnouncer : MonoBehaviour
{
    private struct Announcement
    {
        public string title;
        public string subtitle;
    }

    [Header("References")]
    [Tooltip("Panel, który przelatuje przez ekran. Kotwica/pivot na środku w poziomie. " +
             "Jego pozycja w edytorze to miejsce, w którym baner się zatrzymuje.")]
    [SerializeField] private RectTransform panel;
    [SerializeField] private TMP_Text titleText;
    [Tooltip("Opcjonalny drugi wiersz (np. 'Tier 3', '+25 HP').")]
    [SerializeField] private TMP_Text subtitleText;

    [Header("Timing")]
    [SerializeField] private float slideInDuration = 0.25f;
    [Tooltip("Jak długo baner stoi na ekranie po wlocie.")]
    [SerializeField] private float holdDuration = 0.6f;
    [SerializeField] private float slideOutDuration = 0.3f;
    [Tooltip("Gdy czeka kolejny komunikat, baner trzyma się co najmniej tyle sekund.")]
    [SerializeField] private float minHoldWhenQueued = 0.15f;

    [Header("Motion")]
    [Tooltip("Dodatkowy margines poza krawędzią ekranu, od którego baner startuje / w który odlatuje.")]
    [SerializeField] private float offscreenMargin = 50f;
    [Tooltip("Przestrzelenie przy wlocie (0 = brak, ~1 = wyraźne dobicie).")]
    [SerializeField] private float overshoot = 1f;
    [Tooltip("Zamach do tyłu przed wylotem (0 = brak, ~1,2 = jak w Isaacu).")]
    [SerializeField] private float anticipation = 1.2f;

    [Header("Queue")]
    [Tooltip("Ile komunikatów może czekać. Starsze są pomijane.")]
    [SerializeField] private int maxQueue = 3;

    private readonly Queue<Announcement> queue = new Queue<Announcement>();
    private Vector2 restPosition;
    private Coroutine routine;

    private void Awake()
    {
        if (panel == null || titleText == null)
        {
            Debug.LogError("PickupAnnouncer: przypisz Panel i Title Text.", this);
            enabled = false;
            return;
        }

        restPosition = panel.anchoredPosition;
        panel.gameObject.SetActive(false);
    }

    private void OnEnable()
    {
        PickupBase.Collected += OnPickupCollected;
    }

    private void OnDisable()
    {
        PickupBase.Collected -= OnPickupCollected;

        if (routine != null)
        {
            StopCoroutine(routine);
            routine = null;
        }

        queue.Clear();

        if (panel != null)
            panel.gameObject.SetActive(false);
    }

    private void OnPickupCollected(PickupBase pickup)
    {
        Announce(pickup.AnnouncementTitle, pickup.AnnouncementSubtitle);
    }

    /// <summary>Pokazuje dowolny komunikat (np. ostrzeżenie o nowym wrogu).</summary>
    public void Announce(string title, string subtitle)
    {
        if (!isActiveAndEnabled) return;

        queue.Enqueue(new Announcement
        {
            title = title,
            subtitle = subtitle
        });

        while (queue.Count > maxQueue)
            queue.Dequeue();

        if (routine == null)
            routine = StartCoroutine(Run());
    }

    private IEnumerator Run()
    {
        panel.gameObject.SetActive(true);

        while (queue.Count > 0)
        {
            Announcement a = queue.Dequeue();

            titleText.text = a.title;
            if (subtitleText != null)
            {
                subtitleText.text = a.subtitle;
                subtitleText.gameObject.SetActive(!string.IsNullOrEmpty(a.subtitle));
            }

            RectTransform parent = panel.parent as RectTransform;
            float parentWidth = parent != null ? parent.rect.width : Screen.width;
            float travel = parentWidth * 0.5f + panel.rect.width * 0.5f + offscreenMargin;

            Vector2 left = restPosition + Vector2.left * travel;
            Vector2 right = restPosition + Vector2.right * travel;

            yield return Slide(left, restPosition, slideInDuration, EaseOutBack);

            float held = 0f;
            while (held < holdDuration)
            {
                held += Time.deltaTime;
                if (queue.Count > 0 && held >= minHoldWhenQueued) break;
                yield return null;
            }

            yield return Slide(restPosition, right, slideOutDuration, EaseInBack);
        }

        panel.gameObject.SetActive(false);
        routine = null;
    }

    private IEnumerator Slide(Vector2 from, Vector2 to, float duration, System.Func<float, float> ease)
    {
        panel.anchoredPosition = from;

        if (duration <= 0f)
        {
            panel.anchoredPosition = to;
            yield break;
        }

        float t = 0f;
        while (t < duration)
        {
            t += Time.deltaTime;
            float k = ease(Mathf.Clamp01(t / duration));
            panel.anchoredPosition = Vector2.LerpUnclamped(from, to, k);
            yield return null;
        }

        panel.anchoredPosition = to;
    }

    private float EaseOutBack(float x)
    {
        float c1 = overshoot;
        float c3 = c1 + 1f;
        return 1f + c3 * Mathf.Pow(x - 1f, 3f) + c1 * Mathf.Pow(x - 1f, 2f);
    }

    private float EaseInBack(float x)
    {
        float c1 = anticipation;
        float c3 = c1 + 1f;
        return c3 * x * x * x - c1 * x * x;
    }

#if UNITY_EDITOR
    private void OnValidate()
    {
        slideInDuration = Mathf.Max(0f, slideInDuration);
        holdDuration = Mathf.Max(0f, holdDuration);
        slideOutDuration = Mathf.Max(0f, slideOutDuration);
        minHoldWhenQueued = Mathf.Max(0f, minHoldWhenQueued);
        overshoot = Mathf.Max(0f, overshoot);
        anticipation = Mathf.Max(0f, anticipation);
        maxQueue = Mathf.Max(1, maxQueue);
    }
#endif
}