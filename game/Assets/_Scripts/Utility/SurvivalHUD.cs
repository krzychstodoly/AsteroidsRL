using TMPro;
using UnityEngine;

/// <summary>
/// HUD trybu przetrwania: czas przeżycia, rekord, etap trudności i komunikat po śmierci.
/// </summary>
public class SurvivalHUD : MonoBehaviour
{
    [SerializeField] private EpisodeManager episodes;
    [SerializeField] private DifficultyDirector difficulty;
    [SerializeField] private TMP_Text timeText;
    [SerializeField] private TMP_Text infoText;
    [Tooltip("Duży napis pokazywany po śmierci (opcjonalny).")]
    [SerializeField] private TMP_Text gameOverText;

    private void Awake()
    {
        if (episodes == null) episodes = FindFirstObjectByType<EpisodeManager>();
        if (difficulty == null) difficulty = FindFirstObjectByType<DifficultyDirector>();
        if (gameOverText != null) gameOverText.gameObject.SetActive(false);
    }

    private void Update()
    {
        if (episodes == null) return;

        bool active = episodes.EpisodeActive;
        float shown = active ? episodes.EpisodeTime : episodes.LastSurvivalTime;

        if (timeText != null)
            timeText.text = Format(shown);

        if (infoText != null)
        {
            int stage = difficulty != null ? difficulty.Stage : 1;
            infoText.text = $"BEST {Format(episodes.BestSurvivalTime)}   STAGE {stage}";
        }

        if (gameOverText != null)
        {
            bool show = !active && episodes.LastEpisodeDied;
            if (gameOverText.gameObject.activeSelf != show)
                gameOverText.gameObject.SetActive(show);
            if (show)
                gameOverText.text = $"DESTROYED\n<size=50%>survived {Format(episodes.LastSurvivalTime)}</size>";
        }
    }

    private static string Format(float seconds)
    {
        int total = Mathf.FloorToInt(seconds);
        int tenths = Mathf.FloorToInt((seconds - total) * 10f);
        return $"{total / 60:00}:{total % 60:00}.{tenths}";
    }
}
