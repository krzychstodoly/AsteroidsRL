using UnityEngine;

/// <summary>
/// Rozmiar "widoku gry" używany przez logikę (spawnery). Stałe proporcje 16:9 zamiast camera.aspect:
/// symulacja nie zależy od rozmiaru okna / Game view ani od trybu bez grafiki (-batchmode -nographics),
/// więc ten sam seed i te same akcje dają ten sam przebieg w edytorze i w buildzie.
/// </summary>
public static class GameView
{
    public const float Aspect = 16f / 9f;

    public static Vector2 HalfSize(Camera cam)
    {
        float halfHeight = cam.orthographicSize;
        return new Vector2(halfHeight * Aspect, halfHeight);
    }
}
