using UnityEngine;

/// <summary>
/// Pomocnik do pul obiektów: obiekt nieużywany "parkuje" w stałym punkcie daleko poza mapą.
///
/// Powód (determinizm / replaye): fizyka 2D widzi pozycje kolizji z ostatniego kroku symulacji.
/// Obiekt z puli jest włączany, zanim zostanie przestawiony na nowe miejsce, więc do najbliższego
/// kroku fizyki jego kolizja istnieje tam, gdzie obiekt ostatnio był. Gdyby to było "gdziekolwiek
/// skończył poprzednie życie", wynik zapytań fizyki (np. CircleCast pocisku) zależałby od historii
/// sesji, a nie tylko od ziarna i akcji - i odtworzenie replayu rozjeżdżałoby się z nagraniem.
/// </summary>
public static class PoolParking
{
    public const float Distance = 10000f;

    private static Vector3 ParkPosition(float z) => new Vector3(Distance, Distance, z);

    public static T Create<T>(T prefab, Transform parent) where T : Component
    {
        Transform pt = prefab.transform;
        return Object.Instantiate(prefab, ParkPosition(pt.position.z), pt.rotation, parent);
    }

    public static void OnGet(Component c)
    {
        Park(c.transform);
        c.gameObject.SetActive(true);
    }

    public static void OnRelease(Component c)
    {
        c.gameObject.SetActive(false);
        Park(c.transform);
    }

    private static void Park(Transform t)
    {
        t.position = ParkPosition(t.position.z);
    }
}
