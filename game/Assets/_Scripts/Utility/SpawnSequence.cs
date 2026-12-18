using UnityEngine;

/// <summary>
/// Kolejne numery pojawień się obiektów w grze (asteroidy, łowcy). Służą do deterministycznego
/// rozstrzygania remisów - np. gdy pocisk trafia dwa odłamki w tej samej odległości (odłamki startują
/// w środku rozbitej asteroidy). Kolejność wyników zapytań fizyki zależy od historii sesji,
/// a numer pojawienia się - tylko od przebiegu epizodu.
/// </summary>
public static class SpawnSequence
{
    private static long counter;

    public static long Next() => ++counter;

    /// <summary>Numer pojawienia się obiektu, do którego należy collider (0 = brak).</summary>
    public static long Of(Collider2D c)
    {
        if (c == null) return 0;
        var a = c.GetComponentInParent<Asteroid>();
        if (a != null) return a.SpawnId;
        var h = c.GetComponentInParent<Hunter>();
        if (h != null) return h.SpawnId;
        return 0;
    }

    [RuntimeInitializeOnLoadMethod(RuntimeInitializeLoadType.SubsystemRegistration)]
    private static void ResetStatics() => counter = 0;
}
