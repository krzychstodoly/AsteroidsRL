using System.Collections.Generic;
using UnityEngine;

/// <summary>
/// Deterministyczna kolejność aktualizacji obiektów jednego typu.
///
/// Unity wywołuje Update obiektów tego samego skryptu w kolejności zależnej od tego, kiedy obiekty
/// były tworzone/włączane - przy pulach obiektów zależy to od historii całej sesji (poprzednich epizodów).
/// A kolejność ma znaczenie: dwa pociski trafiające tę samą asteroidę w jednej klatce, dwie asteroidy
/// losujące z tego samego generatora itd. Żeby epizod zależał tylko od ziarna i akcji (replaye!),
/// pierwszy obiekt danego typu wywołany w klatce aktualizuje wszystkie - w kolejności rejestracji
/// (czyli pojawienia się w grze), która jest wyznaczona przez samą rozgrywkę.
///
/// Użycie w MonoBehaviour:
///     static readonly OrderedTicker&lt;Foo&gt; Ticker = new();
///     void OnEnable/Init()  => Ticker.Add(this);
///     void OnDisable()      => Ticker.Remove(this);
///     void Update() { if (Ticker.TryBeginFrame(out var all)) foreach (var f in all) f.Tick(); }
/// </summary>
public sealed class OrderedTicker<T> where T : Component
{
    private readonly List<T> items = new List<T>();
    private readonly List<T> snapshot = new List<T>();
    private int tickedFrame = -1;

    public IReadOnlyList<T> Items => items;
    public int Count => items.Count;

    public void Add(T item)
    {
        if (item != null && !items.Contains(item))
            items.Add(item);
    }

    public void Remove(T item) => items.Remove(item);

    public void Clear()
    {
        items.Clear();
        snapshot.Clear();
        tickedFrame = -1;
    }

    /// <summary>
    /// true tylko dla pierwszego wywołania w danej klatce; zwraca kopię listy (obiekty dodane w trakcie
    /// tej aktualizacji dostaną swój pierwszy krok w następnej klatce).
    /// </summary>
    public bool TryBeginFrame(out List<T> all)
    {
        int frame = Time.frameCount;
        if (tickedFrame == frame)
        {
            all = null;
            return false;
        }

        tickedFrame = frame;
        items.RemoveAll(x => x == null);
        snapshot.Clear();
        snapshot.AddRange(items);
        all = snapshot;
        return true;
    }
}
